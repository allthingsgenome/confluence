//! Pillar 3: Unified Tri-Modal Hybrid Assembly (`--rna` + `--long` + `--nascent`).
//!
//! Fuses long-read isoform chains (PacBio HiFi / Iso-Seq, ONT cDNA / Direct RNA) into a
//! cohort `SpliceGraph` with:
//! 1. Short-read and FASTA canonical-motif (`GT-AG`/`GC-AG`) ONT splice-junction snapping (`±12 bp`).
//! 2. Nascent-physics 5' truncation scoring (`nascent_tss_pause_per_node` + `ExonNode.p_tss` + siblings).
//! 3. Nascent-TTZ-gated internal poly(A)-priming rejection (genomic A-tract + absent PAS + absent TTZ).
//! 4. Partial long-read cohort phasing integration (`PhasedSubpath { is_long_read: true }`) plus
//!    missing canonical junction/exon augmentation and pure long-read + nascent graph construction.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::SmallVec;

use crate::boundary::FastaPriors;
use crate::graph::filters::{rle_mean, splice_dinucleotide_logodds};
use crate::io::fasta::FastaStore;
use crate::nn::sigmoid;
use crate::sketch::long_read::{extract_verified_lr_tes_clusters, LONG_READ_END_CLUSTER_TOL_BP};
use crate::types::{
    CohortCalibration, EdgeKind, ExonNode, GraphEdge, GuideTranscript, LongReadChain,
    PhasedSubpath, SpliceGraph, Strand, TileGroup,
};

/// Maximum coordinate jitter (bp) when snapping noisy ONT/long-read splice sites to short-read
/// junctions or canonical FASTA dinucleotides.
pub const ONT_SPLICE_SNAP_TOL_BP: u32 = 12;

/// Consensus splice-junction clustering radius (bp) for noisy ONT standalone & hybrid reads.
const ONT_CONSENSUS_CLUSTER_TOL_BP: u32 = 15;

/// Hard cap on kept splice junctions per standalone long-read locus (complexity guard).
const MAX_PURE_LR_LOCUS_JUNCS: usize = 120;

/// Hard cap on internal TSS/TES exon cuts per standalone long-read locus (prevents sliver DAGs).
const MAX_PURE_LR_EXON_NODES: usize = 220;

/// Minimum `five_prime_complete` score required for a nested long-read chain to nominate a new
/// internal TSS edge (`SourceToExon` on `+`, `ExonToSink` on `-`).
pub const FIVE_PRIME_TRUNCATED_THRESH: f32 = 0.45;

/// Minimum intron length (bp) enforced during FASTA motif-guided snapping and tiny-skip cleanup.
const MIN_SNAP_INTRON_LEN: u32 = 20;

/// Maximum internal exon length (bp) checked for spurious indel-created micro-exon repair.
const MAX_SPURIOUS_MICRO_EXON_BP: u32 = 14;

/// Minimum support to add a canonical (`GT-AG`/`GC-AG`) long-read intron missing from short reads
/// in hybrid mode (eliminating 1-2 read PacBio/ONT splicing artifacts while preserving real rescue).
const MIN_NOVEL_CANONICAL_LR_JUNC_SUPPORT: f32 = 3.0;

/// Minimum support to add a novel long-read junction missing from short reads when no FASTA is given.
const MIN_NOVEL_LR_JUNC_SUPPORT_NO_FASTA: f32 = 4.0;

/// Minimum support to add a novel non-canonical long-read junction when FASTA is supplied.
const MIN_NOVEL_NONCANONICAL_LR_JUNC_SUPPORT: f32 = 8.0;

/// Returns `(is_noisy, max_noise_severity)` across Pass-1 calibrated long-read samples.
#[inline]
fn cohort_lr_noise_profile(calib: &CohortCalibration) -> (bool, f32) {
    let mut is_noisy = false;
    let mut max_sev = 0.0f32;
    for lc in &calib.long_reads {
        if lc.is_noisy_long_read() {
            is_noisy = true;
        }
        max_sev = max_sev.max(lc.noise_severity());
    }
    (is_noisy, max_sev)
}

/// Returns `(has_noncanon_noise, has_antisense_contam)` across Pass-1 calibrated long-read samples.
#[inline]
fn cohort_lr_noncanon_profile(calib: &CohortCalibration) -> (bool, bool) {
    let mut has_nc = false;
    let mut has_af = false;
    for lc in &calib.long_reads {
        if lc.has_noncanon_junction_noise() {
            has_nc = true;
        }
        if lc.has_antisense_flip_contamination() {
            has_af = true;
        }
    }
    (has_nc, has_af)
}

/// Canonical mammalian PAS hexamers in transcript 5'->3' orientation (excluding A-homopolymers).
const CANONICAL_PAS_PLUS: [&[u8; 6]; 9] = [
    b"AATAAA", b"ATTAAA", b"AGTAAA", b"TATAAA", b"CATAAA", b"GATAAA", b"AATATA", b"AATACA",
    b"AATAGA",
];

/// Reverse-complemented canonical PAS hexamers on the genomic `+` reference for `-`-strand genes.
const CANONICAL_PAS_MINUS: [&[u8; 6]; 9] = [
    b"TTTATT", b"TTTAAT", b"TTTACT", b"TTTATA", b"TTTATG", b"TTTATC", b"TATATT", b"TGTATT",
    b"TCTATT",
];

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

/// Match quality between a `LongReadChain` and a hybrid `SpliceGraph`.
#[derive(Copy, Clone, Debug, Default)]
struct ChainGraphMatch {
    shared_juncs: usize,
    exon_ov_bp: u32,
    exact_strand: bool,
}

/// Computes exact exon-block and splice-junction match between `chain` and an existing hybrid
/// `graph`. Returns `None` if the chain only spans across an intronic gap (0 shared junctions AND
/// 0 exon-block overlap) or is strand-incompatible.
fn match_chain_to_hybrid_graph(
    chain: &LongReadChain,
    graph: &SpliceGraph,
    sr_junctions: &[(u32, u32, f32)],
) -> Option<ChainGraphMatch> {
    if graph.exons.is_empty()
        || chain.start >= chain.end
        || chain.support <= 0.0
        || !chain.support.is_finite()
        || !strands_compatible(chain.strand, graph.strand)
    {
        return None;
    }
    if graph.start < graph.end && (chain.end <= graph.start || chain.start >= graph.end) {
        return None;
    }

    let mut shared_juncs = 0usize;
    if !sr_junctions.is_empty() && !chain.introns.is_empty() {
        for &(d, a) in &chain.introns {
            let hits = sr_junctions.iter().any(|&(sd, sa, _)| {
                d.abs_diff(sd) <= ONT_SPLICE_SNAP_TOL_BP && a.abs_diff(sa) <= ONT_SPLICE_SNAP_TOL_BP
            });
            if hits {
                shared_juncs += 1;
            }
        }
    }

    // Two-pointer exact base-pair overlap between chain exon blocks and `graph.exons`.
    let c_exons = chain_exons(chain);
    let mut exon_ov_bp = 0u32;
    let mut ci = 0usize;
    let mut gi = 0usize;
    while ci < c_exons.len() && gi < graph.exons.len() {
        let (cs, ce) = c_exons[ci];
        let gs = graph.exons[gi].start;
        let ge = graph.exons[gi].end;
        let ov_s = cs.max(gs);
        let ov_e = ce.min(ge);
        if ov_e > ov_s {
            exon_ov_bp = exon_ov_bp.saturating_add(ov_e - ov_s);
        }
        if ce <= ge {
            ci += 1;
        } else {
            gi += 1;
        }
    }

    // Never match a chain solely because an unspliced intronic island lies inside its intron gap.
    if shared_juncs == 0 && exon_ov_bp == 0 {
        return None;
    }

    // Prevent low-support multi-exon long reads from hijacking tiny unspliced single-exon islands.
    if sr_junctions.is_empty()
        && !chain.introns.is_empty()
        && (exon_ov_bp < 50 || chain.support < MIN_NOVEL_CANONICAL_LR_JUNC_SUPPORT)
    {
        return None;
    }

    let exact_strand = chain.strand != Strand::Unstranded && chain.strand == graph.strand;
    Some(ChainGraphMatch {
        shared_juncs,
        exon_ov_bp,
        exact_strand,
    })
}

/// Fuses overlapping long-read chains from `tile_group` across all `SpliceGraph`s in a `TileGroup`,
/// assigning each `LongReadChain` to **at most ONE** best-matching `SpliceGraph` using deterministic
/// ranking (`shared splice junctions > exon-block overlap bp > exact strand match > earliest
/// graph.start`). Eliminates cross-locus and intronic-island duplicate chain cloning.
pub fn fuse_long_reads_into_graphs(
    graphs: &mut [SpliceGraph],
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    if tile_group.long_read_samples.is_empty() || graphs.is_empty() {
        return;
    }

    let sr_juncs_per_graph: Vec<Vec<(u32, u32, f32)>> =
        graphs.iter().map(collect_graph_splice_junctions).collect();

    // Build start-sorted interval index with prefix max_end for fast O(log G + overlap) lookup.
    let mut order: Vec<usize> = (0..graphs.len()).collect();
    order.sort_unstable_by_key(|&gi| (graphs[gi].start, graphs[gi].end, gi));
    let mut prefix_max_end: Vec<u32> = Vec::with_capacity(order.len());
    let mut run_max = 0u32;
    for &gi in &order {
        run_max = run_max.max(graphs[gi].end);
        prefix_max_end.push(run_max);
    }

    let mut assigned: Vec<Vec<LongReadChain>> = vec![Vec::new(); graphs.len()];

    for lr_sample in &tile_group.long_read_samples {
        for c in &lr_sample.chains {
            if c.start >= c.end || c.support <= 0.0 || !c.support.is_finite() {
                continue;
            }
            // All graphs with `graph.start < c.end` lie in `order[..hi]`.
            let hi = order.partition_point(|&gi| graphs[gi].start < c.end);
            if hi == 0 || prefix_max_end[hi - 1] <= c.start {
                continue;
            }

            let mut best: Option<(usize, ChainGraphMatch)> = None;
            // Walk backward while `prefix_max_end[pos] > c.start` to skip disjoint earlier loci.
            let mut pos = hi;
            while pos > 0 {
                pos -= 1;
                if prefix_max_end[pos] <= c.start {
                    break;
                }
                let gi = order[pos];
                let g = &graphs[gi];
                if g.end <= c.start {
                    continue;
                }
                let Some(m) = match_chain_to_hybrid_graph(c, g, &sr_juncs_per_graph[gi]) else {
                    continue;
                };
                let is_better = match best {
                    None => true,
                    Some((b_gi, bm)) => {
                        (
                            m.shared_juncs,
                            m.exon_ov_bp,
                            m.exact_strand,
                            std::cmp::Reverse(g.start),
                            std::cmp::Reverse(gi),
                        ) > (
                            bm.shared_juncs,
                            bm.exon_ov_bp,
                            bm.exact_strand,
                            std::cmp::Reverse(graphs[b_gi].start),
                            std::cmp::Reverse(b_gi),
                        )
                    }
                };
                if is_better {
                    best = Some((gi, m));
                }
            }

            if let Some((best_gi, _)) = best {
                let mut copy = c.clone();
                let target_strand = graphs[best_gi].strand;
                if copy.strand == Strand::Unstranded && target_strand != Strand::Unstranded {
                    copy.strand = target_strand;
                }
                assigned[best_gi].push(copy);
            }
        }
    }

    // Compute safe inter-locus bounds `(left_neighbor_end, right_neighbor_start)` for each graph
    // strictly from neighboring same-strand SPLICED genes (`!sr_juncs.is_empty()`), so hybrid
    // long-read augmentation never fuses adjacent multi-exon genes while NEVER letting an
    // unspliced single-exon coverage-gap 3' UTR fragment (e.g. a 700 bp UTR island downstream
    // of a 60 bp dropout) block a spliced gene's verified long-read 3' UTR extension!
    let is_spliced_graph: Vec<bool> = sr_juncs_per_graph.iter().map(|v| !v.is_empty()).collect();

    let mut safe_bounds: Vec<(u32, u32)> = vec![(0, u32::MAX); graphs.len()];
    for strand in [Strand::Plus, Strand::Minus, Strand::Unstranded] {
        let mut s_order: Vec<usize> = (0..graphs.len())
            .filter(|&gi| graphs[gi].strand == strand)
            .collect();
        s_order.sort_unstable_by_key(|&gi| (graphs[gi].start, graphs[gi].end, gi));
        let mut max_prev_end = 0u32;
        for &gi in &s_order {
            if max_prev_end > 0 && max_prev_end <= graphs[gi].start {
                safe_bounds[gi].0 = max_prev_end;
            }
            if is_spliced_graph[gi] {
                max_prev_end = max_prev_end.max(graphs[gi].end);
            }
        }
        let mut min_next_start = u32::MAX;
        for &gi in s_order.iter().rev() {
            if min_next_start < u32::MAX && graphs[gi].end <= min_next_start {
                safe_bounds[gi].1 = min_next_start;
            }
            if is_spliced_graph[gi] {
                min_next_start = min_next_start.min(graphs[gi].start);
            }
        }
    }

    let mut extended_utrs: Vec<(usize, Strand, u32, u32)> = Vec::new();
    for (gi, raw_chains) in assigned.into_iter().enumerate() {
        if !raw_chains.is_empty() {
            let old_s = graphs[gi].start;
            let old_e = graphs[gi].end;
            let was_spliced = is_spliced_graph[gi];
            fuse_chains_into_single_graph(
                &mut graphs[gi],
                raw_chains,
                &sr_juncs_per_graph[gi],
                safe_bounds[gi],
                tile_group,
                calib,
                fasta,
                chrom_id,
            );
            if was_spliced {
                match graphs[gi].strand {
                    Strand::Plus if graphs[gi].end > old_e + 20 => {
                        extended_utrs.push((gi, Strand::Plus, old_e, graphs[gi].end));
                    }
                    Strand::Minus if graphs[gi].start + 20 < old_s => {
                        extended_utrs.push((gi, Strand::Minus, graphs[gi].start, old_s));
                    }
                    _ => {}
                }
            }
        }
    }

    // If a spliced gene extended its 3' UTR continuously across an unspliced single-exon
    // coverage-gap UTR fragment (0 splice edges, no -G guides), retire the subsumed fragment!
    if !extended_utrs.is_empty() {
        for (gi, g) in graphs.iter_mut().enumerate() {
            if is_spliced_graph[gi] || g.edges.is_empty() || !g.guide_transcripts.is_empty() {
                continue;
            }
            let subsumed = extended_utrs.iter().any(|&(src_gi, st, ext_s, ext_e)| {
                src_gi != gi
                    && st == g.strand
                    && g.start >= ext_s.saturating_sub(50)
                    && g.end <= ext_e.saturating_add(100)
            });
            if subsumed {
                g.edges.clear();
            }
        }
    }
}

/// Fuses overlapping long-read chains from `tile_group` into `graph` using short-read & FASTA
/// splice snapping, nascent-physics 5' truncation scoring, nascent-TTZ-gated internal poly(A)
/// priming rejection, and high-confidence `PhasedSubpath` integration.
///
/// Works seamlessly in both hybrid (`--rna + --long [+ --nascent]`) and pure long-read
/// (`--long [+ --nascent]` where `graph.exons` starts empty) modes. In hybrid mode, requires
/// actual exon-block overlap or a shared splice junction so intronic islands never clone chains.
pub fn fuse_long_reads_into_graph(
    graph: &mut SpliceGraph,
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    if tile_group.long_read_samples.is_empty() {
        return;
    }

    let is_pure_long_read = graph.exons.is_empty();
    let target_strand = graph.strand;
    let sr_junctions = if is_pure_long_read {
        Vec::new()
    } else {
        collect_graph_splice_junctions(graph)
    };

    // 1. Collect strand-compatible overlapping chains deterministically across all long-read samples.
    let mut raw_chains: Vec<LongReadChain> = Vec::new();
    let has_bounds = graph.start < graph.end;
    for lr_sample in &tile_group.long_read_samples {
        for c in &lr_sample.chains {
            if c.start >= c.end || c.support <= 0.0 || !c.support.is_finite() {
                continue;
            }
            if is_pure_long_read {
                if has_bounds && (c.end <= graph.start || c.start >= graph.end) {
                    continue;
                }
                if target_strand == Strand::Unstranded {
                    if c.strand != Strand::Unstranded {
                        continue;
                    }
                } else if !strands_compatible(c.strand, target_strand) {
                    continue;
                }
            } else if match_chain_to_hybrid_graph(c, graph, &sr_junctions).is_none() {
                continue;
            }
            let mut copy = c.clone();
            if copy.strand == Strand::Unstranded && target_strand != Strand::Unstranded {
                copy.strand = target_strand;
            }
            raw_chains.push(copy);
        }
    }

    if raw_chains.is_empty() {
        return;
    }

    fuse_chains_into_single_graph(
        graph,
        raw_chains,
        &sr_junctions,
        (0, u32::MAX),
        tile_group,
        calib,
        fasta,
        chrom_id,
    );
}

#[allow(clippy::too_many_arguments)]
fn fuse_chains_into_single_graph(
    graph: &mut SpliceGraph,
    raw_chains: Vec<LongReadChain>,
    sr_junctions: &[(u32, u32, f32)],
    neighbor_bounds: (u32, u32),
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    let is_pure_long_read = graph.exons.is_empty();
    let target_strand = graph.strand;
    let (is_noisy_lr, _noise_sev) = cohort_lr_noise_profile(calib);
    let (has_noncanon_noise, _) = cohort_lr_noncanon_profile(calib);

    // 2. Pre-graph consensus splice-junction clustering & exon-end collapsing:
    //    - In noisy standalone ONT mode, repair tiny skips / indel micro-exons and snap jittered
    //      introns via read-count mode + canonical FASTA GT-AG/GC-AG/AT-AC clustering.
    //    - In clean PacBio standalone and hybrid modes, use exact Priority-1 SR / Priority-2 FASTA
    //      snapping (`snap_and_collapse_chains`) so zero PacBio sensitivity is lost and no noisy
    //      ONT artifacts are collapsed into spurious novel hybrid introns.
    let mut snapped_chains = if is_pure_long_read && is_noisy_lr {
        consensus_cluster_and_collapse_chains(
            raw_chains,
            target_strand,
            is_noisy_lr,
            has_noncanon_noise,
            &[],
            fasta,
            chrom_id,
        )
    } else {
        snap_and_collapse_chains(raw_chains, sr_junctions, is_noisy_lr, &[], fasta, chrom_id)
    };
    if snapped_chains.is_empty() {
        return;
    }

    // 2b. For pure long-read mode, apply noise-adaptive pre-graph filtering (noisy ONT /
    //     non-canonical contaminated libraries) or 1.5% non-canonical flanking guard (clean PacBio).
    if is_pure_long_read {
        snapped_chains = filter_pure_long_read_chains_pre_graph(
            snapped_chains,
            target_strand,
            is_noisy_lr,
            has_noncanon_noise,
            &[],
            &[],
            fasta,
            chrom_id,
            true,
        );
        if snapped_chains.is_empty() {
            return;
        }
    }

    finalize_fused_graph(
        graph,
        snapped_chains,
        None,
        is_pure_long_read,
        is_noisy_lr,
        &[],
        None,
        neighbor_bounds,
        tile_group,
        calib,
        fasta,
        chrom_id,
    );
}

#[allow(clippy::too_many_arguments)]
fn finalize_fused_graph(
    graph: &mut SpliceGraph,
    mut snapped_chains: Vec<LongReadChain>,
    peak_end_supps: Option<&[(f32, f32)]>,
    is_pure_long_read: bool,
    is_noisy_lr: bool,
    locus_guides: &[&GuideTranscript],
    guide_evidence_chains: Option<&[LongReadChain]>,
    neighbor_bounds: (u32, u32),
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    let target_strand = graph.strand;
    if snapped_chains.is_empty() {
        return;
    }

    // 3. Score 5' completeness (nascent TSS pause + BoundaryNet p_tss + sibling/graph nesting)
    //    and detect internal poly(A) priming (genomic A-tract + no PAS + no nascent TTZ drop).
    let sibling_nested = compute_5p_sibling_nesting(&snapped_chains, target_strand);
    let mut is_5p_truncated_flags = vec![false; snapped_chains.len()];

    let chain_tss_supp = |j: usize, chains: &[LongReadChain]| -> f32 {
        peak_end_supps
            .and_then(|v| v.get(j))
            .map(|&(t, _)| t)
            .unwrap_or(chains[j].support)
    };
    let chain_tes_supp = |j: usize, chains: &[LongReadChain]| -> f32 {
        peak_end_supps
            .and_then(|v| v.get(j))
            .map(|&(_, e)| e)
            .unwrap_or(chains[j].support)
    };

    for idx in 0..snapped_chains.len() {
        let eff_strand = if snapped_chains[idx].strand != Strand::Unstranded {
            snapped_chains[idx].strand
        } else {
            target_strand
        };
        let (has_sib, max_sib_supp) = sibling_nested[idx];
        let tss_pos_i = match eff_strand {
            Strand::Minus => snapped_chains[idx].end,
            Strand::Plus | Strand::Unstranded => snapped_chains[idx].start,
        };
        let tss_group_supp: f32 = snapped_chains
            .iter()
            .enumerate()
            .filter(|&(_, c2)| {
                let s2 = if c2.strand != Strand::Unstranded {
                    c2.strand
                } else {
                    target_strand
                };
                if s2 != eff_strand {
                    return false;
                }
                let t2 = match s2 {
                    Strand::Minus => c2.end,
                    Strand::Plus | Strand::Unstranded => c2.start,
                };
                t2.abs_diff(tss_pos_i) <= 50
            })
            .map(|(j, _)| chain_tss_supp(j, &snapped_chains))
            .sum();
        let (fp_score, is_nested) = score_five_prime_completeness(
            &snapped_chains[idx],
            tss_group_supp,
            peak_end_supps.is_some(),
            eff_strand,
            has_sib,
            max_sib_supp,
            is_noisy_lr,
            graph,
            tile_group,
            calib,
        );
        snapped_chains[idx].five_prime_complete = fp_score;
        is_5p_truncated_flags[idx] = is_nested && fp_score < FIVE_PRIME_TRUNCATED_THRESH;

        let tes_pos_i = match eff_strand {
            Strand::Minus => snapped_chains[idx].start,
            Strand::Plus | Strand::Unstranded => snapped_chains[idx].end,
        };
        let tes_group_supp: f32 = snapped_chains
            .iter()
            .enumerate()
            .filter(|&(_, c2)| {
                let s2 = if c2.strand != Strand::Unstranded {
                    c2.strand
                } else {
                    target_strand
                };
                if s2 != eff_strand {
                    return false;
                }
                let t2 = match s2 {
                    Strand::Minus => c2.start,
                    Strand::Plus | Strand::Unstranded => c2.end,
                };
                t2.abs_diff(tes_pos_i) <= LONG_READ_END_CLUSTER_TOL_BP
            })
            .map(|(j, _)| chain_tes_supp(j, &snapped_chains))
            .sum();

        let has_downstream_cont = if is_pure_long_read && !snapped_chains[idx].introns.is_empty() {
            let cont_supp: f32 = snapped_chains
                .iter()
                .enumerate()
                .filter(|&(j, c2)| {
                    if j == idx || c2.introns.is_empty() {
                        return false;
                    }
                    let s2 = if c2.strand != Strand::Unstranded {
                        c2.strand
                    } else {
                        target_strand
                    };
                    if s2 != eff_strand {
                        return false;
                    }
                    match eff_strand {
                        Strand::Minus => {
                            c2.end > tes_pos_i && c2.start.saturating_add(100) < tes_pos_i
                        }
                        Strand::Plus | Strand::Unstranded => {
                            c2.start < tes_pos_i && c2.end > tes_pos_i.saturating_add(100)
                        }
                    }
                })
                .map(|(_, c2)| c2.support)
                .sum();
            cont_supp >= (0.25 * tes_group_supp).max(2.0)
        } else {
            true
        };

        snapped_chains[idx].is_internal_priming_suspect = detect_internal_priming(
            &snapped_chains[idx],
            tes_group_supp,
            has_downstream_cont,
            eff_strand,
            graph,
            tile_group,
            calib,
            fasta,
            chrom_id,
        );
    }

    // Determine consistent sample dimension `n_samples` for graph edges / exons / phased subpaths.
    let n_samples = graph
        .exons
        .iter()
        .map(|e| e.cov_per_sample.len())
        .chain(graph.edges.iter().map(|e| e.cov_per_sample.len()))
        .max()
        .unwrap_or(0)
        .max(calib.num_rna())
        .max(1);

    // 4. Augment the SpliceGraph structure:
    //    - In pure long-read mode, select expressed -G guides with jitter-resistant TSS/TES
    //      endpoints (using un-collapsed per-chain evidence when available so UTR-variants and
    //      5'-truncation distributions are preserved), snap matching chain tips to avoid slivers,
    //      and build DAG topology (snapping shared noisy-ONT terminal cuts on a topology-only
    //      copy so novel chains preserve exact 2D-refined `(start, end)` on `graph.long_read_chains`).
    //    - In hybrid mode, add high-support canonical missing junctions/exons and valid TSS/TES.
    if is_pure_long_read {
        if !locus_guides.is_empty() {
            graph.has_guide_locus_overlap = true;
        }
        let mut ev_buf_opt: Option<Vec<LongReadChain>> = None;
        let expressed_guides = if !locus_guides.is_empty() && target_strand != Strand::Unstranded {
            let eg = if let Some(raw_ev) = guide_evidence_chains {
                #[derive(Copy, Clone)]
                struct RefChainMeta {
                    tes: u32,
                    is_5p_trunc: bool,
                    is_prime: bool,
                }
                let mut ref_by_introns: HashMap<&[(u32, u32)], RefChainMeta> =
                    HashMap::with_capacity(snapped_chains.len());
                for (j, sc) in snapped_chains.iter().enumerate() {
                    let ref_tes = match target_strand {
                        Strand::Minus => sc.start,
                        Strand::Plus | Strand::Unstranded => sc.end,
                    };
                    ref_by_introns.insert(
                        sc.introns.as_slice(),
                        RefChainMeta {
                            tes: ref_tes,
                            is_5p_trunc: is_5p_truncated_flags[j],
                            is_prime: sc.is_internal_priming_suspect,
                        },
                    );
                }
                let mut ev_buf: Vec<LongReadChain> = Vec::with_capacity(raw_ev.len());
                let mut ev_5p_trunc: Vec<bool> = Vec::with_capacity(raw_ev.len());
                for rc in raw_ev {
                    let mut rc_copy = rc.clone();
                    let raw_tes = match target_strand {
                        Strand::Minus => rc_copy.start,
                        Strand::Plus | Strand::Unstranded => rc_copy.end,
                    };
                    let mut trunc_flag = false;
                    if let Some(&meta) = ref_by_introns.get(rc_copy.introns.as_slice()) {
                        // Preserve the chain-level 5'-nesting truncation flag separately from
                        // single-refined `downstream_5p` so slight 5' shifts never veto valid
                        // co-existing 3' APA or bimodal inward alt-TSS clusters.
                        trunc_flag = meta.is_5p_trunc;
                        if meta.is_prime && raw_tes.abs_diff(meta.tes) <= 75 {
                            rc_copy.is_internal_priming_suspect = true;
                        }
                    }
                    ev_buf.push(rc_copy);
                    ev_5p_trunc.push(trunc_flag);
                }
                let out = select_and_resolve_expressed_lr_guides(
                    locus_guides,
                    &ev_buf,
                    &ev_5p_trunc,
                    target_strand,
                    is_noisy_lr,
                    tile_group,
                    fasta,
                    chrom_id,
                );
                ev_buf_opt = Some(ev_buf);
                out
            } else {
                select_and_resolve_expressed_lr_guides(
                    locus_guides,
                    &snapped_chains,
                    &is_5p_truncated_flags,
                    target_strand,
                    is_noisy_lr,
                    tile_group,
                    fasta,
                    chrom_id,
                )
            };
            eg
        } else {
            Vec::new()
        };

        let mut peak_end_supps_buf: Option<Vec<(f32, f32)>> = None;
        if !expressed_guides.is_empty() {
            peak_end_supps_buf = split_snapped_chains_for_multi_utr_guides(
                &mut snapped_chains,
                &mut is_5p_truncated_flags,
                peak_end_supps,
                ev_buf_opt.as_deref().or(guide_evidence_chains),
                &expressed_guides,
                target_strand,
            );
            snap_chains_to_resolved_guides(&mut snapped_chains, &expressed_guides);
        }
        let peak_end_supps_eff: Option<&[(f32, f32)]> =
            peak_end_supps_buf.as_deref().or(peak_end_supps);

        let has_spliced = snapped_chains.iter().any(|c| !c.introns.is_empty());
        let topo_chains_buf;
        let topo_chains: &[LongReadChain] =
            if is_noisy_lr && has_spliced && snapped_chains.len() > 1 {
                let mut copy = snapped_chains.clone();
                snap_shared_terminal_exon_ends(&mut copy, target_strand, &expressed_guides);
                if !expressed_guides.is_empty() {
                    snap_chains_to_resolved_guides(&mut copy, &expressed_guides);
                }
                topo_chains_buf = copy;
                &topo_chains_buf
            } else {
                &snapped_chains
            };
        build_pure_long_read_graph_topology(
            graph,
            topo_chains,
            peak_end_supps_eff,
            &is_5p_truncated_flags,
            expressed_guides,
            n_samples,
            is_noisy_lr,
            tile_group,
            fasta,
            chrom_id,
        );
    } else {
        augment_hybrid_graph_topology(
            graph,
            &snapped_chains,
            &is_5p_truncated_flags,
            n_samples,
            is_noisy_lr,
            neighbor_bounds,
            tile_group,
            calib,
            fasta,
            chrom_id,
        );
    }

    // 5. Emit high-confidence `PhasedSubpath { is_long_read: true, is_gapped: false }` entries
    //    for all mapped multi-intron chains (including 5'-truncated and multi-exon internal-primed
    //    chains so their real internal splice junctions still phase distant bubbles!).
    emit_long_read_phased_subpaths(graph, &snapped_chains, n_samples, calib);

    // 6. Store deterministically sorted snapped + scored chains on `graph.long_read_chains`.
    if graph.long_read_chains.is_empty() {
        graph.long_read_chains = snapped_chains;
    } else {
        graph.long_read_chains.extend(snapped_chains);
        sort_chains_det(&mut graph.long_read_chains);
    }
}

/// Infers strand for an unstranded spliced chain using FASTA canonical splice dinucleotides.
fn infer_unstranded_chain_strand(
    chain: &LongReadChain,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Strand {
    if chain.strand != Strand::Unstranded || chain.introns.is_empty() {
        return chain.strand;
    }
    let Some(fa) = fasta else {
        return Strand::Unstranded;
    };
    let mut plus_score = 0.0f32;
    let mut minus_score = 0.0f32;
    for &(d, a) in &chain.introns {
        if d < a {
            plus_score += splice_dinucleotide_logodds(Some(fa), chrom_id, d, a, Strand::Plus);
            minus_score += splice_dinucleotide_logodds(Some(fa), chrom_id, d, a, Strand::Minus);
        }
    }
    if plus_score >= minus_score + 2.0 && plus_score > 0.0 {
        Strand::Plus
    } else if minus_score >= plus_score + 2.0 && minus_score > 0.0 {
        Strand::Minus
    } else {
        Strand::Unstranded
    }
}

/// Partitions chains into exon-block connected components using a deterministic `O(B log B)`
/// sweep-line + Union-Find over exon intervals (NOT raw genomic span overlap!), so adjacent
/// non-overlapping genes and same-strand intron-nested genes are never bridged into mega-loci.
fn partition_chains_by_exon_blocks(
    chains: Vec<LongReadChain>,
) -> Vec<(u32, u32, Vec<LongReadChain>)> {
    let n = chains.len();
    if n == 0 {
        return Vec::new();
    }

    struct Dsu {
        parent: Vec<usize>,
    }
    impl Dsu {
        fn new(n: usize) -> Self {
            Self {
                parent: (0..n).collect(),
            }
        }
        fn find(&mut self, mut x: usize) -> usize {
            while self.parent[x] != x {
                let p = self.parent[x];
                self.parent[x] = self.parent[p];
                x = p;
            }
            x
        }
        fn union(&mut self, a: usize, b: usize) {
            let ra = self.find(a);
            let rb = self.find(b);
            if ra != rb {
                if ra < rb {
                    self.parent[rb] = ra;
                } else {
                    self.parent[ra] = rb;
                }
            }
        }
    }

    let mut blocks: Vec<(u32, u32, usize)> = Vec::with_capacity(n * 3);
    for (ci, c) in chains.iter().enumerate() {
        for (bs, be) in chain_exons(c) {
            if bs < be {
                blocks.push((bs, be, ci));
            }
        }
    }
    blocks.sort_unstable();

    let mut dsu = Dsu::new(n);
    let mut cur_end = 0u32;
    let mut cur_rep: Option<usize> = None;
    for (bs, be, ci) in blocks {
        if let Some(rep) = cur_rep {
            if bs < cur_end {
                dsu.union(rep, ci);
                cur_end = cur_end.max(be);
                continue;
            }
        }
        cur_rep = Some(ci);
        cur_end = be;
    }

    let mut groups: BTreeMap<usize, Vec<LongReadChain>> = BTreeMap::new();
    for (ci, c) in chains.into_iter().enumerate() {
        let root = dsu.find(ci);
        groups.entry(root).or_default().push(c);
    }

    let mut out: Vec<(u32, u32, Vec<LongReadChain>)> = Vec::with_capacity(groups.len());
    for (_, mut chs) in groups {
        sort_chains_det(&mut chs);
        let ls = chs.iter().map(|c| c.start).min().unwrap_or(0);
        let le = chs.iter().map(|c| c.end).max().unwrap_or(0);
        if ls < le {
            out.push((ls, le, chs));
        }
    }
    out.sort_unstable_by_key(|&(s, e, _)| (s, e));
    out
}

/// Reorients spliced long-read chains whose introns are predominantly reverse-complement
/// canonical (`CT-AC` / `CT-GC` / `GT-AT`) on their assigned strand (e.g. unoriented cDNA aligned
/// with `minimap2 -u f`, which forces `ts:A:+` on reverse-complement reads).
///
/// When `has_antisense_contam` is true (Pass-1 detected `>= 5%` `CT-AC` junctions), flips any
/// chain with `rev_canon > fwd_canon && rev_score >= fwd_score + 2.0`. On clean libraries, only
/// flips unmistakable multi-intron chains (`rev_canon >= 2 && fwd_canon == 0`).
pub fn reorient_antisense_long_read_chain(
    chain: &mut LongReadChain,
    has_antisense_contam: bool,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> bool {
    let Some(fa) = fasta else {
        return false;
    };
    if chain.introns.is_empty() || chain.strand == Strand::Unstranded {
        return false;
    }
    let flipped = chain.strand.flip();
    let mut fwd_canon = 0usize;
    let mut rev_canon = 0usize;
    let mut fwd_score = 0.0f32;
    let mut rev_score = 0.0f32;
    for &(d, a) in &chain.introns {
        if a < d.saturating_add(4) {
            continue;
        }
        let fl = splice_dinucleotide_logodds(Some(fa), chrom_id, d, a, chain.strand);
        let rl = splice_dinucleotide_logodds(Some(fa), chrom_id, d, a, flipped);
        if fl >= 0.5 {
            fwd_canon += 1;
        }
        if rl >= 0.5 {
            rev_canon += 1;
        }
        fwd_score += fl;
        rev_score += rl;
    }
    let should_flip = if has_antisense_contam {
        rev_canon > fwd_canon && rev_score >= fwd_score + 2.0
    } else {
        rev_canon >= 2 && fwd_canon == 0 && rev_score >= fwd_score + 4.0
    };
    if should_flip {
        chain.strand = flipped;
        // Trailing A-clip on the wrong strand is not a valid 3' poly(A) tail on the flipped strand.
        chain.polya_support = 0.0;
        true
    } else {
        false
    }
}

/// Builds a sorted, non-overlapping piecewise-constant exon coverage RLE from `chains`
/// in `O(B log B)` for local flanking read-depth queries around splice sites and TSS/TES.
fn build_chain_exon_cov_rle(chains: &[LongReadChain]) -> Vec<(u32, u32, f32)> {
    let mut events: Vec<(u32, f32)> = Vec::with_capacity(chains.len() * 4);
    for c in chains {
        if c.support <= 0.0 || !c.support.is_finite() || c.start >= c.end {
            continue;
        }
        for (es, ee) in chain_exons(c) {
            if es < ee {
                events.push((es, c.support));
                events.push((ee, -c.support));
            }
        }
    }
    if events.is_empty() {
        return Vec::new();
    }
    events.sort_unstable_by_key(|&(pos, _)| pos);
    let mut rle: Vec<(u32, u32, f32)> = Vec::with_capacity(events.len() / 2);
    let mut cur_cov = 0.0f64;
    let mut i = 0usize;
    while i < events.len() {
        let pos = events[i].0;
        while i < events.len() && events[i].0 == pos {
            cur_cov += events[i].1 as f64;
            i += 1;
        }
        if i < events.len() {
            let next_pos = events[i].0;
            if next_pos > pos && cur_cov > 1e-6 {
                let cov_f32 = cur_cov as f32;
                if let Some(last) = rle.last_mut() {
                    if last.1 == pos && (last.2 - cov_f32).abs() <= 1e-4 {
                        last.1 = next_pos;
                        continue;
                    }
                }
                rle.push((pos, next_pos, cov_f32));
            }
        }
    }
    rle
}

/// Finds exact 1-bp mode of long-read 5' termini (`tss_ends`) within `±tol_bp` of `target_tss`
/// (0-based half-open coord: `exon.start` on `+`, `exon.end` on `-`).
fn find_exact_lr_tss_mode(
    tile_group: &TileGroup,
    strand: Strand,
    target_tss: u32,
    tol_bp: u32,
) -> Option<(u32, f32)> {
    if tile_group.long_read_samples.is_empty() || strand == Strand::Unstranded {
        return None;
    }
    let lo = target_tss.saturating_sub(tol_bp);
    let hi = target_tss.saturating_add(tol_bp);
    let mut by_pos: BTreeMap<u32, f32> = BTreeMap::new();
    for lr in &tile_group.long_read_samples {
        let idx = lr.tss_ends.partition_point(|&(p, _, _)| {
            let c = if strand == Strand::Minus {
                p.saturating_add(1)
            } else {
                p
            };
            c < lo
        });
        for &(p, st, w) in &lr.tss_ends[idx..] {
            let c = if strand == Strand::Minus {
                p.saturating_add(1)
            } else {
                p
            };
            if c > hi {
                break;
            }
            if st == strand && w > 0.0 && w.is_finite() {
                *by_pos.entry(c).or_insert(0.0) += w;
            }
        }
    }
    if by_pos.is_empty() {
        return None;
    }
    let mut total_w = 0.0f32;
    let mut best: Option<(u32, f32)> = None;
    for (c, tw) in by_pos {
        total_w += tw;
        let better = match best {
            None => true,
            Some((bp, btw)) => {
                tw > btw + 1e-6
                    || ((tw - btw).abs() <= 1e-6
                        && (c.abs_diff(target_tss) < bp.abs_diff(target_tss)
                            || (c.abs_diff(target_tss) == bp.abs_diff(target_tss)
                                && match strand {
                                    Strand::Minus => c > bp,
                                    Strand::Plus | Strand::Unstranded => c < bp,
                                })))
            }
        };
        if better {
            best = Some((c, tw));
        }
    }
    best.map(|(p, _)| (p, total_w))
}

/// Computes `±bandwidth` triangular-kernel density clusters from weighted 1-D genomic coordinates
/// `(pos, weight, polya_weight)`. Returns deterministically ordered clusters
/// `(mode_pos, total_w, polya_w, max_single_w)`.
fn cluster_1d_kde_modes(
    pts_map: &BTreeMap<u32, (f32, f32)>,
    bandwidth: u32,
    use_polya_weight: bool,
) -> Vec<(u32, f32, f32)> {
    if pts_map.is_empty() {
        return Vec::new();
    }
    let pts: Vec<(u32, f32, f32)> = pts_map
        .iter()
        .map(|(&p, &(w, pa))| (p, w, pa))
        .filter(|&(_, w, pa)| if use_polya_weight { pa > 0.0 } else { w > 0.0 })
        .collect();
    let m = pts.len();
    if m == 0 {
        return Vec::new();
    }
    let bw_f = (bandwidth.max(1) as f64) + 1.0;
    let mut kde = vec![0.0f64; m];
    for i in 0..m {
        let pi = pts[i].0;
        let lo = pts.partition_point(|&(p, _, _)| p < pi.saturating_sub(bandwidth));
        let hi = pts.partition_point(|&(p, _, _)| p <= pi.saturating_add(bandwidth));
        let mut s = 0.0f64;
        for &(pj, wj, paj) in &pts[lo..hi] {
            let d = pi.abs_diff(pj) as f64;
            let kernel = (1.0 - d / bw_f).max(0.0);
            let val = if use_polya_weight {
                paj as f64
            } else {
                wj as f64
            };
            s += val * kernel;
        }
        kde[i] = s;
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        kde[b]
            .total_cmp(&kde[a])
            .then_with(|| pts[b].2.total_cmp(&pts[a].2))
            .then_with(|| pts[b].1.total_cmp(&pts[a].1))
            .then_with(|| pts[a].0.cmp(&pts[b].0))
    });

    let mut claimed = vec![false; m];
    let mut out: Vec<(u32, f32, f32)> = Vec::new();
    for idx in order {
        if claimed[idx] {
            continue;
        }
        let center_p = pts[idx].0;
        let lo = pts.partition_point(|&(p, _, _)| p < center_p.saturating_sub(bandwidth));
        let hi = pts.partition_point(|&(p, _, _)| p <= center_p.saturating_add(bandwidth));
        let mut tot_w = 0.0f32;
        let mut tot_pa = 0.0f32;
        let mut best_p = center_p;
        let mut best_kde = -1.0f64;
        for j in lo..hi {
            if claimed[j] {
                continue;
            }
            claimed[j] = true;
            tot_w += pts[j].1;
            tot_pa += pts[j].2;
            if kde[j] > best_kde + 1e-9 || ((kde[j] - best_kde).abs() <= 1e-9 && pts[j].0 < best_p)
            {
                best_kde = kde[j];
                best_p = pts[j].0;
            }
        }
        out.push((best_p, tot_w, tot_pa));
    }
    out
}

/// Output of 2D truncation-aware endpoint refinement for a long-read intron chain or SE cluster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinedChainEnds {
    pub start: u32,
    pub end: u32,
    pub tes_conc: f32,
    pub tss_peak_supp: f32,
    pub tes_peak_supp: f32,
}

/// 2D truncation-aware endpoint estimator for long-read chains sharing an intron chain (or
/// mono-exonic cluster).
///
/// - **3' TES:** Prioritizes poly(A)-tailed read 3' ends (`±25 bp` triangular KDE peak, with
///   optional `-f` PAS `AATAAA`/`ATTAAA` tie-breaking in `-40..-10 bp` upstream and downstream
///   A-tract-without-PAS demotion) snapped to exact 1-bp `tile_group.polya_tes_ends`; otherwise
///   takes the dominant sharp `±25 bp` 3' density mode snapped to exact 1-bp `tile_group.tes_ends`.
/// - **5' TSS:** Under 5' truncation (`is_noisy_lr`), selects the **5'-most supported cluster**
///   (`w >= max(2, 15% of total)`, with singleton truncation rescue and extreme-outlier guard),
///   snapped to exact 1-bp `tile_group.tss_ends`; on clean PacBio (`!is_noisy_lr`), prefers the
///   dominant 5' mode unless an upstream cluster carries `>= 30%` support.
/// - Also reports exact `±50 bp` local peak support around the chosen TSS and TES (`tss_peak_supp`,
///   `tes_peak_supp`) so smeared 5'/3'-truncated sub-chains never masquerade as sharp TSS/TES peaks.
pub fn estimate_2d_chain_endpoints(
    chains: &[LongReadChain],
    strand: Strand,
    introns: &[(u32, u32)],
    is_noisy_lr: bool,
    tile_group: &TileGroup,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Option<RefinedChainEnds> {
    if chains.is_empty() {
        return None;
    }

    let first_donor = introns.first().map(|&(d, _)| d);
    let last_acc = introns.last().map(|&(_, a)| a);

    // 1. Collect raw 5' TSS and 3' TES weighted distributions from chains.
    let mut raw_tss: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
    let mut raw_tes: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
    let mut total_w = 0.0f32;
    let mut total_pa = 0.0f32;

    for c in chains {
        if c.support <= 0.0 || !c.support.is_finite() || c.start >= c.end {
            continue;
        }
        let (tss_p, tes_p) = match strand {
            Strand::Minus => (c.end, c.start),
            Strand::Plus | Strand::Unstranded => (c.start, c.end),
        };
        let tss_e = raw_tss.entry(tss_p).or_insert((0.0, 0.0));
        tss_e.0 += c.support;
        let tes_e = raw_tes.entry(tes_p).or_insert((0.0, 0.0));
        tes_e.0 += c.support;
        tes_e.1 += c.polya_support.max(0.0);
        total_w += c.support;
        total_pa += c.polya_support.max(0.0);
    }
    if raw_tss.is_empty() || raw_tes.is_empty() || total_w <= 0.0 {
        return None;
    }

    const KDE_BW: u32 = 25;

    let valid_tes = |p: u32| -> bool {
        match strand {
            Strand::Minus => first_donor.is_none_or(|fd| p < fd),
            Strand::Plus | Strand::Unstranded => last_acc.is_none_or(|la| p > la),
        }
    };
    let valid_tss = |p: u32| -> bool {
        match strand {
            Strand::Minus => last_acc.is_none_or(|la| p > la),
            Strand::Plus | Strand::Unstranded => first_donor.is_none_or(|fd| p < fd),
        }
    };

    // 2. 3' TES estimation: prioritize poly(A)-tailed reads when present, else dominant sharp mode.
    let use_polya = total_pa >= 1.0 && (total_pa >= 2.0 || total_pa >= 0.08 * total_w);
    let tes_clusters = cluster_1d_kde_modes(&raw_tes, KDE_BW, use_polya);
    let mut best_tes: Option<(u32, f32, f32)> = None; // (pos, score, raw_w)
    for (cl_p, cl_w, cl_pa) in tes_clusters {
        // Refine cluster peak against exact 1-bp long-read 3' terminus mode within ±25 bp.
        let refined_p =
            if let Some((mp, _, _)) = find_exact_lr_tes_mode(tile_group, strand, cl_p, KDE_BW) {
                if valid_tes(mp) {
                    mp
                } else {
                    cl_p
                }
            } else {
                cl_p
            };
        let pas_lo = if strand != Strand::Unstranded {
            FastaPriors::polya_hexamer_logodds(fasta, chrom_id, refined_p, strand)
        } else {
            0.0
        };
        let pas_mult = if pas_lo >= 1.5 {
            1.35f32
        } else if pas_lo > 0.0 {
            1.12f32
        } else {
            1.0f32
        };
        let is_atract_no_pas = strand != Strand::Unstranded
            && pas_lo <= 0.0
            && fasta
                .is_some_and(|fa| has_downstream_genomic_a_tract(fa, chrom_id, refined_p, strand));
        let atract_mult = if is_atract_no_pas { 0.45f32 } else { 1.0f32 };
        let base_w = if use_polya { cl_pa } else { cl_w };
        let score = base_w * pas_mult * atract_mult;
        let better = match best_tes {
            None => true,
            Some((bp, bsc, bw)) => {
                score > bsc + 1e-6
                    || ((score - bsc).abs() <= 1e-6
                        && (cl_w > bw + 1e-6
                            || ((cl_w - bw).abs() <= 1e-6
                                && match strand {
                                    Strand::Minus => refined_p < bp,
                                    Strand::Plus | Strand::Unstranded => refined_p > bp,
                                })))
            }
        };
        if better {
            best_tes = Some((refined_p, score, cl_w));
        }
    }
    let est_tes = best_tes.map(|(p, _, _)| p)?;

    // Measure 3' concentration fraction within ±75 bp of `est_tes`.
    let tes_near_w: f32 = raw_tes
        .range(est_tes.saturating_sub(75)..=est_tes.saturating_add(75))
        .map(|(_, &(w, _))| w)
        .sum();
    let tes_conc = (tes_near_w / total_w).clamp(0.0, 1.0);

    // 3. 5' TSS estimation:
    //    - On noisy/truncated long reads (`is_noisy_lr`), pick the 5'-most supported cluster
    //      (`>= max(2, 15% of total)`) with extreme-outlier & singleton-truncation guards.
    //    - On clean full-length PacBio (`!is_noisy_lr`), prefer the dominant 5' mode unless an
    //      upstream 5' cluster carries substantial support (`>= max(2, 30% of total)`), preventing
    //      rare 5'-extended reads from pulling clean PacBio TSS calls upstream.
    let mut tss_clusters = cluster_1d_kde_modes(&raw_tss, KDE_BW, false);
    let (dom_tss_p, dom_tss_w) = tss_clusters
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|&(p, w, _)| (p, w))
        .unwrap_or((est_tes, 0.0));

    // Sort 5'-most -> 3'-most in transcript orientation.
    match strand {
        Strand::Minus => tss_clusters.sort_by_key(|a| std::cmp::Reverse(a.0)),
        Strand::Plus | Strand::Unstranded => tss_clusters.sort_by_key(|a| a.0),
    }

    let anchor_ref = match strand {
        Strand::Minus => last_acc.unwrap_or(est_tes),
        Strand::Plus | Strand::Unstranded => first_donor.unwrap_or(est_tes),
    };

    let mut chosen_tss: Option<u32> = None;
    if !is_noisy_lr {
        let min_pb_cl_w = if total_w >= 4.0 {
            (0.30 * total_w).max(2.0).min(dom_tss_w)
        } else {
            dom_tss_w.max(1.0)
        };
        for &(cl_p, cl_w, _) in &tss_clusters {
            if cl_w < min_pb_cl_w {
                continue;
            }
            if cl_p != dom_tss_p && cl_w < 0.40 * total_w && cl_p.abs_diff(dom_tss_p) > 1_000 {
                continue;
            }
            chosen_tss = Some(cl_p);
            break;
        }
        if chosen_tss.is_none() {
            chosen_tss = Some(dom_tss_p);
        }
    } else {
        let min_tss_cl_w = if total_w >= 4.0 {
            (0.15 * total_w).max(2.0)
        } else {
            1.0
        };
        for &(cl_p, cl_w, _) in &tss_clusters {
            if cl_w < min_tss_cl_w {
                continue;
            }
            // Guard against low-fraction upstream 5' outliers (`< 25%` support sitting far
            // upstream of the dominant TSS cluster or creating >15 kb first exons).
            if cl_w < 0.25 * total_w {
                let exon_dist = cl_p.abs_diff(anchor_ref);
                let dom_dist = cl_p.abs_diff(dom_tss_p);
                if exon_dist > 15_000 || dom_dist > 1_500 {
                    continue;
                }
            }
            chosen_tss = Some(cl_p);
            break;
        }
    }

    // Singleton truncation rescue: when all reads are spread singletons (no cluster >= min_tss_cl_w),
    // pick the 5'-most cluster within 1,500 bp of the next cluster (or 2,500 bp of the median).
    let chosen_tss = chosen_tss.unwrap_or_else(|| {
        let mut cum = 0.0f32;
        let half = 0.5 * total_w;
        let mut med_tss = dom_tss_p;
        for &(cl_p, cl_w, _) in &tss_clusters {
            cum += cl_w;
            if cum >= half {
                med_tss = cl_p;
                break;
            }
        }
        for i in 0..tss_clusters.len() {
            let p = tss_clusters[i].0;
            let near_next = tss_clusters
                .get(i + 1)
                .is_some_and(|&(np, _, _)| p.abs_diff(np) <= 1_500);
            if near_next || p.abs_diff(med_tss) <= 2_500 {
                return p;
            }
        }
        med_tss
    });

    // Refine chosen 5' TSS against exact 1-bp `tile_group.tss_ends` within ±25 bp.
    let est_tss =
        if let Some((mp, _)) = find_exact_lr_tss_mode(tile_group, strand, chosen_tss, KDE_BW) {
            if valid_tss(mp) {
                mp
            } else {
                chosen_tss
            }
        } else {
            chosen_tss
        };

    let tss_peak_supp: f32 = raw_tss
        .range(est_tss.saturating_sub(50)..=est_tss.saturating_add(50))
        .map(|(_, &(w, _))| w)
        .sum::<f32>()
        .clamp(1.0_f32.min(total_w), total_w);
    let tes_peak_supp: f32 = raw_tes
        .range(est_tes.saturating_sub(50)..=est_tes.saturating_add(50))
        .map(|(_, &(w, _))| w)
        .sum::<f32>()
        .clamp(1.0_f32.min(total_w), total_w);

    let (mut est_start, mut est_end) = match strand {
        Strand::Minus => (est_tes, est_tss),
        Strand::Plus | Strand::Unstranded => (est_tss, est_tes),
    };
    if let Some(fd) = first_donor {
        if est_start >= fd {
            est_start = fd.saturating_sub(1);
        }
    }
    if let Some(la) = last_acc {
        if est_end <= la {
            est_end = la.saturating_add(1);
        }
    }
    if est_start >= est_end {
        return None;
    }
    Some(RefinedChainEnds {
        start: est_start,
        end: est_end,
        tes_conc,
        tss_peak_supp,
        tes_peak_supp,
    })
}

/// Collapses all observations sharing each distinct intron chain inside a pure `--long` locus
/// onto a single 2D truncation-aware `(start, end)` `LongReadChain` BEFORE graph construction,
/// returning aligned per-chain `(tss_peak_supp, tes_peak_supp)` peak endpoint weights.
fn refine_pure_lr_locus_chain_endpoints(
    chains: Vec<LongReadChain>,
    strand: Strand,
    is_noisy_lr: bool,
    tile_group: &TileGroup,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> (Vec<LongReadChain>, Vec<(f32, f32)>) {
    if chains.is_empty() {
        return (chains, Vec::new());
    }
    let mut by_introns: BTreeMap<SmallVec<[(u32, u32); 6]>, Vec<LongReadChain>> = BTreeMap::new();
    for c in chains {
        by_introns.entry(c.introns.clone()).or_default().push(c);
    }

    let mut paired: Vec<(LongReadChain, (f32, f32))> = Vec::with_capacity(by_introns.len());
    for (introns, grp) in by_introns {
        let tot_sup: f32 = grp.iter().map(|c| c.support).sum();
        let tot_pa: f32 = grp.iter().map(|c| c.polya_support).sum();
        if tot_sup <= 0.0 {
            continue;
        }
        if let Some(ref_ends) = estimate_2d_chain_endpoints(
            &grp,
            strand,
            &introns,
            is_noisy_lr,
            tile_group,
            fasta,
            chrom_id,
        ) {
            paired.push((
                LongReadChain {
                    start: ref_ends.start,
                    end: ref_ends.end,
                    strand,
                    introns,
                    support: tot_sup,
                    polya_support: tot_pa,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                },
                (ref_ends.tss_peak_supp, ref_ends.tes_peak_supp),
            ));
        }
    }
    paired.sort_unstable_by(|(a, _), (b, _)| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.introns.as_slice().cmp(b.introns.as_slice()))
            .then_with(|| a.support.total_cmp(&b.support))
    });
    let mut out = Vec::with_capacity(paired.len());
    let mut peaks = Vec::with_capacity(paired.len());
    for (c, pk) in paired {
        out.push(c);
        peaks.push(pk);
    }
    (out, peaks)
}

#[inline]
fn chain_overlaps_se_guide(c: &LongReadChain, se_guides: &[(u32, u32)]) -> bool {
    if !c.introns.is_empty() || se_guides.is_empty() || c.start >= c.end {
        return false;
    }
    let c_len = c.end - c.start;
    if c_len < 100 || c.support < 1.0 {
        return false;
    }
    se_guides.iter().any(|&(gs, ge)| {
        let ov = c.end.min(ge).saturating_sub(c.start.max(gs));
        ov.saturating_mul(2) >= c_len
    })
}

/// Applies per-locus junction complexity cap (`MAX_PURE_LR_LOCUS_JUNCS`), caps non-canonical
/// junction webs when canonical junctions exist (prioritizing `-G` guide introns), and drops
/// noisy single-exon fragments inside spliced loci (protecting SE guides).
#[allow(clippy::too_many_arguments)]
fn finalize_pure_lr_locus_chains(
    mut chains: Vec<LongReadChain>,
    strand: Strand,
    is_noisy_lr: bool,
    has_noncanon_noise: bool,
    guide_juncs: &[(u32, u32)],
    se_guides: &[(u32, u32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Vec<LongReadChain> {
    if chains.is_empty() {
        return chains;
    }
    let has_spliced = chains.iter().any(|c| !c.introns.is_empty());
    if is_noisy_lr && has_spliced {
        chains.retain(|c| !c.introns.is_empty() || chain_overlaps_se_guide(c, se_guides));
        if chains.is_empty() {
            return chains;
        }
    }

    let mut junc_sup: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    for c in &chains {
        for &(d, a) in &c.introns {
            if d < a {
                *junc_sup.entry((d, a)).or_insert(0.0) += c.support;
            }
        }
    }

    // Cap pathological non-canonical webs inside loci that already have canonical junctions,
    // while always prioritizing exact `-G` guide introns and canonical (`>= 0.5`) junctions.
    let mut noncanon_juncs: Vec<((u32, u32), f32)> = Vec::new();
    let mut has_canon_junc = false;
    if fasta.is_some() {
        for (&k, &s) in &junc_sup {
            let is_guide = guide_juncs.binary_search(&k).is_ok();
            let canon = splice_dinucleotide_logodds(fasta, chrom_id, k.0, k.1, strand);
            if is_guide || canon >= 0.5 {
                has_canon_junc = true;
            } else {
                noncanon_juncs.push((k, s));
            }
        }
    }
    let max_nc_in_canon_locus = if has_noncanon_noise { 0usize } else { 12usize };
    let prune_nc_web = has_canon_junc && noncanon_juncs.len() > max_nc_in_canon_locus;

    if junc_sup.len() > MAX_PURE_LR_LOCUS_JUNCS || prune_nc_web {
        let mut kept: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut canon_ranked: Vec<((u32, u32), f32, f32, bool)> = Vec::new();
        let mut nc_ranked: Vec<((u32, u32), f32, f32)> = Vec::new();
        for (&k, &s) in &junc_sup {
            let is_guide = guide_juncs.binary_search(&k).is_ok();
            let canon = splice_dinucleotide_logodds(fasta, chrom_id, k.0, k.1, strand);
            if is_guide || fasta.is_none() || canon >= 0.5 {
                canon_ranked.push((k, s, canon, is_guide));
            } else {
                nc_ranked.push((k, s, canon));
            }
        }
        canon_ranked.sort_by(|a, b| {
            b.3.cmp(&a.3)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        nc_ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        if has_canon_junc {
            nc_ranked.truncate(max_nc_in_canon_locus);
        }
        canon_ranked.truncate(MAX_PURE_LR_LOCUS_JUNCS);
        let rem_for_nc = MAX_PURE_LR_LOCUS_JUNCS.saturating_sub(canon_ranked.len());
        nc_ranked.truncate(rem_for_nc);
        for (k, _, _, _) in canon_ranked {
            kept.insert(k);
        }
        for (k, _, _) in nc_ranked {
            kept.insert(k);
        }
        chains.retain(|c| c.introns.iter().all(|intron| kept.contains(intron)));
    }

    sort_chains_det(&mut chains);
    chains
}

/// Summary of a spliced locus used to distinguish genuine mono-exonic genes from intronic/exonic
/// pre-mRNA/degradation fragments in standalone `--long` mode.
struct SplicedLocusSummary {
    start: u32,
    end: u32,
    total_support: f32,
    exons: Vec<(u32, u32)>,
    introns: Vec<(u32, u32)>,
}

fn summarize_spliced_loci(loci: &[(u32, u32, Vec<LongReadChain>)]) -> Vec<SplicedLocusSummary> {
    let mut out = Vec::with_capacity(loci.len());
    for (ls, le, chs) in loci {
        let mut total_support = 0.0f32;
        let mut raw_exons: Vec<(u32, u32)> = Vec::new();
        let mut raw_introns: BTreeSet<(u32, u32)> = BTreeSet::new();
        for c in chs {
            if c.introns.is_empty() {
                continue;
            }
            total_support += c.support;
            for (es, ee) in chain_exons(c) {
                raw_exons.push((es, ee));
            }
            for &(d, a) in &c.introns {
                if d < a {
                    raw_introns.insert((d, a));
                }
            }
        }
        if total_support <= 0.0 {
            continue;
        }
        raw_exons.sort_unstable();
        let mut merged_ex: Vec<(u32, u32)> = Vec::new();
        for (s, e) in raw_exons {
            if let Some(last) = merged_ex.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged_ex.push((s, e));
        }
        out.push(SplicedLocusSummary {
            start: *ls,
            end: *le,
            total_support,
            exons: merged_ex,
            introns: raw_introns.into_iter().collect(),
        });
    }
    out.sort_unstable_by_key(|s| (s.start, s.end));
    out
}

/// Checks overlap of a mono-exonic candidate `[s, e)` against same-strand spliced loci.
/// Returns `(inside_spliced_intron, max_host_intron_sup, overlaps_spliced_exon, max_ov_exon_spl_sup)`.
fn check_se_vs_spliced_loci(
    s: u32,
    e: u32,
    spliced: &[SplicedLocusSummary],
) -> (bool, f32, bool, f32) {
    let clen = e.saturating_sub(s).max(1) as u64;
    let mut inside_intron = false;
    let mut max_host_sup = 0.0f32;
    let mut ov_exon = false;
    let mut max_ov_exon_sup = 0.0f32;

    for loc in spliced {
        if loc.start >= e {
            break;
        }
        if loc.end <= s {
            continue;
        }
        let hits_ex = loc.exons.iter().any(|&(es, ee)| es < e && s < ee);
        if hits_ex {
            ov_exon = true;
            max_ov_exon_sup = max_ov_exon_sup.max(loc.total_support);
        }
        let in_intr = loc.introns.iter().any(|&(d, a)| {
            let ov = a.min(e).saturating_sub(d.max(s)) as u64;
            ov.saturating_mul(10) >= clen.saturating_mul(7)
        });
        if in_intr {
            inside_intron = true;
            max_host_sup = max_host_sup.max(loc.total_support);
        }
    }
    (inside_intron, max_host_sup, ov_exon, max_ov_exon_sup)
}

/// Builds confident, 2D-refined mono-exonic (SE) standalone `--long` loci:
/// 1. Absorbs unoriented cDNA unspliced reads lacking `ts`/`XS` into overlapping poly(A)-oriented
///    stranded SE clusters (fixing unoriented ONT cDNA where ~98% of unspliced reads lack `ts`).
/// 2. Orients remaining intergenic unstranded SE clusters using unambiguous upstream canonical
///    PAS hexamers (`AATAAA`/`ATTAAA`, exclusive to one strand) when `-f` FASTA is available.
/// 3. Pools overlapping unspliced reads per mono-exonic gene into one island before applying
///    support/length/3'-concentration/A-tract-priming filters, rejecting intronic pre-mRNA/debris
///    and spliced-gene partial fragments while protecting genuine mono-exonic genes even when a
///    few noisy spliced reads overlap them.
type LrLocusGroup = (u32, u32, Vec<LongReadChain>, Option<Vec<LongReadChain>>);
type StrandedSeLoci = (Vec<LrLocusGroup>, Vec<LrLocusGroup>, Vec<LrLocusGroup>);

#[allow(clippy::too_many_arguments)]
fn build_pure_lr_single_exon_loci(
    mut plus_se: Vec<LongReadChain>,
    mut minus_se: Vec<LongReadChain>,
    unstr_se: Vec<LongReadChain>,
    plus_spliced: &[SplicedLocusSummary],
    minus_spliced: &[SplicedLocusSummary],
    plus_se_guides: &[(u32, u32)],
    minus_se_guides: &[(u32, u32)],
    is_noisy_lr: bool,
    tile_group: &TileGroup,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> StrandedSeLoci {
    // Discard extreme >30 kb unspliced genomic artifacts before island clustering.
    const MAX_SE_READ_SPAN_BP: u32 = 30_000;
    plus_se.retain(|c| c.end.saturating_sub(c.start) <= MAX_SE_READ_SPAN_BP);
    minus_se.retain(|c| c.end.saturating_sub(c.start) <= MAX_SE_READ_SPAN_BP);

    // 1. Summarize initial stranded SE islands to absorb overlapping unstranded cDNA reads.
    let summarize_se = |chs: &[LongReadChain]| -> Vec<(u32, u32, f32, f32)> {
        if chs.is_empty() {
            return Vec::new();
        }
        let islands = partition_chains_by_exon_blocks(chs.to_vec());
        islands
            .into_iter()
            .map(|(s, e, grp)| {
                let sup: f32 = grp.iter().map(|c| c.support).sum();
                let pa: f32 = grp.iter().map(|c| c.polya_support).sum();
                (s, e, sup, pa)
            })
            .collect()
    };
    let plus_seeds = summarize_se(&plus_se);
    let minus_seeds = summarize_se(&minus_se);

    let overlap_seed = |s: u32, e: u32, seeds: &[(u32, u32, f32, f32)]| -> (f32, f32) {
        let clen = e.saturating_sub(s).max(1) as f32;
        let mut sup = 0.0f32;
        let mut pa = 0.0f32;
        for &(ss, se, s_sup, s_pa) in seeds {
            if ss >= e {
                break;
            }
            if se <= s {
                continue;
            }
            let ov = e.min(se).saturating_sub(s.max(ss)) as f32;
            if ov >= 0.30 * clen || ov >= 150.0 {
                sup += s_sup;
                pa += s_pa;
            }
        }
        (sup, pa)
    };

    let mut remaining_unstr: Vec<LongReadChain> = Vec::new();
    for mut u in unstr_se {
        if u.end.saturating_sub(u.start) > MAX_SE_READ_SPAN_BP {
            continue;
        }
        let (p_sup, p_pa) = overlap_seed(u.start, u.end, &plus_seeds);
        let (m_sup, m_pa) = overlap_seed(u.start, u.end, &minus_seeds);
        if (p_pa > 0.0 && p_pa >= 2.0 * m_pa)
            || (p_pa == 0.0 && m_pa == 0.0 && p_sup >= 2.0 && p_sup >= 2.0 * m_sup)
        {
            u.strand = Strand::Plus;
            plus_se.push(u);
        } else if (m_pa > 0.0 && m_pa >= 2.0 * p_pa)
            || (p_pa == 0.0 && m_pa == 0.0 && m_sup >= 2.0 && m_sup >= 2.0 * p_sup)
        {
            u.strand = Strand::Minus;
            minus_se.push(u);
        } else {
            remaining_unstr.push(u);
        }
    }

    // 2. Orient remaining intergenic unstranded SE islands via unambiguous canonical PAS (AATAAA/ATTAAA).
    let mut kept_unstr_loci: Vec<LrLocusGroup> = Vec::new();
    for (ls, le, chs) in partition_chains_by_exon_blocks(remaining_unstr) {
        let tot_sup: f32 = chs.iter().map(|c| c.support).sum();
        if tot_sup < 4.0 || le.saturating_sub(ls) < 200 {
            continue;
        }
        let (p_in_intr, p_host, p_ov_ex, p_ov_sup) = check_se_vs_spliced_loci(ls, le, plus_spliced);
        let (m_in_intr, m_host, m_ov_ex, m_ov_sup) =
            check_se_vs_spliced_loci(ls, le, minus_spliced);

        if let Some(fa) = fasta {
            let est_plus = estimate_2d_chain_endpoints(
                &chs,
                Strand::Plus,
                &[],
                is_noisy_lr,
                tile_group,
                Some(fa),
                chrom_id,
            );
            let est_minus = estimate_2d_chain_endpoints(
                &chs,
                Strand::Minus,
                &[],
                is_noisy_lr,
                tile_group,
                Some(fa),
                chrom_id,
            );
            let pas_p = est_plus.map_or(0.0, |r| {
                FastaPriors::polya_hexamer_logodds(Some(fa), chrom_id, r.end, Strand::Plus)
            });
            let pas_m = est_minus.map_or(0.0, |r| {
                FastaPriors::polya_hexamer_logodds(Some(fa), chrom_id, r.start, Strand::Minus)
            });
            let plus_pas_ok =
                (pas_p >= 1.5 && pas_m <= 0.0) || (tot_sup >= 20.0 && pas_p >= 0.8 && pas_m <= 0.0);
            let minus_pas_ok =
                (pas_m >= 1.5 && pas_p <= 0.0) || (tot_sup >= 20.0 && pas_m >= 0.8 && pas_p <= 0.0);
            if plus_pas_ok {
                let shadowed =
                    (p_in_intr && tot_sup < 0.25 * p_host) || (p_ov_ex && tot_sup < 2.0 * p_ov_sup);
                if !shadowed {
                    for mut c in chs {
                        c.strand = Strand::Plus;
                        plus_se.push(c);
                    }
                    continue;
                }
            } else if minus_pas_ok {
                let shadowed =
                    (m_in_intr && tot_sup < 0.25 * m_host) || (m_ov_ex && tot_sup < 2.0 * m_ov_sup);
                if !shadowed {
                    for mut c in chs {
                        c.strand = Strand::Minus;
                        minus_se.push(c);
                    }
                    continue;
                }
            }
        }

        // Strictly intergenic unstranded fallback (zero spliced overlap on EITHER strand, high support).
        if !p_in_intr
            && !p_ov_ex
            && !m_in_intr
            && !m_ov_ex
            && tot_sup >= if is_noisy_lr { 8.0 } else { 5.0 }
            && le.saturating_sub(ls) >= 300
        {
            if let Some(r) = estimate_2d_chain_endpoints(
                &chs,
                Strand::Unstranded,
                &[],
                is_noisy_lr,
                tile_group,
                fasta,
                chrom_id,
            ) {
                if r.end.saturating_sub(r.start) >= 250 && r.tes_conc >= 0.30 {
                    kept_unstr_loci.push((
                        r.start,
                        r.end,
                        vec![LongReadChain {
                            start: r.start,
                            end: r.end,
                            strand: Strand::Unstranded,
                            introns: SmallVec::new(),
                            support: tot_sup,
                            polya_support: 0.0,
                            five_prime_complete: 1.0,
                            is_internal_priming_suspect: false,
                        }],
                        None,
                    ));
                }
            }
        }
    }

    // 3. Filter and 2D-refine stranded mono-exonic islands on `+` and `-`.
    //    When `-G` SE guides are supplied (`same_se_guides`), preserve genuine Tier-3 SE guides
    //    (even at 1-3 reads or overlapping spliced exons with Tier-3 support) without leaking
    //    non-guide low-support SE fragments.
    let finalize_stranded_se = |chs: Vec<LongReadChain>,
                                strand: Strand,
                                same_spliced: &[SplicedLocusSummary],
                                same_se_guides: &[(u32, u32)]|
     -> Vec<LrLocusGroup> {
        let mut out = Vec::new();
        for (_ls, _le, grp) in partition_chains_by_exon_blocks(chs) {
            let tot_sup: f32 = grp.iter().map(|c| c.support).sum();
            let tot_pa: f32 = grp.iter().map(|c| c.polya_support).sum();
            let hits_se_guide = !same_se_guides.is_empty()
                && grp
                    .iter()
                    .any(|c| chain_overlaps_se_guide(c, same_se_guides));
            if tot_sup < if hits_se_guide { 1.0 } else { 2.0 } {
                continue;
            }
            let Some(ref_ends) = estimate_2d_chain_endpoints(
                &grp,
                strand,
                &[],
                is_noisy_lr,
                tile_group,
                fasta,
                chrom_id,
            ) else {
                continue;
            };
            let (est_s, est_e, tes_conc) = (ref_ends.start, ref_ends.end, ref_ends.tes_conc);
            let est_len = est_e.saturating_sub(est_s);
            if est_len < if hits_se_guide { 100 } else { 200 } {
                continue;
            }
            let est_tes = match strand {
                Strand::Minus => est_s,
                Strand::Plus | Strand::Unstranded => est_e,
            };
            let pas_lo = FastaPriors::polya_hexamer_logodds(fasta, chrom_id, est_tes, strand);
            let has_canon_pas = pas_lo >= 1.5;
            let has_any_pas = pas_lo > 0.0;

            // Evaluate de novo SE filters (100% unchanged when `same_se_guides` is empty).
            let is_atract_no_pas = fasta
                .is_some_and(|fa| has_downstream_genomic_a_tract(fa, chrom_id, est_tes, strand))
                && !has_any_pas;
            let conc_ok = tes_conc >= 0.25 || tot_pa >= 2.0 || (has_canon_pas && tes_conc >= 0.15);
            let (in_intr, host_sup, ov_ex, ov_ex_sup) =
                check_se_vs_spliced_loci(est_s, est_e, same_spliced);
            let intr_ok = !in_intr
                || (tot_sup >= 10.0
                    && (tot_pa >= 2.0 || has_canon_pas)
                    && tes_conc >= 0.40
                    && tot_sup >= 0.25 * host_sup);
            let ov_ex_ok = !ov_ex
                || (tot_sup >= 8.0
                    && tot_sup >= 2.0 * ov_ex_sup
                    && (tot_pa >= 1.0 || has_any_pas || tot_sup >= 15.0));
            let min_sup_ok = if is_noisy_lr {
                tot_sup >= 5.0 || (tot_sup >= 3.0 && (tot_pa >= 2.0 || has_canon_pas))
            } else {
                tot_sup >= 4.0 || (tot_sup >= 3.0 && (tot_pa >= 2.0 || has_canon_pas))
            };
            let passes_denovo_se = tot_sup >= 2.0
                && est_len >= 200
                && !is_atract_no_pas
                && conc_ok
                && intr_ok
                && ov_ex_ok
                && min_sup_ok;

            let passes_tier3_se_guide = if !passes_denovo_se && hits_se_guide {
                let mut ok = false;
                for &(gs, ge) in same_se_guides {
                    let glen = ge.saturating_sub(gs).max(1);
                    let ov = est_e.min(ge).saturating_sub(est_s.max(gs));
                    if ov.saturating_mul(2) >= est_len
                        && (ov.saturating_mul(4) >= glen || ov >= 100)
                    {
                        let cov_frac = (ov as f32) / (glen as f32);
                        let inside_spliced_exon = same_spliced.iter().any(|loc| {
                            loc.start < ge
                                && loc.end > gs
                                && loc.exons.iter().any(|&(es, ee)| {
                                    es <= gs.saturating_add(25) && ge <= ee.saturating_add(25)
                                })
                        });
                        if inside_spliced_exon {
                            if (tot_sup >= 3.0 && cov_frac >= 0.60)
                                || (tot_pa >= 1.0 && cov_frac >= 0.45)
                            {
                                ok = true;
                                break;
                            }
                        } else if tot_sup >= 1.0 && cov_frac >= 0.30 {
                            ok = true;
                            break;
                        }
                    }
                }
                ok
            } else {
                false
            };

            if !passes_denovo_se && !passes_tier3_se_guide {
                continue;
            }

            let raw_se_ev = if hits_se_guide { Some(grp) } else { None };
            out.push((
                est_s,
                est_e,
                vec![LongReadChain {
                    start: est_s,
                    end: est_e,
                    strand,
                    introns: SmallVec::new(),
                    support: tot_sup,
                    polya_support: tot_pa,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                }],
                raw_se_ev,
            ));
        }
        out
    };

    let plus_se_loci = finalize_stranded_se(plus_se, Strand::Plus, plus_spliced, plus_se_guides);
    let minus_se_loci =
        finalize_stranded_se(minus_se, Strand::Minus, minus_spliced, minus_se_guides);
    (plus_se_loci, minus_se_loci, kept_unstr_loci)
}

/// Builds standalone `SpliceGraph`s directly from long-read chains in a `TileGroup`
/// (pure `--long` or `--long + --nascent` mode without short-read `--rna` inputs),
/// optionally guided by `-G/--guide` reference transcripts (`guides`).
///
/// Pipeline:
/// 1. Filter `guides` to this `TileGroup` and strand-partition chains (`+`, `-`, intergenic `.`),
///    inferring strand for unstranded spliced chains via guide introns then FASTA canonical
///    dinucleotides, flipping reverse-complement `CT-AC` antisense-contaminated chains back to
///    their true canonical strand, and orienting unstranded SE chains via unique SE guides.
/// 2. Run `O(J log J)` pre-graph guide-aware splice-junction snapping, consensus clustering, and
///    `1.5%` local flanking depth non-canonical guarding BEFORE locus partitioning so chimeric /
///    artifact webs never merge neighboring genes into mega-loci.
/// 3. Partition spliced chains into loci by exon-block connected components (`O(B log B)` DSU),
///    refine each intron chain's 5' TSS & 3' TES with 2D truncation-aware mode estimation, and
///    inject ONLY long-read-supported expressed guides with jitter-resistant TSS/TES ends.
/// 4. Separately orient, filter, and 2D-refine confident mono-exonic (SE) loci while rejecting
///    intronic pre-mRNA/degradation debris and preserving expressed Tier-3 SE guides.
pub fn build_long_read_splice_graphs(
    tile_group: &TileGroup,
    guides: &[GuideTranscript],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) -> Vec<SpliceGraph> {
    if tile_group.long_read_samples.is_empty() {
        return Vec::new();
    }

    let (is_noisy_lr, _) = cohort_lr_noise_profile(calib);
    let (has_noncanon_noise, has_antisense_contam) = cohort_lr_noncanon_profile(calib);
    let chrom_id = tile_group.chrom_id;
    let has_nascent_locus = !tile_group.nascent_samples.is_empty() && !calib.nascent.is_empty();

    // Determine TileGroup coordinate span across valid long-read chains for fast guide filtering.
    let mut tg_min = u32::MAX;
    let mut tg_max = 0u32;
    for lr in &tile_group.long_read_samples {
        for c in &lr.chains {
            if c.start < c.end && c.support > 0.0 && c.support.is_finite() {
                tg_min = tg_min.min(c.start);
                tg_max = tg_max.max(c.end);
            }
        }
    }
    if tg_min >= tg_max {
        return Vec::new();
    }

    // Filter valid TileGroup-local guides (±2000 bp) and build strand-indexed guide introns & SE spans.
    let win_lo = tg_min.saturating_sub(2000);
    let win_hi = tg_max.saturating_add(2000);
    let mut plus_guides: Vec<&GuideTranscript> = Vec::new();
    let mut minus_guides: Vec<&GuideTranscript> = Vec::new();
    for g in guides {
        if g.chrom_id != chrom_id || g.start >= g.end || g.end <= win_lo || g.start >= win_hi {
            continue;
        }
        if g.exons.is_empty()
            || !g.exons.iter().all(|&(es, ee)| es < ee)
            || !g.exons.windows(2).all(|w| w[0].1 < w[1].0)
        {
            continue;
        }
        match g.strand {
            Strand::Plus => plus_guides.push(g),
            Strand::Minus => minus_guides.push(g),
            Strand::Unstranded => {}
        }
    }

    type CoordPairList = Vec<(u32, u32)>;
    let build_guide_indices = |gs: &[&GuideTranscript]| -> (CoordPairList, CoordPairList) {
        let mut juncs: Vec<(u32, u32)> = Vec::new();
        let mut ses: Vec<(u32, u32)> = Vec::new();
        for g in gs {
            if g.introns.is_empty() && g.exons.len() == 1 {
                ses.push((g.start, g.end));
            } else {
                for &(d, a) in &g.introns {
                    if d < a {
                        juncs.push((d, a));
                    }
                }
            }
        }
        juncs.sort_unstable();
        juncs.dedup();
        ses.sort_unstable();
        ses.dedup();
        (juncs, ses)
    };
    let (plus_guide_juncs, plus_se_guides) = build_guide_indices(&plus_guides);
    let (minus_guide_juncs, minus_se_guides) = build_guide_indices(&minus_guides);

    let mut plus_spliced: Vec<LongReadChain> = Vec::new();
    let mut minus_spliced: Vec<LongReadChain> = Vec::new();
    let mut unstr_spliced: Vec<LongReadChain> = Vec::new();
    let mut plus_se: Vec<LongReadChain> = Vec::new();
    let mut minus_se: Vec<LongReadChain> = Vec::new();
    let mut unstr_se: Vec<LongReadChain> = Vec::new();

    for lr in &tile_group.long_read_samples {
        for c in &lr.chains {
            if c.start >= c.end || c.support <= 0.0 || !c.support.is_finite() {
                continue;
            }
            let mut copy = c.clone();
            if copy.introns.is_empty() {
                if copy.strand == Strand::Unstranded
                    && (!plus_se_guides.is_empty() || !minus_se_guides.is_empty())
                {
                    let hits_plus = chain_overlaps_se_guide(&copy, &plus_se_guides);
                    let hits_minus = chain_overlaps_se_guide(&copy, &minus_se_guides);
                    if hits_plus && !hits_minus {
                        copy.strand = Strand::Plus;
                    } else if hits_minus && !hits_plus {
                        copy.strand = Strand::Minus;
                    }
                }
                match copy.strand {
                    Strand::Plus => plus_se.push(copy),
                    Strand::Minus => minus_se.push(copy),
                    Strand::Unstranded => unstr_se.push(copy),
                }
            } else {
                if copy.strand == Strand::Unstranded {
                    // Priority 1: guide intron hits within ±ONT_SPLICE_SNAP_TOL_BP.
                    let plus_hits = if plus_guide_juncs.is_empty() {
                        0usize
                    } else {
                        copy.introns
                            .iter()
                            .filter(|&&(d, a)| {
                                find_nearest_guide_intron(
                                    d,
                                    a,
                                    &plus_guide_juncs,
                                    ONT_SPLICE_SNAP_TOL_BP,
                                )
                                .is_some()
                            })
                            .count()
                    };
                    let minus_hits = if minus_guide_juncs.is_empty() {
                        0usize
                    } else {
                        copy.introns
                            .iter()
                            .filter(|&&(d, a)| {
                                find_nearest_guide_intron(
                                    d,
                                    a,
                                    &minus_guide_juncs,
                                    ONT_SPLICE_SNAP_TOL_BP,
                                )
                                .is_some()
                            })
                            .count()
                    };
                    if plus_hits > minus_hits && plus_hits > 0 {
                        copy.strand = Strand::Plus;
                    } else if minus_hits > plus_hits && minus_hits > 0 {
                        copy.strand = Strand::Minus;
                    } else {
                        copy.strand = infer_unstranded_chain_strand(&copy, fasta, chrom_id);
                    }
                } else {
                    reorient_antisense_long_read_chain(
                        &mut copy,
                        has_antisense_contam,
                        fasta,
                        chrom_id,
                    );
                }
                match copy.strand {
                    Strand::Plus => plus_spliced.push(copy),
                    Strand::Minus => minus_spliced.push(copy),
                    Strand::Unstranded => unstr_spliced.push(copy),
                }
            }
        }
    }

    let process_spliced_strand = |chains: Vec<LongReadChain>,
                                  strand: Strand,
                                  guide_juncs: &[(u32, u32)],
                                  se_guides: &[(u32, u32)]|
     -> Vec<(u32, u32, Vec<LongReadChain>)> {
        if chains.is_empty() {
            return Vec::new();
        }
        if !is_noisy_lr {
            // Clean PacBio HiFi / Sequel Iso-Seq: preserve 100% of canonical & guide junction
            // sensitivity while applying Confluence's 1.5% local flanking depth non-canonical guard
            // when `-f` is supplied, and separating loci via exon-block connected components.
            let snapped =
                snap_and_collapse_chains(chains, &[], false, guide_juncs, fasta, chrom_id);
            let guarded = if fasta.is_some() {
                filter_pure_long_read_chains_pre_graph(
                    snapped,
                    strand,
                    false,
                    false,
                    guide_juncs,
                    se_guides,
                    fasta,
                    chrom_id,
                    false,
                )
            } else {
                snapped
            };
            return partition_chains_by_exon_blocks(guarded);
        }
        let clustered = consensus_cluster_and_collapse_chains(
            chains,
            strand,
            true,
            has_noncanon_noise,
            guide_juncs,
            fasta,
            chrom_id,
        );
        let filtered = filter_pure_long_read_chains_pre_graph(
            clustered,
            strand,
            true,
            has_noncanon_noise,
            guide_juncs,
            se_guides,
            fasta,
            chrom_id,
            false,
        );
        partition_chains_by_exon_blocks(filtered)
    };

    let plus_spliced_loci = process_spliced_strand(
        plus_spliced,
        Strand::Plus,
        &plus_guide_juncs,
        &plus_se_guides,
    );
    let minus_spliced_loci = process_spliced_strand(
        minus_spliced,
        Strand::Minus,
        &minus_guide_juncs,
        &minus_se_guides,
    );
    let unstr_spliced_loci = process_spliced_strand(unstr_spliced, Strand::Unstranded, &[], &[]);

    let plus_spl_summary = summarize_spliced_loci(&plus_spliced_loci);
    let minus_spl_summary = summarize_spliced_loci(&minus_spliced_loci);

    let (plus_se_loci, minus_se_loci, unstr_se_loci) = build_pure_lr_single_exon_loci(
        plus_se,
        minus_se,
        unstr_se,
        &plus_spl_summary,
        &minus_spl_summary,
        &plus_se_guides,
        &minus_se_guides,
        is_noisy_lr,
        tile_group,
        fasta,
        chrom_id,
    );

    let mut plus_loci: Vec<LrLocusGroup> = plus_spliced_loci
        .into_iter()
        .map(|(s, e, c)| (s, e, c, None))
        .collect();
    plus_loci.extend(plus_se_loci);
    let mut minus_loci: Vec<LrLocusGroup> = minus_spliced_loci
        .into_iter()
        .map(|(s, e, c)| (s, e, c, None))
        .collect();
    minus_loci.extend(minus_se_loci);
    let mut unstr_loci: Vec<LrLocusGroup> = unstr_spliced_loci
        .into_iter()
        .map(|(s, e, c)| (s, e, c, None))
        .collect();
    unstr_loci.extend(unstr_se_loci);

    let empty_guides: Vec<&GuideTranscript> = Vec::new();
    let empty_pairs: &[(u32, u32)] = &[];
    let mut graphs = Vec::with_capacity(plus_loci.len() + minus_loci.len() + unstr_loci.len());
    for (strand, loci, strand_guides, strand_guide_juncs, strand_se_guides) in [
        (
            Strand::Plus,
            plus_loci,
            plus_guides.as_slice(),
            plus_guide_juncs.as_slice(),
            plus_se_guides.as_slice(),
        ),
        (
            Strand::Minus,
            minus_loci,
            minus_guides.as_slice(),
            minus_guide_juncs.as_slice(),
            minus_se_guides.as_slice(),
        ),
        (
            Strand::Unstranded,
            unstr_loci,
            empty_guides.as_slice(),
            empty_pairs,
            empty_pairs,
        ),
    ] {
        for (_ls, _le, raw_locus_chains, raw_se_evidence) in loci {
            let mut locus_chains = finalize_pure_lr_locus_chains(
                raw_locus_chains,
                strand,
                is_noisy_lr,
                has_noncanon_noise,
                strand_guide_juncs,
                strand_se_guides,
                fasta,
                chrom_id,
            );
            if locus_chains.is_empty() {
                continue;
            }
            // Refine each distinct intron chain's 5' TSS and 3' TES with 2D truncation-aware
            // estimation before graph construction (single-exon loci are already 2D-refined).
            // When `-G` guides overlap this locus, retain un-collapsed chain evidence so guide
            // admission sees all empirical UTR clusters, 5'-truncation spread, and distal 3' reads.
            let mut peak_end_supps_opt: Option<Vec<(f32, f32)>> = None;
            let mut pre_refine_chains_opt: Option<Vec<LongReadChain>> = raw_se_evidence;
            if locus_chains.iter().any(|c| !c.introns.is_empty()) {
                if !strand_guides.is_empty() {
                    let raw_min = locus_chains.iter().map(|c| c.start).min().unwrap_or(0);
                    let raw_max = locus_chains.iter().map(|c| c.end).max().unwrap_or(0);
                    if strand_guides
                        .iter()
                        .any(|g| g.start < raw_max && g.end > raw_min)
                    {
                        pre_refine_chains_opt = Some(locus_chains.clone());
                    }
                }
                let (refined, peaks) = refine_pure_lr_locus_chain_endpoints(
                    locus_chains,
                    strand,
                    is_noisy_lr,
                    tile_group,
                    fasta,
                    chrom_id,
                );
                locus_chains = refined;
                if locus_chains.is_empty() {
                    continue;
                }
                peak_end_supps_opt = Some(peaks);
            }
            let ls = locus_chains.iter().map(|c| c.start).min().unwrap_or(0);
            let le = locus_chains.iter().map(|c| c.end).max().unwrap_or(0);
            if ls >= le {
                continue;
            }
            let locus_guides: Vec<&GuideTranscript> = if strand_guides.is_empty() {
                Vec::new()
            } else {
                strand_guides
                    .iter()
                    .copied()
                    .filter(|g| g.start < le && g.end > ls)
                    .collect()
            };
            let mut g = SpliceGraph {
                chrom_id,
                start: ls,
                end: le,
                strand,
                has_nascent_locus,
                is_pure_long_read: true,
                has_guide_locus_overlap: !locus_guides.is_empty(),
                ..Default::default()
            };
            finalize_fused_graph(
                &mut g,
                locus_chains,
                peak_end_supps_opt.as_deref(),
                true,
                is_noisy_lr,
                &locus_guides,
                pre_refine_chains_opt.as_deref(),
                (0, u32::MAX),
                tile_group,
                calib,
                fasta,
                chrom_id,
            );
            if !g.exons.is_empty() {
                graphs.push(g);
            }
        }
    }

    graphs.sort_unstable_by_key(|g| (g.start, g.end, g.strand));
    graphs
}

// ---------------------------------------------------------------------------
// Stage 1: Short-Read & Motif-Guided ONT Splice Snapping
// ---------------------------------------------------------------------------

#[inline]
fn strands_compatible(a: Strand, b: Strand) -> bool {
    a == b || a == Strand::Unstranded || b == Strand::Unstranded
}

#[inline]
fn complement_base(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        _ => b'N',
    }
}

#[inline]
fn revcomp_dinuc(d: [u8; 2]) -> [u8; 2] {
    [complement_base(d[1]), complement_base(d[0])]
}

#[inline]
fn canonical_snap_score(donor_di: [u8; 2], acc_di: [u8; 2]) -> f32 {
    match (&donor_di, &acc_di) {
        (b"GT", b"AG") => 2.5,
        (b"GC", b"AG") => 1.0,
        (b"AT", b"AC") => 0.5,
        _ => -3.5,
    }
}

fn collect_graph_splice_junctions(graph: &SpliceGraph) -> Vec<(u32, u32, f32)> {
    let mut out = Vec::new();
    for e in &graph.edges {
        if e.kind == EdgeKind::Splice && e.from < graph.exons.len() && e.to < graph.exons.len() {
            let d = graph.exons[e.from].end;
            let a = graph.exons[e.to].start;
            if d < a {
                let supp = if e.junc_support > 0.0 {
                    e.junc_support
                } else {
                    e.cov_per_sample.iter().copied().sum::<f32>()
                };
                out.push((d, a, supp));
            }
        }
    }
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

/// Snaps a single raw long-read intron `(donor, acceptor)` within `±12 bp`:
///
/// 1) Priority 1: nearest existing short-read `Splice` junction in `sr_junctions`.
/// 2) Priority 2: canonical `GT-AG` / `GC-AG` dinucleotide pair in `fasta` when provided.
///
/// Returns the snapped `(donor, acceptor)` coordinates.
pub fn snap_intron_coords(
    donor: u32,
    acceptor: u32,
    strand: Strand,
    sr_junctions: &[(u32, u32, f32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> (u32, u32) {
    if donor >= acceptor {
        return (donor, acceptor);
    }

    // Priority 1: Snap to existing short-read Splice edge within ±ONT_SPLICE_SNAP_TOL_BP.
    let mut best_sr: Option<(u32, u32, u32, u32, f32)> = None; // (l1, linf, d, a, supp)
    for &(sd, sa, supp) in sr_junctions {
        let dd = donor.abs_diff(sd);
        if dd > ONT_SPLICE_SNAP_TOL_BP {
            continue;
        }
        let da = acceptor.abs_diff(sa);
        if da > ONT_SPLICE_SNAP_TOL_BP {
            continue;
        }
        let l1 = dd + da;
        let linf = dd.max(da);
        let better = match best_sr {
            None => true,
            Some((bl1, blinf, bd, ba, bsupp)) => {
                (l1, linf) < (bl1, blinf)
                    || ((l1, linf) == (bl1, blinf)
                        && (supp > bsupp + 1e-6
                            || ((supp - bsupp).abs() <= 1e-6 && (sd, sa) < (bd, ba))))
            }
        };
        if better {
            best_sr = Some((l1, linf, sd, sa, supp));
        }
    }
    if let Some((_, _, sd, sa, _)) = best_sr {
        return (sd, sa);
    }

    // Priority 2: FASTA canonical GT-AG / GC-AG motif-guided snapping within ±ONT_SPLICE_SNAP_TOL_BP.
    let Some(fa) = fasta else {
        return (donor, acceptor);
    };

    let raw_score = splice_dinucleotide_logodds(Some(fa), chrom_id, donor, acceptor, strand);
    if raw_score >= 0.5 {
        // Already exact canonical splice site (GT-AG +2.5, GC-AG +1.0, or AT-AC +0.5).
        return (donor, acceptor);
    }

    let tol = ONT_SPLICE_SNAP_TOL_BP;
    let d_win_start = donor.saturating_sub(tol);
    let d_win_end = donor.saturating_add(tol).saturating_add(2);
    let a_win_start = acceptor.saturating_sub(tol.saturating_add(2));
    let a_win_end = acceptor.saturating_add(tol);

    let Some(d_seq) = fa.get_seq(chrom_id, d_win_start, d_win_end) else {
        return (donor, acceptor);
    };
    let Some(a_seq) = fa.get_seq(chrom_id, a_win_start, a_win_end) else {
        return (donor, acceptor);
    };

    // Collect candidate shifted donor/acceptor positions and pick the highest-scoring canonical
    // pair (GT-AG > GC-AG), minimizing L1 shift and microhomology length drift |dd - da|.
    let mut best_motif: Option<(f32, u32, u32, u32, u32)> = None; // (score, l1, len_drift, d, a)
    let tol_i = tol as i64;
    for dd in -tol_i..=tol_i {
        let cand_d_i = (donor as i64) + dd;
        if cand_d_i < (d_win_start as i64) {
            continue;
        }
        let cand_d = cand_d_i as u32;
        let d_off = (cand_d - d_win_start) as usize;
        if d_off + 2 > d_seq.len() {
            continue;
        }
        let l_di = [
            d_seq[d_off].to_ascii_uppercase(),
            d_seq[d_off + 1].to_ascii_uppercase(),
        ];

        // Quick prefilter: donor side must be a canonical half-motif on the target strand(s).
        let d_possible = match strand {
            Strand::Plus => matches!(&l_di, b"GT" | b"GC"),
            Strand::Minus => &l_di == b"CT", // revcomp(CT) == AG
            Strand::Unstranded => matches!(&l_di, b"GT" | b"GC" | b"CT"),
        };
        if !d_possible {
            continue;
        }

        for da in -tol_i..=tol_i {
            let cand_a_i = (acceptor as i64) + da;
            if cand_a_i < (a_win_start as i64) + 2
                || cand_a_i < cand_d_i + MIN_SNAP_INTRON_LEN as i64
            {
                continue;
            }
            let cand_a = cand_a_i as u32;
            let a_off = (cand_a - 2 - a_win_start) as usize;
            if a_off + 2 > a_seq.len() {
                continue;
            }
            let r_di = [
                a_seq[a_off].to_ascii_uppercase(),
                a_seq[a_off + 1].to_ascii_uppercase(),
            ];

            let score = match strand {
                Strand::Plus => canonical_snap_score(l_di, r_di),
                Strand::Minus => canonical_snap_score(revcomp_dinuc(r_di), revcomp_dinuc(l_di)),
                Strand::Unstranded => canonical_snap_score(l_di, r_di).max(canonical_snap_score(
                    revcomp_dinuc(r_di),
                    revcomp_dinuc(l_di),
                )),
            };

            if score < 1.0 || score <= raw_score {
                continue;
            }

            let l1 = (dd.unsigned_abs() + da.unsigned_abs()) as u32;
            let len_drift = (dd - da).unsigned_abs() as u32;
            let better = match best_motif {
                None => true,
                Some((bs, bl1, bdrift, bd, ba)) => {
                    score > bs + 1e-6
                        || ((score - bs).abs() <= 1e-6
                            && (l1, len_drift, cand_d, cand_a) < (bl1, bdrift, bd, ba))
                }
            };
            if better {
                best_motif = Some((score, l1, len_drift, cand_d, cand_a));
            }
        }
    }

    if let Some((_, _, _, sd, sa)) = best_motif {
        (sd, sa)
    } else {
        (donor, acceptor)
    }
}

/// Finds the nearest sorted guide intron `(gd, ga)` within `±tol_bp` on both donor and acceptor.
fn find_nearest_guide_intron(
    donor: u32,
    acceptor: u32,
    guide_juncs: &[(u32, u32)],
    tol_bp: u32,
) -> Option<(u32, u32)> {
    if guide_juncs.is_empty() || donor >= acceptor {
        return None;
    }
    if guide_juncs.binary_search(&(donor, acceptor)).is_ok() {
        return Some((donor, acceptor));
    }
    let d_lo = donor.saturating_sub(tol_bp);
    let d_hi = donor.saturating_add(tol_bp);
    let start_idx = guide_juncs.partition_point(|&(gd, _)| gd < d_lo);
    let mut best: Option<(u32, u32, u32, u32)> = None; // (l1, linf, gd, ga)
    for &(gd, ga) in &guide_juncs[start_idx..] {
        if gd > d_hi {
            break;
        }
        let da = acceptor.abs_diff(ga);
        if da > tol_bp {
            continue;
        }
        let dd = donor.abs_diff(gd);
        let l1 = dd + da;
        let linf = dd.max(da);
        let better = match best {
            None => true,
            Some((bl1, blinf, bd, ba)) => (l1, linf, gd, ga) < (bl1, blinf, bd, ba),
        };
        if better {
            best = Some((l1, linf, gd, ga));
        }
    }
    best.map(|(_, _, gd, ga)| (gd, ga))
}

/// NAGNAG-safe Priority-1 guide-intron snapping within `±ONT_SPLICE_SNAP_TOL_BP`:
/// - Exact guide matches always return immediately.
/// - Non-canonical raw introns (`raw_canon < 0.5`) snap to nearest guide intron before FASTA.
/// - When the nearest guide intron is non-`GT-AG` (`guide_canon < 2.0`, e.g. `GC-AG`/`AT-AC`/
///   non-canonical) AND has virtually zero exact reads (`guide_raw_sup < 0.05 * raw_sup`), snap
///   minimap2-shifted reads onto the true annotated guide intron.
/// - On noisy ONT (`is_noisy_lr`), snap `±1..2 bp` frameshifting tandem-dinucleotide shifts
///   (`dd + da <= 2`, NEVER touching biological 3-bp NAGNAG) when `guide_raw_sup < 0.05 * raw_sup`,
///   as well as low-support jitter (`raw_sup <= 2.0`).
#[allow(clippy::too_many_arguments)]
fn snap_intron_to_guide_if_eligible(
    donor: u32,
    acceptor: u32,
    strand: Strand,
    raw_sup: f32,
    guide_raw_sup_lookup: impl Fn(u32, u32) -> f32,
    is_noisy_lr: bool,
    guide_juncs: &[(u32, u32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Option<(u32, u32)> {
    if guide_juncs.is_empty() || donor >= acceptor {
        return None;
    }
    if guide_juncs.binary_search(&(donor, acceptor)).is_ok() {
        return Some((donor, acceptor));
    }
    let (gd, ga) = find_nearest_guide_intron(donor, acceptor, guide_juncs, ONT_SPLICE_SNAP_TOL_BP)?;
    let l1 = donor.abs_diff(gd).saturating_add(acceptor.abs_diff(ga));
    let guide_raw_sup = guide_raw_sup_lookup(gd, ga);
    let guide_unobserved = guide_raw_sup < 0.05 * raw_sup;
    let guide_strictly_unobserved = guide_raw_sup < 0.02 * raw_sup;
    let eligible = if fasta.is_some() {
        let raw_canon = splice_dinucleotide_logodds(fasta, chrom_id, donor, acceptor, strand);
        let guide_canon = splice_dinucleotide_logodds(fasta, chrom_id, gd, ga, strand);
        if raw_canon < 0.5 || (guide_unobserved && guide_canon < 2.0) {
            true
        } else if is_noisy_lr {
            raw_sup <= 2.0
                || (guide_unobserved && l1 <= 2)
                || (guide_strictly_unobserved && l1 <= 6)
        } else {
            false
        }
    } else if is_noisy_lr {
        raw_sup <= 2.0 || (guide_unobserved && l1 <= 2) || (guide_strictly_unobserved && l1 <= 6)
    } else {
        raw_sup <= 1.0
    };
    if eligible {
        Some((gd, ga))
    } else {
        None
    }
}

fn snap_and_collapse_chains(
    raw_chains: Vec<LongReadChain>,
    sr_junctions: &[(u32, u32, f32)],
    is_noisy_lr: bool,
    guide_juncs: &[(u32, u32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Vec<LongReadChain> {
    struct RawObs {
        start: u32,
        end: u32,
        support: f32,
        polya_support: f32,
    }

    // On clean PacBio HiFi/Sequel (`!is_noisy_lr`) without short-read junctions, NEVER warp
    // well-supported (`support >= 2.0`) isolated introns via ±12 bp FASTA dinucleotide snapping,
    // and only absorb low-support (<10 reads, <10% share) non-canonical jitter onto an already-
    // observed canonical long-read intron (`Priority 1b`). Exact GT-AG/GC-AG/AT-AC introns are
    // always preserved at any support via `raw_score >= 0.5` in `snap_intron_coords`.
    let gate_clean_hifi = !is_noisy_lr && sr_junctions.is_empty();
    let need_raw_sup = (gate_clean_hifi && fasta.is_some()) || !guide_juncs.is_empty();
    let raw_junc_sup: HashMap<(Strand, u32, u32), f32> = if need_raw_sup {
        let mut m = HashMap::new();
        for c in &raw_chains {
            for &(d, a) in &c.introns {
                if d < a {
                    *m.entry((c.strand, d, a)).or_insert(0.0) += c.support;
                }
            }
        }
        m
    } else {
        HashMap::new()
    };

    // Priority-1b index: observed canonical (GT-AG / GC-AG / AT-AC) long-read introns sorted by
    // (donor, acceptor) per strand so low-fraction non-canonical jitter snaps onto the true
    // observed splice site instead of a random competing ±12 bp FASTA dinucleotide.
    let obs_canon_by_strand: HashMap<Strand, Vec<(u32, u32, f32)>> =
        if gate_clean_hifi && fasta.is_some() {
            let mut by_st: HashMap<Strand, Vec<(u32, u32, f32)>> = HashMap::new();
            for (&(st, d, a), &sup) in &raw_junc_sup {
                if sup >= 2.0 && splice_dinucleotide_logodds(fasta, chrom_id, d, a, st) >= 0.5 {
                    by_st.entry(st).or_default().push((d, a, sup));
                }
            }
            for list in by_st.values_mut() {
                list.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
            }
            by_st
        } else {
            HashMap::new()
        };

    let find_obs_canon_lr = |st: Strand, d: u32, a: u32, raw_sup: f32| -> Option<(u32, u32)> {
        let list = obs_canon_by_strand.get(&st)?;
        let d_lo = d.saturating_sub(ONT_SPLICE_SNAP_TOL_BP);
        let d_hi = d.saturating_add(ONT_SPLICE_SNAP_TOL_BP);
        let start_idx = list.partition_point(|&(cd, _, _)| cd < d_lo);
        let mut best: Option<(u32, u32, f32, u32, u32)> = None; // (l1, linf, sup, cd, ca)
        for &(cd, ca, csup) in &list[start_idx..] {
            if cd > d_hi {
                break;
            }
            let is_low_frac_jitter =
                (raw_sup < 2.0 && csup > raw_sup) || (raw_sup < 10.0 && csup >= 10.0 * raw_sup);
            if !is_low_frac_jitter {
                continue;
            }
            let da = a.abs_diff(ca);
            if da > ONT_SPLICE_SNAP_TOL_BP {
                continue;
            }
            let dd = d.abs_diff(cd);
            let l1 = dd + da;
            let linf = dd.max(da);
            let better = match best {
                None => true,
                Some((bl1, blinf, bsup, bd, ba)) => {
                    (l1, linf) < (bl1, blinf)
                        || ((l1, linf) == (bl1, blinf)
                            && (csup > bsup + 1e-6
                                || ((csup - bsup).abs() <= 1e-6 && (cd, ca) < (bd, ba))))
                }
            };
            if better {
                best = Some((l1, linf, csup, cd, ca));
            }
        }
        best.map(|(_, _, _, cd, ca)| (cd, ca))
    };

    type IntronKey = (Strand, SmallVec<[(u32, u32); 6]>);
    let mut grouped: BTreeMap<IntronKey, Vec<RawObs>> = BTreeMap::new();

    for c in raw_chains {
        let mut snapped_introns: SmallVec<[(u32, u32); 6]> =
            SmallVec::with_capacity(c.introns.len());
        for &(d, a) in &c.introns {
            let raw_sup = raw_junc_sup.get(&(c.strand, d, a)).copied().unwrap_or(0.0);
            let mut resolved: Option<(u32, u32)> = None;
            // Priority 1a: NAGNAG-safe -G guide intron snapping.
            if sr_junctions.is_empty() && !guide_juncs.is_empty() {
                resolved = snap_intron_to_guide_if_eligible(
                    d,
                    a,
                    c.strand,
                    raw_sup,
                    |gd, ga| {
                        raw_junc_sup
                            .get(&(c.strand, gd, ga))
                            .copied()
                            .unwrap_or(0.0)
                    },
                    is_noisy_lr,
                    guide_juncs,
                    fasta,
                    chrom_id,
                );
            }
            // Priority 1b: low-fraction non-canonical jitter snaps to an already-observed dominant
            // canonical long-read intron within ±12 bp before random FASTA motif search.
            if resolved.is_none()
                && gate_clean_hifi
                && fasta.is_some()
                && splice_dinucleotide_logodds(fasta, chrom_id, d, a, c.strand) < 0.5
            {
                resolved = find_obs_canon_lr(c.strand, d, a, raw_sup);
            }
            let (sd, sa) = if let Some(pair) = resolved {
                pair
            } else if gate_clean_hifi && fasta.is_some() && raw_sup >= 2.0 {
                (d, a)
            } else {
                snap_intron_coords(d, a, c.strand, sr_junctions, fasta, chrom_id)
            };
            snapped_introns.push((sd, sa));
        }

        // Guard against snapping ever inverting or collapsing an adjacent micro-exon.
        let valid_monotonic = snapped_introns.iter().all(|&(d, a)| d < a)
            && snapped_introns.windows(2).all(|w| w[0].1 < w[1].0);
        let final_introns = if valid_monotonic {
            snapped_introns
        } else {
            c.introns
        };

        let mut s = c.start;
        let mut e = c.end;
        if let Some(&(fd, _)) = final_introns.first() {
            if s >= fd {
                s = fd.saturating_sub(1);
            }
        }
        if let Some(&(_, la)) = final_introns.last() {
            if e <= la {
                e = la.saturating_add(1);
            }
        }
        if s >= e {
            continue;
        }

        grouped
            .entry((c.strand, final_introns))
            .or_default()
            .push(RawObs {
                start: s,
                end: e,
                support: c.support,
                polya_support: c.polya_support,
            });
    }

    struct Cluster {
        anchor_start: u32,
        anchor_end: u32,
        start_wsum: f64,
        end_wsum: f64,
        support: f64,
        polya_support: f64,
    }

    let mut out: Vec<LongReadChain> = Vec::new();
    for ((strand, introns), mut list) in grouped {
        list.sort_unstable_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then_with(|| a.end.cmp(&b.end))
                .then_with(|| a.support.total_cmp(&b.support))
        });

        let mut clusters: Vec<Cluster> = Vec::new();
        for obs in list {
            let mut best_idx = None;
            let mut best_dist = u32::MAX;
            for (idx, cl) in clusters.iter().enumerate() {
                let ds = obs.start.abs_diff(cl.anchor_start);
                let de = obs.end.abs_diff(cl.anchor_end);
                if ds <= LONG_READ_END_CLUSTER_TOL_BP && de <= LONG_READ_END_CLUSTER_TOL_BP {
                    let d = ds.saturating_add(de);
                    if d < best_dist {
                        best_dist = d;
                        best_idx = Some(idx);
                    }
                }
            }
            let w = obs.support as f64;
            let pw = obs.polya_support as f64;
            if let Some(idx) = best_idx {
                let cl = &mut clusters[idx];
                cl.start_wsum += (obs.start as f64) * w;
                cl.end_wsum += (obs.end as f64) * w;
                cl.support += w;
                cl.polya_support += pw;
                cl.anchor_start = (cl.start_wsum / cl.support).round() as u32;
                cl.anchor_end = (cl.end_wsum / cl.support).round() as u32;
            } else {
                clusters.push(Cluster {
                    anchor_start: obs.start,
                    anchor_end: obs.end,
                    start_wsum: (obs.start as f64) * w,
                    end_wsum: (obs.end as f64) * w,
                    support: w,
                    polya_support: pw,
                });
            }
        }

        for cl in clusters {
            let mut s = (cl.start_wsum / cl.support).round() as u32;
            let mut e = (cl.end_wsum / cl.support).round() as u32;
            if let Some(&(fd, _)) = introns.first() {
                if s >= fd {
                    s = fd.saturating_sub(1);
                }
            }
            if let Some(&(_, la)) = introns.last() {
                if e <= la {
                    e = la.saturating_add(1);
                }
            }
            if s < e {
                out.push(LongReadChain {
                    start: s,
                    end: e,
                    strand,
                    introns: introns.clone(),
                    support: cl.support as f32,
                    polya_support: cl.polya_support as f32,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                });
            }
        }
    }

    sort_chains_det(&mut out);
    out
}

/// Repairs tiny `< 20 bp` alignment-deletion skips and spurious low-support indel-created
/// micro-exons (`<= 14 bp` internal exons flanked by low-support introns where merging yields a
/// canonical or higher-support observed intron).
fn clean_chain_introns(
    introns: &[(u32, u32)],
    strand: Strand,
    raw_junc_counts: &BTreeMap<(u32, u32), f32>,
    is_noisy_lr: bool,
    guide_juncs: &[(u32, u32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> SmallVec<[(u32, u32); 6]> {
    let mut cleaned: SmallVec<[(u32, u32); 6]> = SmallVec::with_capacity(introns.len());
    for &(d, a) in introns {
        if a >= d.saturating_add(MIN_SNAP_INTRON_LEN) {
            cleaned.push((d, a));
        }
    }
    if !is_noisy_lr || cleaned.len() < 2 {
        return cleaned;
    }

    let mut repaired: SmallVec<[(u32, u32); 6]> = SmallVec::with_capacity(cleaned.len());
    let mut i = 0usize;
    while i < cleaned.len() {
        if i + 1 < cleaned.len() {
            let (d1, a1) = cleaned[i];
            let (d2, a2) = cleaned[i + 1];
            let is_guide_micro = guide_juncs.binary_search(&(d1, a1)).is_ok()
                || guide_juncs.binary_search(&(d2, a2)).is_ok();
            if !is_guide_micro && a1 < d2 && d2.saturating_sub(a1) <= MAX_SPURIOUS_MICRO_EXON_BP {
                let s1 = raw_junc_counts.get(&(d1, a1)).copied().unwrap_or(0.0);
                let s2 = raw_junc_counts.get(&(d2, a2)).copied().unwrap_or(0.0);
                if s1 < 3.0 && s2 < 3.0 {
                    let merged_obs = raw_junc_counts.get(&(d1, a2)).copied().unwrap_or(0.0);
                    let merged_canon = splice_dinucleotide_logodds(fasta, chrom_id, d1, a2, strand);
                    let c1 = splice_dinucleotide_logodds(fasta, chrom_id, d1, a1, strand);
                    let c2 = splice_dinucleotide_logodds(fasta, chrom_id, d2, a2, strand);
                    if merged_obs >= 2.0
                        || (merged_canon >= 1.0
                            && (c1 < 0.5 || c2 < 0.5 || (s1 <= 1.0 && s2 <= 1.0)))
                    {
                        repaired.push((d1, a2));
                        i += 2;
                        continue;
                    }
                }
            }
        }
        repaired.push(cleaned[i]);
        i += 1;
    }
    repaired
}

/// Builds a deterministic pre-graph consensus splice-junction map `(raw_d, raw_a) -> (cd, ca)`
/// using guide-intron priority, read-count mode, + canonical FASTA `GT-AG`/`GC-AG`/`AT-AC`
/// priority clustering within `±tol`.
#[allow(clippy::too_many_arguments)]
fn build_consensus_junction_map(
    raw_junc_counts: &BTreeMap<(u32, u32), f32>,
    strand: Strand,
    is_noisy_lr: bool,
    has_noncanon_noise: bool,
    guide_juncs: &[(u32, u32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> BTreeMap<(u32, u32), (u32, u32)> {
    if raw_junc_counts.is_empty() {
        return BTreeMap::new();
    }
    let tol = if is_noisy_lr {
        ONT_CONSENSUS_CLUSTER_TOL_BP
    } else {
        ONT_SPLICE_SNAP_TOL_BP
    };

    struct JuncItem {
        d: u32,
        a: u32,
        sup: f32,
        canon: f32,
        is_guide: bool,
        prio: f32,
    }

    let mut items: Vec<JuncItem> = Vec::with_capacity(raw_junc_counts.len());
    for (&(d, a), &sup) in raw_junc_counts {
        if d >= a || sup <= 0.0 {
            continue;
        }
        let canon = splice_dinucleotide_logodds(fasta, chrom_id, d, a, strand);
        let is_guide = guide_juncs.binary_search(&(d, a)).is_ok();
        let mult = if fasta.is_none() {
            1.0
        } else if canon >= 2.0 {
            4.0
        } else if canon >= 1.0 {
            2.0
        } else if canon >= 0.5 {
            1.2
        } else {
            0.5
        } * if is_guide { 2.0 } else { 1.0 };
        items.push(JuncItem {
            d,
            a,
            sup,
            canon,
            is_guide,
            prio: sup * mult,
        });
    }

    items.sort_by(|x, y| {
        y.is_guide
            .cmp(&x.is_guide)
            .then_with(|| y.prio.total_cmp(&x.prio))
            .then_with(|| y.sup.total_cmp(&x.sup))
            .then_with(|| y.canon.total_cmp(&x.canon))
            .then_with(|| x.d.cmp(&y.d))
            .then_with(|| x.a.cmp(&y.a))
    });

    struct Anchor {
        d: u32,
        a: u32,
        sup: f32,
        canon: f32,
        is_guide: bool,
    }

    let mut anchors: Vec<Anchor> = Vec::new();
    let mut anchors_by_donor: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut map: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();

    let find_absorb_anchor = |anchors: &[Anchor],
                              anchors_by_donor: &BTreeMap<u32, Vec<usize>>,
                              d: u32,
                              a: u32,
                              sup: f32,
                              canon: f32,
                              is_guide: bool|
     -> Option<usize> {
        let mut best: Option<(u32, f32, usize)> = None; // (l1, anchor_sup, idx)
        let d_lo = d.saturating_sub(tol);
        let d_hi = d.saturating_add(tol);
        for (_, idx_list) in anchors_by_donor.range(d_lo..=d_hi) {
            for &idx in idx_list {
                let anc = &anchors[idx];
                let dd = d.abs_diff(anc.d);
                let da = a.abs_diff(anc.a);
                if da > tol {
                    continue;
                }
                // Exact coordinate match always absorbs.
                let absorb = if dd == 0 && da == 0 {
                    true
                } else if is_guide {
                    // NEVER absorb an exact annotated guide intron into a different coordinate!
                    false
                } else if fasta.is_some() && canon < 0.5 {
                    // Non-canonical jitter snaps to a guide, observed canonical, or strong
                    // consensus anchor; on severely non-canonical libraries, never coalesce
                    // scattered 1-read non-canonical artifacts into a fake high-support anchor!
                    if has_noncanon_noise {
                        anc.is_guide || anc.canon >= 0.5 || (anc.sup >= sup && anc.sup >= 6.0)
                    } else {
                        anc.is_guide || anc.canon >= 0.5 || anc.sup >= sup
                    }
                } else if is_noisy_lr {
                    // Low-support ONT jitter absorbed by a dominant or guide nearby anchor (preserves real NAGNAG!),
                    // plus systematic minimap2 shifts onto a nearby non-GT-AG or ±1..2 bp tandem guide anchor
                    // that received virtually zero exact reads (`anc.sup < 0.05 * sup`).
                    let l1_anc = dd.saturating_add(da);
                    let guide_shift_absorb = anc.is_guide
                        && dd <= ONT_SPLICE_SNAP_TOL_BP
                        && da <= ONT_SPLICE_SNAP_TOL_BP
                        && ((anc.sup < 0.05 * sup
                            && ((fasta.is_some() && anc.canon < 2.0) || l1_anc <= 2))
                            || (anc.sup < 0.02 * sup && l1_anc <= 6));
                    guide_shift_absorb
                        || (sup <= 2.0
                            && (sup < 0.05 * anc.sup
                                || (anc.is_guide
                                    && dd <= ONT_SPLICE_SNAP_TOL_BP
                                    && da <= ONT_SPLICE_SNAP_TOL_BP)))
                } else if fasta.is_none() {
                    // Clean PacBio without FASTA: only absorb rare 1-read jitter next to a >=10x anchor.
                    sup <= 1.0 && anc.sup >= 10.0
                } else {
                    // Clean PacBio with FASTA: NEVER absorb a canonical GT-AG/GC-AG/AT-AC junction into another!
                    false
                };
                if !absorb {
                    continue;
                }
                let l1 = dd + da;
                let better = match best {
                    None => true,
                    Some((bl1, bsup, bidx)) => {
                        l1 < bl1
                            || (l1 == bl1
                                && (anc.sup > bsup + 1e-6
                                    || ((anc.sup - bsup).abs() <= 1e-6 && idx < bidx)))
                    }
                };
                if better {
                    best = Some((l1, anc.sup, idx));
                }
            }
        }
        best.map(|(_, _, idx)| idx)
    };

    for it in items {
        if let Some(aidx) = find_absorb_anchor(
            &anchors,
            &anchors_by_donor,
            it.d,
            it.a,
            it.sup,
            it.canon,
            it.is_guide,
        ) {
            anchors[aidx].sup += it.sup;
            map.insert((it.d, it.a), (anchors[aidx].d, anchors[aidx].a));
            continue;
        }
        // Priority 1: snap eligible jittered introns directly to a nearby guide intron within ±12 bp
        // (even if the exact guide intron had 0 un-jittered reads!).
        // Priority 2: FASTA canonical GT-AG / GC-AG motif snapping for non-canonical raw junctions
        // ONLY on normal libraries (preserving exact GT-AG, GC-AG, and AT-AC where canon >= 0.5).
        // On severely non-canonical libraries (`has_noncanon_noise`, e.g. raw pre-Iso-Seq3
        // HEYA8_PacBio), NEVER invent new GT-AG coordinates out of random genomic sequence within
        // ±12 bp — only snap onto already-observed canonical anchors above or exact guide introns!
        let (sd, sa, new_is_guide) = if !it.is_guide && !guide_juncs.is_empty() {
            if let Some((gd, ga)) = snap_intron_to_guide_if_eligible(
                it.d,
                it.a,
                strand,
                it.sup,
                |gd, ga| raw_junc_counts.get(&(gd, ga)).copied().unwrap_or(0.0),
                is_noisy_lr,
                guide_juncs,
                fasta,
                chrom_id,
            ) {
                (gd, ga, true)
            } else if !has_noncanon_noise && fasta.is_some() && it.canon < 0.5 {
                let (fd, fa_pos) = snap_intron_coords(it.d, it.a, strand, &[], fasta, chrom_id);
                (fd, fa_pos, false)
            } else {
                (it.d, it.a, false)
            }
        } else if !has_noncanon_noise && !it.is_guide && fasta.is_some() && it.canon < 0.5 {
            let (fd, fa_pos) = snap_intron_coords(it.d, it.a, strand, &[], fasta, chrom_id);
            (fd, fa_pos, false)
        } else {
            (it.d, it.a, it.is_guide)
        };
        let new_canon = if (sd, sa) == (it.d, it.a) {
            it.canon
        } else {
            splice_dinucleotide_logodds(fasta, chrom_id, sd, sa, strand)
        };
        if let Some(aidx) = find_absorb_anchor(
            &anchors,
            &anchors_by_donor,
            sd,
            sa,
            it.sup,
            new_canon,
            new_is_guide,
        ) {
            anchors[aidx].sup += it.sup;
            map.insert((it.d, it.a), (anchors[aidx].d, anchors[aidx].a));
        } else {
            let new_idx = anchors.len();
            anchors.push(Anchor {
                d: sd,
                a: sa,
                sup: it.sup,
                canon: new_canon,
                is_guide: new_is_guide,
            });
            anchors_by_donor.entry(sd).or_default().push(new_idx);
            map.insert((it.d, it.a), (sd, sa));
        }
    }

    map
}

type IntronList = SmallVec<[(u32, u32); 6]>;
type GroupedChainObs = BTreeMap<(Strand, IntronList), Vec<(u32, u32, f32, f32)>>;

/// Collapses raw observations grouped by `(strand, introns)` with strand-aware 5' and 3'
/// endpoint clustering tolerances, preserving exact 3' mode when `prefer_mode_ends` is set.
fn collapse_grouped_chains(
    grouped: GroupedChainObs,
    tol_5p: u32,
    tol_3p: u32,
) -> Vec<LongReadChain> {
    struct Cluster {
        anchor_start: u32,
        anchor_end: u32,
        start_wsum: f64,
        end_wsum: f64,
        best_end_w: f32,
        mode_end: u32,
        best_start_w: f32,
        mode_start: u32,
        support: f64,
        polya_support: f64,
    }

    let mut out: Vec<LongReadChain> = Vec::new();
    for ((strand, introns), mut list) in grouped {
        list.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
        });

        let (tol_start, tol_end) = match strand {
            Strand::Minus => (tol_3p, tol_5p),
            Strand::Plus | Strand::Unstranded => (tol_5p, tol_3p),
        };

        let mut clusters: Vec<Cluster> = Vec::new();
        for (obs_s, obs_e, obs_sup, obs_pa) in list {
            let mut best_idx = None;
            let mut best_dist = u32::MAX;
            for (idx, cl) in clusters.iter().enumerate() {
                let ds = obs_s.abs_diff(cl.anchor_start);
                let de = obs_e.abs_diff(cl.anchor_end);
                if ds <= tol_start && de <= tol_end {
                    let d = ds.saturating_add(de);
                    if d < best_dist {
                        best_dist = d;
                        best_idx = Some(idx);
                    }
                }
            }
            let w = obs_sup as f64;
            let pw = obs_pa as f64;
            if let Some(idx) = best_idx {
                let cl = &mut clusters[idx];
                cl.start_wsum += (obs_s as f64) * w;
                cl.end_wsum += (obs_e as f64) * w;
                cl.support += w;
                cl.polya_support += pw;
                cl.anchor_start = (cl.start_wsum / cl.support).round() as u32;
                cl.anchor_end = (cl.end_wsum / cl.support).round() as u32;
                if obs_sup > cl.best_end_w {
                    cl.best_end_w = obs_sup;
                    cl.mode_end = obs_e;
                }
                if obs_sup > cl.best_start_w {
                    cl.best_start_w = obs_sup;
                    cl.mode_start = obs_s;
                }
            } else {
                clusters.push(Cluster {
                    anchor_start: obs_s,
                    anchor_end: obs_e,
                    start_wsum: (obs_s as f64) * w,
                    end_wsum: (obs_e as f64) * w,
                    best_end_w: obs_sup,
                    mode_end: obs_e,
                    best_start_w: obs_sup,
                    mode_start: obs_s,
                    support: w,
                    polya_support: pw,
                });
            }
        }

        for cl in clusters {
            let mut s = if strand == Strand::Minus && tol_3p > LONG_READ_END_CLUSTER_TOL_BP {
                cl.mode_start
            } else {
                (cl.start_wsum / cl.support).round() as u32
            };
            let mut e = if strand == Strand::Plus && tol_3p > LONG_READ_END_CLUSTER_TOL_BP {
                cl.mode_end
            } else {
                (cl.end_wsum / cl.support).round() as u32
            };
            if let Some(&(fd, _)) = introns.first() {
                if s >= fd {
                    s = fd.saturating_sub(1);
                }
            }
            if let Some(&(_, la)) = introns.last() {
                if e <= la {
                    e = la.saturating_add(1);
                }
            }
            if s < e {
                out.push(LongReadChain {
                    start: s,
                    end: e,
                    strand,
                    introns: introns.clone(),
                    support: cl.support as f32,
                    polya_support: cl.polya_support as f32,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                });
            }
        }
    }

    sort_chains_det(&mut out);
    out
}

/// Pre-graph consensus splice-junction & exon-end clustering for standalone long-read loci.
#[allow(clippy::too_many_arguments)]
fn consensus_cluster_and_collapse_chains(
    raw_chains: Vec<LongReadChain>,
    target_strand: Strand,
    is_noisy_lr: bool,
    has_noncanon_noise: bool,
    guide_juncs: &[(u32, u32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Vec<LongReadChain> {
    // Pass 1: Tally raw intron counts across locus chains for micro-exon repair & mode clustering.
    let mut raw_junc_counts: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    for c in &raw_chains {
        for &(d, a) in &c.introns {
            if a >= d.saturating_add(MIN_SNAP_INTRON_LEN) {
                *raw_junc_counts.entry((d, a)).or_insert(0.0) += c.support;
            }
        }
    }

    // Pass 2: Repair tiny skips / spurious indel micro-exons, then re-tally for consensus map.
    let mut cleaned_chains: Vec<(LongReadChain, IntronList)> = Vec::with_capacity(raw_chains.len());
    let mut clean_junc_counts: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    for c in raw_chains {
        let eff_strand = if c.strand != Strand::Unstranded {
            c.strand
        } else {
            target_strand
        };
        let cleaned = clean_chain_introns(
            &c.introns,
            eff_strand,
            &raw_junc_counts,
            is_noisy_lr,
            guide_juncs,
            fasta,
            chrom_id,
        );
        for &(d, a) in &cleaned {
            *clean_junc_counts.entry((d, a)).or_insert(0.0) += c.support;
        }
        cleaned_chains.push((c, cleaned));
    }

    // Pass 3: Build mode-first guide/canonical consensus junction map (±15 bp ONT, ±12 bp PacBio).
    let consensus_map = build_consensus_junction_map(
        &clean_junc_counts,
        target_strand,
        is_noisy_lr,
        has_noncanon_noise,
        guide_juncs,
        fasta,
        chrom_id,
    );

    // Pass 4: Remap every chain's introns through the consensus map and group by identical chain.
    type IntronKey = (Strand, SmallVec<[(u32, u32); 6]>);
    let mut grouped: BTreeMap<IntronKey, Vec<(u32, u32, f32, f32)>> = BTreeMap::new();
    for (c, cleaned) in cleaned_chains {
        let mut snapped: SmallVec<[(u32, u32); 6]> = SmallVec::with_capacity(cleaned.len());
        for &(d, a) in &cleaned {
            let mapped = consensus_map.get(&(d, a)).copied().unwrap_or((d, a));
            snapped.push(mapped);
        }
        let valid_mono =
            snapped.iter().all(|&(d, a)| d < a) && snapped.windows(2).all(|w| w[0].1 < w[1].0);
        let final_introns = if valid_mono { snapped } else { cleaned };

        let mut s = c.start;
        let mut e = c.end;
        if let Some(&(fd, _)) = final_introns.first() {
            if s >= fd {
                s = fd.saturating_sub(1);
            }
        }
        if let Some(&(_, la)) = final_introns.last() {
            if e <= la {
                e = la.saturating_add(1);
            }
        }
        if s >= e {
            continue;
        }
        grouped.entry((c.strand, final_introns)).or_default().push((
            s,
            e,
            c.support,
            c.polya_support,
        ));
    }

    let (tol_5p, tol_3p) = if is_noisy_lr {
        (150, 75)
    } else {
        (LONG_READ_END_CLUSTER_TOL_BP, LONG_READ_END_CLUSTER_TOL_BP)
    };
    collapse_grouped_chains(grouped, tol_5p, tol_3p)
}

/// Noise-adaptive pre-graph junction & chain filter for standalone long-read loci.
/// Preserves 100% of clean PacBio HiFi/Iso-Seq canonical junctions (`GT-AG`/`GC-AG`/`AT-AC`) and
/// exact `-G` guide introns/SE guides, enforces Confluence's `1.5%` local flanking depth
/// non-canonical splice guard across ALL pure `--long` libraries when `-f` FASTA is supplied,
/// and eliminates noisy ONT/corrupted-PacBio singleton/non-canonical/stub artifacts via local
/// competition.
#[allow(clippy::too_many_arguments)]
fn filter_pure_long_read_chains_pre_graph(
    chains: Vec<LongReadChain>,
    strand: Strand,
    is_noisy_lr: bool,
    has_noncanon_noise: bool,
    guide_juncs: &[(u32, u32)],
    se_guides: &[(u32, u32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
    apply_locus_cap: bool,
) -> Vec<LongReadChain> {
    if chains.is_empty() {
        return chains;
    }

    let cov_rle = if fasta.is_some() {
        build_chain_exon_cov_rle(&chains)
    } else {
        Vec::new()
    };

    let mut junc_sup: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    let mut junc_max_min_flank: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut donor_tot: BTreeMap<u32, f32> = BTreeMap::new();
    let mut acc_tot: BTreeMap<u32, f32> = BTreeMap::new();
    let mut has_any_spliced = false;

    for c in &chains {
        if !c.introns.is_empty() {
            has_any_spliced = true;
            for (k, &(d, a)) in c.introns.iter().enumerate() {
                if d < a {
                    let left_len = if k == 0 {
                        d.saturating_sub(c.start)
                    } else {
                        d.saturating_sub(c.introns[k - 1].1)
                    };
                    let right_len = if k + 1 == c.introns.len() {
                        c.end.saturating_sub(a)
                    } else {
                        c.introns[k + 1].0.saturating_sub(a)
                    };
                    let mf = left_len.min(right_len);
                    let f_entry = junc_max_min_flank.entry((d, a)).or_insert(0);
                    *f_entry = (*f_entry).max(mf);

                    *junc_sup.entry((d, a)).or_insert(0.0) += c.support;
                    *donor_tot.entry(d).or_insert(0.0) += c.support;
                    *acc_tot.entry(a).or_insert(0.0) += c.support;
                }
            }
        }
    }

    // 1. Noise-adaptive junction support floor using strictly LOCAL splice-site competition
    //    AND local flanking exon read depth (`1.5%` guard for non-canonical junctions)
    //    plus ONT terminal micro-exon overhang stub suppression (e.g. minimap2 7M166440N artifacts!).
    //    Exact -G guide introns with support >= 1.0 are always preserved.
    let mut kept_juncs: Vec<((u32, u32), f32, f32, bool)> = Vec::with_capacity(junc_sup.len());
    for ((d, a), sup) in &junc_sup {
        let canon = splice_dinucleotide_logodds(fasta, chrom_id, *d, *a, strand);
        let is_guide = guide_juncs.binary_search(&(*d, *a)).is_ok();
        let dt = donor_tot.get(d).copied().unwrap_or(*sup);
        let at = acc_tot.get(a).copied().unwrap_or(*sup);
        let comp = dt.max(at);
        let max_mf = junc_max_min_flank.get(&(*d, *a)).copied().unwrap_or(0);

        let local_flank_depth = if fasta.is_some() && canon < 0.5 {
            let ld = rle_mean(&cov_rle, d.saturating_sub(50), *d);
            let rd = rle_mean(&cov_rle, *a, a.saturating_add(50));
            ld.max(rd).max(comp)
        } else {
            comp
        };

        let keep = if is_guide {
            *sup >= 1.0
        } else if is_noisy_lr {
            // Suppress minimap2 noisy ONT terminal micro-exon stub splices (<=12-18 bp flank).
            let stub_artifact = (max_mf <= 12 && *sup < 25.0)
                || (max_mf <= 18
                    && *sup < 10.0
                    && (*sup < 0.15 * comp || a.saturating_sub(*d) > 1000));
            if stub_artifact {
                false
            } else if fasta.is_some() {
                if canon >= 2.0 {
                    *sup >= 2.0 && (comp < 50.0 || *sup >= 0.01 * comp)
                } else if canon >= 1.0 {
                    *sup >= 2.0 && (comp < 40.0 || *sup >= 0.015 * comp)
                } else if canon >= 0.5 {
                    *sup >= 3.0 && (comp < 40.0 || *sup >= 0.02 * comp)
                } else if has_noncanon_noise {
                    // Corrupted non-canonical library (e.g. HEYA8_PacBio): enforce strict local
                    // flanking-depth non-canonical pruning to prevent combinatorial graph blowup
                    // and high-support RT/alignment template-switch artifacts.
                    max_mf >= 25 && *sup >= 30.0_f32.max(0.25 * local_flank_depth)
                } else {
                    *sup >= 6.0_f32.max(0.05 * comp).max(0.015 * local_flank_depth)
                }
            } else {
                *sup >= 2.0 && (comp < 50.0 || *sup >= 0.015 * comp)
            }
        } else if fasta.is_some() && canon < 0.5 {
            // Clean PacBio HiFi / Iso-Seq: preserve 100% of canonical (GT-AG/GC-AG/AT-AC) junctions,
            // while applying Confluence's 1.5% local flanking depth guard on non-canonical artifacts.
            *sup >= 3.0_f32.max(0.015 * local_flank_depth)
        } else {
            // Clean PacBio canonical junctions (or no FASTA): zero canonical pruning!
            *sup >= 1.0
        };

        if keep {
            kept_juncs.push(((*d, *a), *sup, canon, is_guide));
        }
    }

    // 2. Optional per-locus complexity cap (only enabled when called directly on a single locus).
    if apply_locus_cap && kept_juncs.len() > MAX_PURE_LR_LOCUS_JUNCS {
        kept_juncs.sort_by(|a, b| {
            b.3.cmp(&a.3)
                .then_with(|| (b.2 >= 0.5).cmp(&(a.2 >= 0.5)))
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        kept_juncs.truncate(MAX_PURE_LR_LOCUS_JUNCS);
    }

    let kept_set: BTreeSet<(u32, u32)> = kept_juncs.iter().map(|&(k, _, _, _)| k).collect();

    // 3. Filter chains cleanly against kept_set and noise-adaptive single/2-exon floors.
    //    On noisy ONT, strip rejected outer micro-exon stub introns (<=18 bp terminal overhang)
    //    to salvage the genuine inner exon chain instead of discarding the entire read!
    let mut out: Vec<LongReadChain> = Vec::with_capacity(chains.len());
    for mut c in chains {
        if is_noisy_lr && c.introns.len() >= 2 {
            // Trim rejected left outer micro-exon stub(s)
            while c.introns.len() >= 2 {
                let first = c.introns[0];
                if !kept_set.contains(&first) && first.0.saturating_sub(c.start) <= 18 {
                    c.start = first.1;
                    c.introns.remove(0);
                } else {
                    break;
                }
            }
            // Trim rejected right outer micro-exon stub(s)
            while c.introns.len() >= 2 {
                let last = *c.introns.last().unwrap();
                if !kept_set.contains(&last) && c.end.saturating_sub(last.1) <= 18 {
                    c.end = last.0;
                    c.introns.pop();
                } else {
                    break;
                }
            }
        }
        if c.start >= c.end {
            continue;
        }
        if c.introns.is_empty() {
            let protected_se = chain_overlaps_se_guide(&c, se_guides);
            if is_noisy_lr
                && !protected_se
                && ((apply_locus_cap && has_any_spliced)
                    || c.support < 5.0
                    || c.end.saturating_sub(c.start) < 250)
            {
                continue;
            }
            out.push(c);
        } else {
            if !c.introns.iter().all(|intron| kept_set.contains(intron)) {
                continue;
            }
            if is_noisy_lr
                && c.introns.len() == 1
                && c.support < 2.0
                && guide_juncs.binary_search(&c.introns[0]).is_err()
            {
                continue;
            }
            out.push(c);
        }
    }

    if apply_locus_cap && is_noisy_lr && out.len() > 1 {
        snap_shared_terminal_exon_ends(&mut out, strand, &[]);
    }

    sort_chains_det(&mut out);
    out
}

/// Snaps jittered 5'/3' outer endpoints across chains sharing the exact same outermost splice site
/// when within `±100 bp` (5') / `±60 bp` (3') of a stronger consensus endpoint. Endpoints matching
/// an already-admitted expressed guide in `protected_guides` are never collapsed away.
fn snap_shared_terminal_exon_ends(
    chains: &mut [LongReadChain],
    strand: Strand,
    protected_guides: &[GuideTranscript],
) {
    let mut protected_left: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut protected_right: BTreeSet<(u32, u32)> = BTreeSet::new();
    for g in protected_guides {
        if let Some(&(fd, _)) = g.introns.first() {
            protected_left.insert((fd, g.start));
        }
        if let Some(&(_, la)) = g.introns.last() {
            protected_right.insert((la, g.end));
        }
    }

    // Group by outermost donor/acceptor -> BTreeMap<end_pos, support>.
    let mut left_by_anchor: BTreeMap<u32, BTreeMap<u32, f32>> = BTreeMap::new();
    let mut right_by_anchor: BTreeMap<u32, BTreeMap<u32, f32>> = BTreeMap::new();
    for c in chains.iter() {
        if let Some(&(fd, _)) = c.introns.first() {
            *left_by_anchor
                .entry(fd)
                .or_default()
                .entry(c.start)
                .or_insert(0.0) += c.support;
        }
        if let Some(&(_, la)) = c.introns.last() {
            *right_by_anchor
                .entry(la)
                .or_default()
                .entry(c.end)
                .or_insert(0.0) += c.support;
        }
    }

    let build_end_snap = |by_anchor: &BTreeMap<u32, BTreeMap<u32, f32>>, tol: u32| {
        let mut snap: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for (&anc, ends) in by_anchor {
            let mut ranked: Vec<(u32, f32)> = ends.iter().map(|(&p, &s)| (p, s)).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut modes: Vec<(u32, f32)> = Vec::new();
            for (p, s) in ranked {
                if let Some((mp, _)) = modes.iter().find(|&&(mp, _)| mp.abs_diff(p) <= tol) {
                    snap.insert((anc, p), *mp);
                } else {
                    modes.push((p, s));
                    snap.insert((anc, p), p);
                }
            }
        }
        snap
    };

    let (left_tol, right_tol) = match strand {
        Strand::Minus => (60, 100),
        Strand::Plus | Strand::Unstranded => (100, 60),
    };
    let left_snap = build_end_snap(&left_by_anchor, left_tol);
    let right_snap = build_end_snap(&right_by_anchor, right_tol);

    for c in chains.iter_mut() {
        if let Some(&(fd, _)) = c.introns.first() {
            if !protected_left.contains(&(fd, c.start)) {
                if let Some(&ns) = left_snap.get(&(fd, c.start)) {
                    if ns < fd {
                        c.start = ns;
                    }
                }
            }
        }
        if let Some(&(_, la)) = c.introns.last() {
            if !protected_right.contains(&(la, c.end)) {
                if let Some(&ne) = right_snap.get(&(la, c.end)) {
                    if ne > la {
                        c.end = ne;
                    }
                }
            }
        }
    }
}

fn sort_chains_det(chains: &mut [LongReadChain]) {
    chains.sort_unstable_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.introns.as_slice().cmp(b.introns.as_slice()))
            .then_with(|| a.support.total_cmp(&b.support))
    });
}

// ---------------------------------------------------------------------------
// Stage 2: Nascent-Physics 5' Truncation Scoring
// ---------------------------------------------------------------------------

/// Determines for each chain whether it is strictly 5'-nested inside a longer sibling chain.
/// Returns `(has_longer_5p_sibling, max_sibling_support)` per chain.
fn compute_5p_sibling_nesting(
    chains: &[LongReadChain],
    default_strand: Strand,
) -> Vec<(bool, f32)> {
    let mut out = vec![(false, 0.0f32); chains.len()];
    for (i, c) in chains.iter().enumerate() {
        let st = if c.strand != Strand::Unstranded {
            c.strand
        } else {
            default_strand
        };
        let mut nested = false;
        let mut max_supp = 0.0f32;

        for (j, s) in chains.iter().enumerate() {
            if i == j || s.support < 1.0 || !strands_compatible(c.strand, s.strand) {
                continue;
            }
            let is_5p_sub = match st {
                Strand::Minus => is_5p_nested_minus(c, s),
                Strand::Plus | Strand::Unstranded => is_5p_nested_plus(c, s),
            };
            if is_5p_sub {
                nested = true;
                max_supp = max_supp.max(s.support);
            }
        }
        out[i] = (nested, max_supp);
    }
    out
}

fn is_5p_nested_plus(c: &LongReadChain, s: &LongReadChain) -> bool {
    if s.start.saturating_add(50) >= c.start {
        return false;
    }
    if c.introns.is_empty() {
        let s_last_exon_start = s.introns.last().map(|&(_, a)| a).unwrap_or(s.start);
        c.start.saturating_add(20) >= s_last_exon_start && c.end <= s.end.saturating_add(50)
    } else if s.introns.len() >= c.introns.len() && s.introns.ends_with(&c.introns) {
        let dropped = s.introns.len() - c.introns.len();
        if dropped == 0 {
            true
        } else {
            // Must start inside (or at) the exon downstream of the last dropped intron,
            // avoiding penalizing a true intronic alternative TSS starting deep inside the intron.
            let prev_acc = s.introns[dropped - 1].1;
            c.start.saturating_add(20) >= prev_acc
        }
    } else {
        false
    }
}

fn is_5p_nested_minus(c: &LongReadChain, s: &LongReadChain) -> bool {
    if s.end <= c.end.saturating_add(50) {
        return false;
    }
    if c.introns.is_empty() {
        let s_last_exon_end = s.introns.first().map(|&(d, _)| d).unwrap_or(s.end);
        c.end <= s_last_exon_end.saturating_add(20) && c.start.saturating_add(50) >= s.start
    } else if s.introns.len() >= c.introns.len() && s.introns.starts_with(&c.introns) {
        let dropped = s.introns.len() - c.introns.len();
        if dropped == 0 {
            true
        } else {
            let prev_donor = s.introns[c.introns.len()].0;
            c.end <= prev_donor.saturating_add(20)
        }
    } else {
        false
    }
}

/// Scores a long-read chain's 5' completeness in `[0.0, 1.0]` using:
/// - `graph.nascent_tss_pause_per_node` (or fallback local nascent initiation pause from `tile_group`),
/// - nearby `ExonNode.p_tss`,
/// - full-length sibling chains and upstream splice graph connectivity.
///
/// Returns `(five_prime_complete, is_5p_nested)`.
#[allow(clippy::too_many_arguments)]
fn score_five_prime_completeness(
    chain: &LongReadChain,
    tss_group_supp: f32,
    use_peak_tss_supp: bool,
    strand: Strand,
    has_longer_5p_sibling: bool,
    max_sibling_support: f32,
    is_noisy_lr: bool,
    graph: &SpliceGraph,
    tile_group: &TileGroup,
    calib: &CohortCalibration,
) -> (f32, bool) {
    let tss_pos = match strand {
        Strand::Minus => chain.end,
        Strand::Plus | Strand::Unstranded => chain.start,
    };

    // Locate anchor exon node near biological TSS.
    let tss_node_idx = find_node_for_tss(graph, tss_pos, strand);

    // Check if the anchor exon is already downstream of an upstream splice edge in `graph`
    // (catches 5'-truncated reads even when no full-length long-read sibling was sequenced).
    let has_upstream_graph_splice = tss_node_idx.is_some_and(|nid| {
        graph.edges.iter().any(|e| {
            e.kind == EdgeKind::Splice
                && match strand {
                    Strand::Minus => e.from == nid,
                    Strand::Plus | Strand::Unstranded => e.to == nid,
                }
        })
    });
    let is_nested = has_longer_5p_sibling || has_upstream_graph_splice;

    // Gather BoundaryNet / ExonNode p_tss only when tss_pos sits within ±60 bp of an exon's TSS.
    let mut local_p_tss = 0.0f32;
    for ex in &graph.exons {
        let ex_tss = match strand {
            Strand::Minus => ex.end,
            Strand::Plus | Strand::Unstranded => ex.start,
        };
        if ex_tss.abs_diff(tss_pos) <= 60 {
            local_p_tss = local_p_tss.max(ex.p_tss.clamp(0.0, 1.0));
        }
    }

    // Gather nascent Pol II TSS pause signal from `graph.nascent_tss_pause_per_node`
    // (or directly from `tile_group.nascent_samples` as fallback when per-node vector is empty).
    let (has_nascent_tss, nascent_tss_score) =
        eval_local_nascent_tss_score(tss_pos, tss_node_idx, strand, graph, tile_group, calib);

    let score = if has_nascent_tss {
        if nascent_tss_score >= 0.45 {
            // Genuine Pol II initiation pause at this 5' site (keeps real alt promoters too!).
            let blended = 0.75 * nascent_tss_score + 0.25 * local_p_tss.max(nascent_tss_score);
            if !is_nested {
                blended.max(0.70).clamp(0.0, 1.0)
            } else {
                blended.clamp(0.0, 1.0)
            }
        } else if is_nested {
            if local_p_tss >= 0.55 {
                let supp_ratio = if max_sibling_support > 0.0 {
                    chain.support / (chain.support + max_sibling_support)
                } else {
                    0.3
                };
                (0.50 * local_p_tss + 0.25 * nascent_tss_score + 0.20 * supp_ratio + 0.10)
                    .clamp(0.0, 1.0)
            } else {
                // Strictly nested inside a longer transcript/graph with NO nascent Pol II pause!
                (0.45 * nascent_tss_score + 0.20 * local_p_tss).clamp(0.0, 0.35)
            }
        } else {
            (0.45 + 0.35 * nascent_tss_score + 0.20 * local_p_tss).clamp(0.0, 1.0)
        }
    } else if !is_nested {
        (0.65 + 0.35 * local_p_tss).clamp(0.0, 1.0)
    } else {
        let eff_supp = if use_peak_tss_supp {
            tss_group_supp
        } else {
            chain.support.max(tss_group_supp)
        };
        let supp_ratio = if max_sibling_support > 0.0 {
            eff_supp / (eff_supp + max_sibling_support)
        } else {
            0.3
        };
        if local_p_tss >= 0.55 {
            (0.55 * local_p_tss + 0.25 * supp_ratio + 0.10).clamp(0.0, 1.0)
        } else if graph.exons.is_empty()
            && is_noisy_lr
            && ((eff_supp >= 4.0 && supp_ratio >= 0.42) || supp_ratio >= 0.55)
        {
            // Noisy ONT pure long-read mode without nascent/RNA BoundaryNet: a dominant or
            // strongly supported 5' start site (>=42-55% of any upstream readthrough/alt-TSS
            // sibling!) is a genuine canonical/alternative promoter, NOT a 5'-truncated fragment.
            (0.48 + 0.48 * supp_ratio).clamp(0.48, 0.96)
        } else {
            (0.35 * local_p_tss + 0.25 * supp_ratio).clamp(0.0, 0.40)
        }
    };

    (score, is_nested)
}

fn find_node_for_tss(graph: &SpliceGraph, tss_pos: u32, strand: Strand) -> Option<usize> {
    let mut best: Option<(u32, usize)> = None;
    for (idx, ex) in graph.exons.iter().enumerate() {
        let ex_tss = match strand {
            Strand::Minus => ex.end,
            Strand::Plus | Strand::Unstranded => ex.start,
        };
        let dist = ex_tss.abs_diff(tss_pos);
        let contains = match strand {
            Strand::Minus => ex.start < tss_pos && tss_pos <= ex.end,
            Strand::Plus | Strand::Unstranded => ex.start <= tss_pos && tss_pos < ex.end,
        };
        if dist <= 100 || contains {
            let key = if contains { dist } else { dist + 1000 };
            if best.is_none_or(|(bd, _)| key < bd) {
                best = Some((key, idx));
            }
        }
    }
    best.map(|(_, idx)| idx)
}

fn find_node_for_tes(graph: &SpliceGraph, tes_pos: u32, strand: Strand) -> Option<usize> {
    let mut best: Option<(u32, usize)> = None;
    for (idx, ex) in graph.exons.iter().enumerate() {
        let ex_tes = match strand {
            Strand::Minus => ex.start,
            Strand::Plus | Strand::Unstranded => ex.end,
        };
        let dist = ex_tes.abs_diff(tes_pos);
        let contains = match strand {
            Strand::Minus => ex.start <= tes_pos && tes_pos < ex.end,
            Strand::Plus | Strand::Unstranded => ex.start < tes_pos && tes_pos <= ex.end,
        };
        if dist <= 100 || contains {
            let key = if contains { dist } else { dist + 1000 };
            if best.is_none_or(|(bd, _)| key < bd) {
                best = Some((key, idx));
            }
        }
    }
    best.map(|(_, idx)| idx)
}

fn eval_local_nascent_tss_score(
    tss_pos: u32,
    tss_node_idx: Option<usize>,
    strand: Strand,
    graph: &SpliceGraph,
    tile_group: &TileGroup,
    calib: &CohortCalibration,
) -> (bool, f32) {
    if !graph.nascent_tss_pause_per_node.is_empty() {
        let max_pause = graph
            .nascent_tss_pause_per_node
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f32, f32::max);
        if max_pause > 0.0 {
            let mut local_pause = 0.0f32;
            for (idx, ex) in graph.exons.iter().enumerate() {
                let ex_tss = match strand {
                    Strand::Minus => ex.end,
                    Strand::Plus | Strand::Unstranded => ex.start,
                };
                if ex_tss.abs_diff(tss_pos) <= 100 {
                    let v = graph
                        .nascent_tss_pause_per_node
                        .get(idx)
                        .copied()
                        .unwrap_or(0.0);
                    if v.is_finite() {
                        local_pause = local_pause.max(v);
                    }
                }
            }
            if local_pause == 0.0 {
                if let Some(nid) = tss_node_idx {
                    let ex = &graph.exons[nid];
                    let ex_tss = match strand {
                        Strand::Minus => ex.end,
                        Strand::Plus | Strand::Unstranded => ex.start,
                    };
                    if ex_tss.abs_diff(tss_pos) <= 150 {
                        local_pause = graph
                            .nascent_tss_pause_per_node
                            .get(nid)
                            .copied()
                            .unwrap_or(0.0)
                            .max(0.0);
                    }
                }
            }

            let rel_pause = (local_pause / max_pause).clamp(0.0, 1.0);
            let abs_pause = if max_pause <= 1.05 {
                local_pause.clamp(0.0, 1.0)
            } else {
                (local_pause / (local_pause + 1.5)).clamp(0.0, 1.0)
            };
            return (true, (0.5 * rel_pause + 0.5 * abs_pause).clamp(0.0, 1.0));
        }
    }

    // Fallback: compute local nascent TSS pause directly from `tile_group.nascent_samples`.
    if tile_group.nascent_samples.is_empty()
        || calib.nascent.is_empty()
        || strand == Strand::Unstranded
    {
        return (false, 0.0);
    }

    let (pause_s, pause_e, up_s, up_e) = match strand {
        Strand::Plus => (
            tss_pos,
            tss_pos.saturating_add(150),
            tss_pos.saturating_sub(300),
            tss_pos.saturating_sub(50),
        ),
        Strand::Minus => (
            tss_pos.saturating_sub(150),
            tss_pos,
            tss_pos.saturating_add(50),
            tss_pos.saturating_add(300),
        ),
        Strand::Unstranded => return (false, 0.0),
    };

    let mut any_active_track = false;
    let mut best_score = 0.0f32;
    let locus_s = graph.start.min(tss_pos);
    let locus_e = graph.end.max(tss_pos.saturating_add(150));

    for (m, nc) in calib.nascent.iter().enumerate() {
        let bins = tile_group.nascent_active_10bp(m, strand, calib);
        if bins.is_empty() {
            continue;
        }
        let locus_mean = mean_10bp_bins(&bins, locus_s, locus_e);
        if locus_mean <= nc.noise_floor {
            continue;
        }
        any_active_track = true;
        let pause_mean = mean_10bp_bins(&bins, pause_s, pause_e);
        let up_mean = mean_10bp_bins(&bins, up_s, up_e);
        let floor = nc.noise_floor.max(1e-3);
        let step_ratio = pause_mean / (up_mean + floor);
        let rel_strength = pause_mean / (locus_mean + floor);
        let track_score = if pause_mean > 2.0 * floor && step_ratio >= 2.0 && rel_strength >= 1.2 {
            (step_ratio / (step_ratio + 2.0)).clamp(0.0, 1.0)
        } else {
            (0.25 * (pause_mean / (up_mean + locus_mean + floor))).clamp(0.0, 0.35)
        };
        best_score = best_score.max(track_score);
    }

    (any_active_track, best_score)
}

fn mean_10bp_bins(bins: &[(u32, f32)], start: u32, end: u32) -> f32 {
    if end <= start || bins.is_empty() {
        return 0.0;
    }
    let b_start = (start / 10) * 10;
    let b_end = ((end - 1) / 10) * 10;
    let n_bins = ((b_end - b_start) / 10 + 1) as f32;
    let idx = bins.partition_point(|&(pos, _)| pos < b_start);
    let mut sum = 0.0f32;
    for &(pos, val) in &bins[idx..] {
        if pos > b_end {
            break;
        }
        sum += val;
    }
    sum / n_bins
}

// ---------------------------------------------------------------------------
// Stage 3: Nascent-TTZ-Gated Internal Poly(A)-Priming Rejection
// ---------------------------------------------------------------------------

/// Returns true iff genomic DNA immediately downstream of `tes_pos` on `strand` contains an
/// 8-bp A-rich window (`>= 6 A` on `+`, `>= 6 T` on `-`) within `[-2, +20)` bp of cleavage.
pub fn has_downstream_genomic_a_tract(
    fasta: &FastaStore,
    chrom_id: usize,
    tes_pos: u32,
    strand: Strand,
) -> bool {
    let (win_s, win_e, target_base) = match strand {
        Strand::Plus => (tes_pos.saturating_sub(2), tes_pos.saturating_add(20), b'A'),
        Strand::Minus => (tes_pos.saturating_sub(20), tes_pos.saturating_add(2), b'T'),
        Strand::Unstranded => return false,
    };
    fasta
        .with_seq(chrom_id, win_s, win_e, |seq| {
            if seq.len() < 8 {
                return false;
            }
            seq.windows(8).any(|w| {
                w.iter()
                    .filter(|&&b| b.to_ascii_uppercase() == target_base)
                    .count()
                    >= 6
            })
        })
        .unwrap_or(false)
}

/// Returns true iff a canonical PAS hexamer (`AATAAA`, `ATTAAA`, etc.) occurs `5..45 bp`
/// upstream of `tes_pos` on `strand`.
pub fn has_upstream_pas_hexamer(
    fasta: &FastaStore,
    chrom_id: usize,
    tes_pos: u32,
    strand: Strand,
) -> bool {
    let (win_s, win_e, motifs) = match strand {
        Strand::Plus => (
            tes_pos.saturating_sub(45),
            tes_pos.saturating_sub(5),
            &CANONICAL_PAS_PLUS[..],
        ),
        Strand::Minus => (
            tes_pos.saturating_add(5),
            tes_pos.saturating_add(45),
            &CANONICAL_PAS_MINUS[..],
        ),
        Strand::Unstranded => return false,
    };
    if win_e <= win_s {
        return false;
    }
    fasta
        .with_seq(chrom_id, win_s, win_e, |seq| {
            if seq.len() < 6 {
                return false;
            }
            seq.windows(6).any(|w| {
                let up = [
                    w[0].to_ascii_uppercase(),
                    w[1].to_ascii_uppercase(),
                    w[2].to_ascii_uppercase(),
                    w[3].to_ascii_uppercase(),
                    w[4].to_ascii_uppercase(),
                    w[5].to_ascii_uppercase(),
                ];
                motifs.contains(&&up)
            })
        })
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
fn detect_internal_priming(
    chain: &LongReadChain,
    tes_group_support: f32,
    has_downstream_continuation: bool,
    strand: Strand,
    graph: &SpliceGraph,
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> bool {
    let Some(fa) = fasta else {
        return false;
    };
    if strand == Strand::Unstranded {
        return false;
    }

    let tes_pos = match strand {
        Strand::Minus => chain.start,
        Strand::Plus => chain.end,
        Strand::Unstranded => return false,
    };

    if !has_downstream_genomic_a_tract(fa, chrom_id, tes_pos, strand) {
        return false;
    }
    if has_upstream_pas_hexamer(fa, chrom_id, tes_pos, strand) {
        return false;
    }

    // In standalone pure `--long` mode (`graph.exons.is_empty()`), a multi-read spliced chain
    // terminating at the outermost 3' end of its terminal intron (with zero downstream continuation
    // reads past it) is a real transcript TES that happens to sit upstream of a genomic A-rich
    // sequence, NOT internal priming inside a longer exon/intron.
    let eff_supp = chain.support.max(tes_group_support);
    if graph.exons.is_empty()
        && !chain.introns.is_empty()
        && !has_downstream_continuation
        && eff_supp >= 2.0
    {
        return false;
    }

    // Check nascent TTZ cleavage drop at this TES position.
    let (has_nascent_ttz_data, local_ttz_drop) =
        eval_local_nascent_ttz_drop(tes_pos, strand, graph, tile_group, calib);
    if has_nascent_ttz_data && local_ttz_drop >= 0.40 {
        return false;
    }

    // Check nearby BoundaryNet ExonNode.p_tes (within ±100 bp of an exon's biological TES).
    let mut local_p_tes = 0.0f32;
    let mut has_sr_tes_cand = false;
    for ex in &graph.exons {
        let ex_tes = match strand {
            Strand::Minus => ex.start,
            Strand::Plus => ex.end,
            Strand::Unstranded => ex.end,
        };
        if ex_tes.abs_diff(tes_pos) <= 100 {
            local_p_tes = local_p_tes.max(ex.p_tes.clamp(0.0, 1.0));
            if ex.is_tes_candidate && ex.p_tes >= 0.55 {
                has_sr_tes_cand = true;
            }
        }
    }

    if has_sr_tes_cand && eff_supp >= 3.0 {
        return false;
    }

    if has_nascent_ttz_data || graph.has_nascent_locus {
        // When nascent transcription tracks are present, nascent TTZ drop is authoritative:
        // rescue if BoundaryNet TES + partial termination OR strong multi-read PacBio support + BoundaryNet TES.
        if (local_p_tes >= 0.90 && local_ttz_drop >= 0.25)
            || (local_p_tes >= 0.60 && eff_supp >= 5.0)
            || (local_p_tes >= 0.70 && eff_supp >= 3.0)
        {
            return false;
        }
    } else if local_p_tes >= 0.80
        || (local_p_tes >= 0.60 && eff_supp >= 5.0)
        || (local_p_tes >= 0.70 && eff_supp >= 3.0)
    {
        return false;
    }

    true
}

fn eval_local_nascent_ttz_drop(
    tes_pos: u32,
    strand: Strand,
    graph: &SpliceGraph,
    tile_group: &TileGroup,
    calib: &CohortCalibration,
) -> (bool, f32) {
    if !graph.nascent_ttz_drop_per_node.is_empty() {
        let mut local_drop = 0.0f32;
        for (idx, ex) in graph.exons.iter().enumerate() {
            let ex_tes = match strand {
                Strand::Minus => ex.start,
                Strand::Plus | Strand::Unstranded => ex.end,
            };
            if ex_tes.abs_diff(tes_pos) <= 100 {
                let v = graph
                    .nascent_ttz_drop_per_node
                    .get(idx)
                    .copied()
                    .unwrap_or(0.0);
                if v.is_finite() {
                    local_drop = local_drop.max(v);
                }
            }
        }
        return (true, local_drop);
    }

    // Fallback: measure nascent termination drop directly from `tile_group.nascent_samples`.
    if tile_group.nascent_samples.is_empty()
        || calib.nascent.is_empty()
        || strand == Strand::Unstranded
    {
        return (false, 0.0);
    }

    let (up_s, up_e, dn_s, dn_e) = match strand {
        Strand::Plus => (
            tes_pos.saturating_sub(500),
            tes_pos,
            tes_pos.saturating_add(1500),
            tes_pos.saturating_add(3500),
        ),
        Strand::Minus => (
            tes_pos,
            tes_pos.saturating_add(500),
            tes_pos.saturating_sub(3500),
            tes_pos.saturating_sub(1500),
        ),
        Strand::Unstranded => return (false, 0.0),
    };

    let mut any_active = false;
    let mut best_drop = 0.0f32;
    for (m, nc) in calib.nascent.iter().enumerate() {
        let bins = tile_group.nascent_active_10bp(m, strand, calib);
        if bins.is_empty() {
            continue;
        }
        let up_mean = mean_10bp_bins(&bins, up_s, up_e);
        if up_mean <= nc.noise_floor {
            continue;
        }
        any_active = true;
        let dn_mean = mean_10bp_bins(&bins, dn_s, dn_e);
        let drop = (1.0 - dn_mean / (up_mean + 1e-6)).clamp(0.0, 1.0);
        best_drop = best_drop.max(drop);
    }

    (any_active, best_drop)
}

// ---------------------------------------------------------------------------
// Stage 4: Graph Augmentation, Node Remapping, Pure Long-Read Topology & Phasing
// ---------------------------------------------------------------------------

fn chain_exons(chain: &LongReadChain) -> Vec<(u32, u32)> {
    let mut exons = Vec::with_capacity(chain.introns.len() + 1);
    let mut cur = chain.start;
    for &(d, a) in &chain.introns {
        if cur < d {
            exons.push((cur, d));
        }
        cur = a;
    }
    if cur < chain.end {
        exons.push((cur, chain.end));
    }
    exons
}

/// Clusters raw endpoint `(pos -> (support, polya_support))` greedily by descending support
/// within `±tol_bp`, returning `(mode_pos, total_support, polya_support)`.
fn cluster_endpoint_modes(raw: &BTreeMap<u32, (f32, f32)>, tol_bp: u32) -> Vec<(u32, f32, f32)> {
    let mut ranked: Vec<(u32, f32, f32)> = raw.iter().map(|(&p, &(s, pa))| (p, s, pa)).collect();
    ranked.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut modes: Vec<(u32, f32, f32)> = Vec::new();
    for (p, s, pa) in ranked {
        let mut best: Option<(u32, usize)> = None;
        for (idx, &(mp, _, _)) in modes.iter().enumerate() {
            let d = mp.abs_diff(p);
            if d <= tol_bp && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, idx));
            }
        }
        if let Some((_, idx)) = best {
            modes[idx].1 += s;
            modes[idx].2 += pa;
        } else {
            modes.push((p, s, pa));
        }
    }
    modes.sort_unstable_by_key(|&(p, _, _)| p);
    modes
}

/// Finds exact 1-bp mode of long-read 3' termini (`polya_tes_ends` preferred, fallback `tes_ends`)
/// within `±tol_bp` of `target_tes` (0-based half-open coord).
fn find_exact_lr_tes_mode(
    tile_group: &TileGroup,
    strand: Strand,
    target_tes: u32,
    tol_bp: u32,
) -> Option<(u32, f32, f32)> {
    if tile_group.long_read_samples.is_empty() || strand == Strand::Unstranded {
        return None;
    }
    let lo = target_tes.saturating_sub(tol_bp);
    let hi = target_tes.saturating_add(tol_bp);
    let mut by_pos: BTreeMap<u32, (f32, f32)> = BTreeMap::new(); // coord -> (tot, polya)
    for lr in &tile_group.long_read_samples {
        let idx = lr.tes_ends.partition_point(|&(p, _, _)| {
            let c = if strand == Strand::Plus {
                p.saturating_add(1)
            } else {
                p
            };
            c < lo
        });
        for &(p, st, w) in &lr.tes_ends[idx..] {
            let c = if strand == Strand::Plus {
                p.saturating_add(1)
            } else {
                p
            };
            if c > hi {
                break;
            }
            if st == strand && w > 0.0 {
                by_pos.entry(c).or_insert((0.0, 0.0)).0 += w;
            }
        }
        let pidx = lr.polya_tes_ends.partition_point(|&(p, _, _)| {
            let c = if strand == Strand::Plus {
                p.saturating_add(1)
            } else {
                p
            };
            c < lo
        });
        for &(p, st, w) in &lr.polya_tes_ends[pidx..] {
            let c = if strand == Strand::Plus {
                p.saturating_add(1)
            } else {
                p
            };
            if c > hi {
                break;
            }
            if st == strand && w > 0.0 {
                by_pos.entry(c).or_insert((0.0, 0.0)).1 += w;
            }
        }
    }
    if by_pos.is_empty() {
        return None;
    }
    let mut total_w = 0.0f32;
    let mut total_pa = 0.0f32;
    let mut best: Option<(u32, f32, f32)> = None; // (pos, polya_w, tot_w)
    for (c, (tw, pw)) in by_pos {
        total_w += tw;
        total_pa += pw;
        let better = match best {
            None => true,
            Some((bp, bpw, btw)) => {
                (pw > 0.0 && bpw == 0.0)
                    || ((pw > 0.0) == (bpw > 0.0)
                        && (pw > bpw + 1e-6
                            || ((pw - bpw).abs() <= 1e-6
                                && (tw > btw + 1e-6
                                    || ((tw - btw).abs() <= 1e-6
                                        && c.abs_diff(target_tes) < bp.abs_diff(target_tes))))))
            }
        };
        if better {
            best = Some((c, pw, tw));
        }
    }
    best.map(|(p, _, _)| (p, total_w, total_pa))
}

/// Sums exact 1-bp long-read 5' terminus weights (`tss_ends`) within `±tol_bp` of `center`.
fn sum_lr_tss_in_window(tile_group: &TileGroup, strand: Strand, center: u32, tol_bp: u32) -> f32 {
    if tile_group.long_read_samples.is_empty() || strand == Strand::Unstranded {
        return 0.0;
    }
    let lo = center.saturating_sub(tol_bp);
    let hi = center.saturating_add(tol_bp);
    let mut total = 0.0f32;
    for lr in &tile_group.long_read_samples {
        let idx = lr.tss_ends.partition_point(|&(p, _, _)| {
            let c = if strand == Strand::Minus {
                p.saturating_add(1)
            } else {
                p
            };
            c < lo
        });
        for &(p, st, w) in &lr.tss_ends[idx..] {
            let c = if strand == Strand::Minus {
                p.saturating_add(1)
            } else {
                p
            };
            if c > hi {
                break;
            }
            if st == strand && w > 0.0 {
                total += w;
            }
        }
    }
    total
}

/// Sums exact 1-bp long-read 3' terminus weights (`tes_ends`) within `±tol_bp` of `center`.
fn sum_lr_tes_in_window(tile_group: &TileGroup, strand: Strand, center: u32, tol_bp: u32) -> f32 {
    if tile_group.long_read_samples.is_empty() || strand == Strand::Unstranded {
        return 0.0;
    }
    let lo = center.saturating_sub(tol_bp);
    let hi = center.saturating_add(tol_bp);
    let mut total = 0.0f32;
    for lr in &tile_group.long_read_samples {
        let idx = lr.tes_ends.partition_point(|&(p, _, _)| {
            let c = if strand == Strand::Plus {
                p.saturating_add(1)
            } else {
                p
            };
            c < lo
        });
        for &(p, st, w) in &lr.tes_ends[idx..] {
            let c = if strand == Strand::Plus {
                p.saturating_add(1)
            } else {
                p
            };
            if c > hi {
                break;
            }
            if st == strand && w > 0.0 {
                total += w;
            }
        }
    }
    total
}

/// Returns `Some(k)` iff spliced chain `c` is a contiguous boundary-consistent subchain
/// `g.introns[k..k + c.introns.len()]` of multi-exon guide `g` (zero intron retention at ends).
fn chain_is_compatible_subchain_of_guide(
    c: &LongReadChain,
    g: &GuideTranscript,
    overhang_tol: u32,
) -> Option<usize> {
    let m = c.introns.len();
    let n = g.introns.len();
    if m == 0 || m > n {
        return None;
    }
    if c.start >= c.introns[0].0 || c.end <= c.introns[m - 1].1 {
        return None;
    }
    for k in 0..=(n - m) {
        if g.introns[k..(k + m)] != c.introns[..] {
            continue;
        }
        if k > 0 && c.start < g.introns[k - 1].1.saturating_sub(overhang_tol) {
            continue;
        }
        if k + m < n && c.end > g.introns[k + m].0.saturating_add(overhang_tol) {
            continue;
        }
        return Some(k);
    }
    None
}

/// Clusters `(pos, sup, pa)` endpoints within `±tol_bp` by descending support, returning
/// `(weighted_mode_pos, total_sup, total_pa)`.
fn cluster_end_obs(obs: &[(u32, f32, f32)], tol_bp: u32) -> Vec<(u32, f32, f32)> {
    let mut by_pos: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
    for &(p, s, pa) in obs {
        if s > 0.0 {
            let e = by_pos.entry(p).or_insert((0.0, 0.0));
            e.0 += s;
            e.1 += pa;
        }
    }
    cluster_endpoint_modes(&by_pos, tol_bp)
}

/// Resolves biological TSS & TES of an admitted `-G` guide transcript with jitter resistance:
/// - Keeps exact guide coordinates whenever empirical read ends agree within `±25 bp` OR reads
///   are sparse / 5'-truncated / dispersed.
/// - Overrides jittered guide ends (`|emp - g| > 25 bp`) when empirical long reads provide tight,
///   well-supported (or poly(A)-anchored) terminus evidence disagreeing with `g`.
#[allow(clippy::too_many_arguments)]
fn resolve_guide_endpoints_jitter_resistant(
    g: &GuideTranscript,
    tss_chains: &[&LongReadChain],
    tes_chains: &[&LongReadChain],
    strand: Strand,
    is_noisy_lr: bool,
    tile_group: &TileGroup,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> GuideTranscript {
    const END_AGREE_TOL: u32 = 25;
    let (g_tss, g_tes) = match strand {
        Strand::Minus => (g.end, g.start),
        Strand::Plus | Strand::Unstranded => (g.start, g.end),
    };

    // Valid genomic bounds strictly outside the outermost splice sites (for multi-exon guides).
    let valid_tes = |pos: u32| -> bool {
        if let (Some(&(fd, _)), Some(&(_, la))) = (g.introns.first(), g.introns.last()) {
            match strand {
                Strand::Plus => pos > la,
                Strand::Minus => pos < fd,
                Strand::Unstranded => pos > la,
            }
        } else {
            true
        }
    };
    let valid_tss = |pos: u32| -> bool {
        if let (Some(&(fd, _)), Some(&(_, la))) = (g.introns.first(), g.introns.last()) {
            match strand {
                Strand::Plus => pos < fd,
                Strand::Minus => pos > la,
                Strand::Unstranded => pos < fd,
            }
        } else {
            true
        }
    };

    // --- 1. Resolve 3' TES ---
    let mut resolved_tes = g_tes;
    let non_primed_tes: Vec<&LongReadChain> = tes_chains
        .iter()
        .copied()
        .filter(|c| !c.is_internal_priming_suspect)
        .collect();
    if !non_primed_tes.is_empty() {
        let tot_sup: f32 = non_primed_tes.iter().map(|c| c.support).sum();
        if tot_sup > 0.0 {
            let cl_tol = if is_noisy_lr { 75 } else { 35 };
            let refine_tol = if is_noisy_lr { 60 } else { 20 };
            let raw_obs: Vec<(u32, f32, f32)> = non_primed_tes
                .iter()
                .map(|c| {
                    let pos = if strand == Strand::Minus {
                        c.start
                    } else {
                        c.end
                    };
                    (pos, c.support, c.polya_support)
                })
                .collect();
            let raw_clusters = cluster_end_obs(&raw_obs, cl_tol);
            let mut refined_obs: Vec<(u32, f32, f32)> = Vec::with_capacity(raw_clusters.len());
            for (center, sup, pa) in raw_clusters {
                let pos = find_exact_lr_tes_mode(tile_group, strand, center, refine_tol)
                    .map(|(m, _, _)| m)
                    .filter(|&m| valid_tes(m))
                    .unwrap_or(center);
                refined_obs.push((pos, sup, pa));
            }
            let clusters = cluster_end_obs(&refined_obs, END_AGREE_TOL);

            let agree_tol = if is_noisy_lr { 35 } else { END_AGREE_TOL };
            let mut guide_near_sup = 0.0f32;
            let mut guide_near_pa = 0.0f32;
            for &(p, sup, pa) in &clusters {
                if p.abs_diff(g_tes) <= agree_tol {
                    guide_near_sup += sup;
                    guide_near_pa += pa;
                }
            }
            let raw_near_sup: f32 = raw_obs
                .iter()
                .filter(|&&(p, _, _)| p.abs_diff(g_tes) <= agree_tol)
                .map(|&(_, s, _)| s)
                .sum();
            guide_near_sup = guide_near_sup.max(raw_near_sup);

            struct TesCand {
                pos: u32,
                sup: f32,
                pa: f32,
                pas_lo: f32,
                score: f32,
            }
            let mut ranked: Vec<TesCand> = Vec::with_capacity(clusters.len());
            for &(pos, sup, pa) in &clusters {
                if !valid_tes(pos) {
                    continue;
                }
                let pas_lo = FastaPriors::polya_hexamer_logodds(fasta, chrom_id, pos, strand);
                // Unconditional non-A-tract veto: genomic A-tracts lacking any canonical PAS
                // hexamer are internal-priming artifacts even when reads carry A-tail soft-clips.
                let veto_atract = fasta.is_some_and(|fa| {
                    has_downstream_genomic_a_tract(fa, chrom_id, pos, strand) && pas_lo <= 0.0
                });
                if veto_atract {
                    continue;
                }
                let pas_mult = if pas_lo >= 1.5 {
                    1.35
                } else if pas_lo > 0.0 {
                    1.12
                } else {
                    1.0
                };
                let score = (sup + 2.0 * pa) * pas_mult;
                ranked.push(TesCand {
                    pos,
                    sup,
                    pa,
                    pas_lo,
                    score,
                });
            }
            ranked.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.pos.abs_diff(g_tes).cmp(&b.pos.abs_diff(g_tes)))
                    .then_with(|| a.pos.cmp(&b.pos))
            });

            // B1-consistent guide protection: if empirical reads corroborate the annotated TES
            // (`>= 1.0` read within `±agree_tol`, or `>= 20%` of locus reads), keep `g_tes` on
            // the primary guide rather than overwriting an expressed isoform (for multi-exon
            // guides with a strong co-existing APA site, `promote_coexisting_utr_variants` emits
            // the proximal APA isoform alongside it).
            let _ = guide_near_pa;
            let guide_supported = guide_near_sup >= 0.20 * tot_sup || guide_near_sup >= 1.0;

            if !guide_supported {
                let g_pas_lo = if is_noisy_lr {
                    FastaPriors::polya_hexamer_logodds(fasta, chrom_id, g_tes, strand)
                } else {
                    0.0
                };
                let reaches_guide = |p: u32| -> bool {
                    match strand {
                        Strand::Minus => p <= g_tes.saturating_add(50),
                        Strand::Plus | Strand::Unstranded => p >= g_tes.saturating_sub(50),
                    }
                };
                // Ranked fallback loop: evaluate non-A-tract candidates in descending score order
                // so a proximal cluster failing `inward_cliff_ok` never aborts a valid outward shift.
                for cand in &ranked {
                    let emp_tes = cand.pos;
                    let emp_sup = cand.sup;
                    let emp_pa = cand.pa;
                    let emp_pas_lo = cand.pas_lo;
                    let dist = emp_tes.abs_diff(g_tes);
                    if dist <= END_AGREE_TOL {
                        continue;
                    }
                    let is_longer = match strand {
                        Strand::Plus => emp_tes > g_tes,
                        Strand::Minus => emp_tes < g_tes,
                        Strand::Unstranded => false,
                    };
                    let is_downstream = |p: u32| -> bool {
                        match strand {
                            Strand::Minus => p.saturating_add(END_AGREE_TOL) < emp_tes,
                            Strand::Plus | Strand::Unstranded => {
                                p > emp_tes.saturating_add(END_AGREE_TOL)
                            }
                        }
                    };
                    let (downstream_of_cl_sup, reach_guide_sup): (f32, f32) = if is_longer {
                        // Exclude the outward candidate itself so `reach_guide_sup` measures
                        // reads near `g_tes` (±50 bp) rather than self-counting `emp_tes`.
                        let other_near_g = |p: u32| -> bool {
                            p.abs_diff(g_tes) <= 50 && p.abs_diff(emp_tes) > END_AGREE_TOL
                        };
                        let cl_rg: f32 = clusters
                            .iter()
                            .filter(|&&(p, _, _)| other_near_g(p))
                            .map(|&(_, s, _)| s)
                            .sum();
                        let raw_rg: f32 = raw_obs
                            .iter()
                            .filter(|&&(p, _, _)| other_near_g(p))
                            .map(|&(_, s, _)| s)
                            .sum();
                        (0.0, cl_rg.max(raw_rg))
                    } else {
                        let cl_down: f32 = clusters
                            .iter()
                            .filter(|&&(p, _, _)| is_downstream(p))
                            .map(|&(_, s, _)| s)
                            .sum();
                        let raw_down: f32 = raw_obs
                            .iter()
                            .filter(|&&(p, _, _)| is_downstream(p))
                            .map(|&(_, s, _)| s)
                            .sum();
                        let cl_rg: f32 = clusters
                            .iter()
                            .filter(|&&(p, _, _)| is_downstream(p) && reaches_guide(p))
                            .map(|&(_, s, _)| s)
                            .sum();
                        let raw_rg: f32 = raw_obs
                            .iter()
                            .filter(|&&(p, _, _)| is_downstream(p) && reaches_guide(p))
                            .map(|&(_, s, _)| s)
                            .sum();
                        (cl_down.max(raw_down), cl_rg.max(raw_rg))
                    };

                    // Dominance- & PAS-aware multi-APA inward cliff: keep the strict cliff for
                    // PAS-less/poly(A)-less candidates, while permitting a PAS/poly(A)-anchored
                    // inward APA mode to override unexpressed `g_tes` even when a second proximal
                    // APA cluster sits strictly between `emp_tes` and `g_tes`.
                    let strict_cliff =
                        downstream_of_cl_sup <= 0.04 * tot_sup && downstream_of_cl_sup < 2.0;
                    // When `g_tes` itself has zero reads (`guide_near_sup < 1.0`), any
                    // `reach_guide_sup` comes strictly from a minor outward APA cluster past an
                    // unexpressed `g_tes` (e.g. BRIX1); allow up to 15% outward share while
                    // enforcing >=5:1 dominance, and keep the strict <8% cap whenever `g_tes`
                    // has reads.
                    let reach_g_ok = (if guide_near_sup < 1.0 {
                        reach_guide_sup <= 0.15 * tot_sup
                    } else {
                        reach_guide_sup < 0.08 * tot_sup
                    }) && (reach_guide_sup < 2.0
                        || emp_sup >= 5.0 * reach_guide_sup);
                    let has_cleavage_anchor = if !is_noisy_lr {
                        emp_pas_lo > 0.0 || emp_pa >= 1.0
                    } else {
                        emp_pas_lo > 0.0 || emp_pa >= 2.0
                    };
                    let multi_apa_cliff = reach_g_ok
                        && has_cleavage_anchor
                        && (emp_sup >= 3.0
                            || (emp_sup >= 2.0 && (emp_pas_lo >= 1.5 || emp_pa >= 1.0)));
                    let inward_cliff_ok = is_longer || strict_cliff || multi_apa_cliff;

                    let frac = emp_sup / tot_sup;
                    let sane_jump = dist <= 10_000
                        || emp_pa >= 2.0
                        || emp_sup >= 5.0
                        || (emp_pas_lo >= 1.5 && emp_sup >= 2.0);
                    let override_tes = sane_jump
                        && inward_cliff_ok
                        && if !is_noisy_lr {
                            (emp_pa >= 1.0 && emp_sup >= 1.0 && frac >= 0.30)
                                || (emp_sup >= 2.0
                                    && frac >= 0.30
                                    && (emp_pas_lo > 0.0 || emp_pa >= 1.0))
                                || (emp_sup >= 2.0 && frac >= 0.35)
                                || (is_longer && emp_sup >= 1.0 && frac >= 0.50)
                        } else {
                            let ont_nopas_guard = fasta.is_none()
                                || emp_pas_lo > 0.0
                                || emp_pa >= 2.0
                                || (g_pas_lo <= 0.0
                                    && emp_sup >= 5.0
                                    && frac >= 0.60
                                    && (is_longer || downstream_of_cl_sup < 1.0));
                            ont_nopas_guard
                                && ((emp_pa >= 2.0 && frac >= 0.25)
                                    || (emp_pas_lo >= 1.5 && emp_sup >= 2.0 && frac >= 0.25)
                                    || (emp_pas_lo > 0.0 && emp_sup >= 2.0 && frac >= 0.35)
                                    || (is_longer
                                        && emp_pas_lo >= 1.5
                                        && emp_sup >= 1.0
                                        && frac >= 0.50
                                        && reach_guide_sup < 1.0)
                                    || (is_longer
                                        && emp_pas_lo > 0.0
                                        && emp_sup >= 2.0
                                        && frac >= 0.25)
                                    || (emp_sup >= 3.0 && frac >= 0.40)
                                    || (is_longer && emp_sup >= 3.0 && frac >= 0.35))
                        };
                    if override_tes {
                        resolved_tes = emp_tes;
                        break;
                    }
                }
            }
        }
    }

    // --- 2. Resolve 5' TSS (truncation-aware & jitter-resistant) ---
    let mut resolved_tss = g_tss;
    if !tss_chains.is_empty() {
        let tot_sup: f32 = tss_chains.iter().map(|c| c.support).sum();
        if tot_sup > 0.0 {
            let cl_tol = if is_noisy_lr { 100 } else { 35 };
            let refine_tol = if is_noisy_lr { 60 } else { 20 };
            let raw_obs: Vec<(u32, f32, f32)> = tss_chains
                .iter()
                .map(|c| {
                    let pos = if strand == Strand::Minus {
                        c.end
                    } else {
                        c.start
                    };
                    (pos, c.support, 0.0)
                })
                .collect();
            let raw_clusters = cluster_end_obs(&raw_obs, cl_tol);
            let mut refined_obs: Vec<(u32, f32, f32)> = Vec::with_capacity(raw_clusters.len());
            for (center, sup, _) in raw_clusters {
                let pos = find_exact_lr_tss_mode(tile_group, strand, center, refine_tol)
                    .map(|(m, _)| m)
                    .filter(|&m| valid_tss(m))
                    .unwrap_or(center);
                refined_obs.push((pos, sup, 0.0));
            }
            let mut clusters = cluster_end_obs(&refined_obs, END_AGREE_TOL);
            // Sort 5'-most first (smallest coordinate on +, largest on -).
            clusters.sort_by(|a, b| match strand {
                Strand::Minus => b.0.cmp(&a.0),
                Strand::Plus | Strand::Unstranded => a.0.cmp(&b.0),
            });

            let mut guide_near_sup: f32 = clusters
                .iter()
                .filter(|&&(p, _, _)| p.abs_diff(g_tss) <= END_AGREE_TOL)
                .map(|&(_, s, _)| s)
                .sum();
            let raw_near_sup: f32 = raw_obs
                .iter()
                .filter(|&&(p, _, _)| p.abs_diff(g_tss) <= END_AGREE_TOL)
                .map(|&(_, s, _)| s)
                .sum();
            guide_near_sup = guide_near_sup.max(raw_near_sup);

            let is_upstream_of = |a: u32, b: u32| -> bool {
                match strand {
                    Strand::Minus => a > b.saturating_add(END_AGREE_TOL),
                    Strand::Plus | Strand::Unstranded => b > a.saturating_add(END_AGREE_TOL),
                }
            };

            // Case B1: Empirical 5' cluster extends strictly UPSTREAM (longer) than g_tss.
            // 5' RNA degradation cannot fabricate longer reads, so a well-supported upstream
            // cluster overrides a too-short / jittered guide TSS.
            let mut overridden = false;
            if guide_near_sup < 0.35 * tot_sup {
                for &(pos, sup, _) in &clusters {
                    if !valid_tss(pos) || !is_upstream_of(pos, g_tss) {
                        continue;
                    }
                    let dist = pos.abs_diff(g_tss);
                    let frac = sup / tot_sup;
                    let ok = if dist > 2000 {
                        sup >= 4.0 && frac >= 0.35
                    } else if !is_noisy_lr {
                        (sup >= 2.0 && frac >= 0.20)
                            || (tot_sup <= 2.0 && sup >= 1.0 && frac >= 0.50 && dist <= 500)
                    } else {
                        sup >= 3.0 && frac >= 0.25
                    };
                    if ok {
                        resolved_tss = pos;
                        overridden = true;
                        break;
                    }
                }
            }

            // Case B2: Downstream (shorter) override ONLY for sharp, tight TSS cliffs with
            // virtually zero reads extending upstream toward g_tss (distinguishing upstream-
            // jittered guides from 5'-truncated reads). First check the 5'-most tight cliff, then
            // fall back to a dominant-mode tight inward TSS cliff so minor upstream outliers never
            // trap a sharp dominant TSS back onto an unexpressed guide.
            if !overridden && guide_near_sup < 0.15 * tot_sup && guide_near_sup < 2.0 {
                let min_5p_sup = if is_noisy_lr { 3.0 } else { 2.0 };
                if let Some(&(pos, sup, _)) = clusters
                    .iter()
                    .find(|&&(p, s, _)| valid_tss(p) && s >= min_5p_sup)
                {
                    if pos.abs_diff(g_tss) > END_AGREE_TOL {
                        let upstream_of_cl_sup: f32 = clusters
                            .iter()
                            .filter(|&&(p, _, _)| is_upstream_of(p, pos))
                            .map(|&(_, s, _)| s)
                            .sum();
                        if upstream_of_cl_sup <= 0.05 * tot_sup {
                            let frac = sup / tot_sup;
                            let tight_15bp = {
                                let raw_1bp = sum_lr_tss_in_window(tile_group, strand, pos, 15);
                                if raw_1bp > 0.0 {
                                    raw_1bp
                                } else {
                                    raw_obs
                                        .iter()
                                        .filter(|&&(p, _, _)| p.abs_diff(pos) <= END_AGREE_TOL)
                                        .map(|&(_, s, _)| s)
                                        .sum()
                                }
                            };
                            let ok = if !is_noisy_lr {
                                sup >= 2.0 && frac >= 0.30
                            } else {
                                (sup >= 4.0 && frac >= 0.35)
                                    || (sup >= 3.0 && tight_15bp >= 3.0 && frac >= 0.25)
                            };
                            if ok {
                                resolved_tss = pos;
                                overridden = true;
                            }
                        }
                    }
                }
            }

            if !overridden {
                let tight_15bp_for = |pos: u32, cl_sup: f32| -> f32 {
                    let obs_15bp: f32 = raw_obs
                        .iter()
                        .filter(|&&(p, _, _)| p.abs_diff(pos) <= 15)
                        .map(|&(_, s, _)| s)
                        .sum();
                    let raw_1bp = sum_lr_tss_in_window(tile_group, strand, pos, 15);
                    if raw_1bp > 0.0 {
                        if raw_1bp <= cl_sup + 1e-6 {
                            raw_1bp
                        } else if obs_15bp > 0.0 {
                            obs_15bp.min(cl_sup)
                        } else {
                            raw_1bp.min(cl_sup)
                        }
                    } else {
                        obs_15bp
                    }
                };
                if let Some((dom_pos, dom_sup, _)) = clusters
                    .iter()
                    .copied()
                    .filter(|&(p, _, _)| valid_tss(p))
                    .max_by(|a, b| {
                        a.1.total_cmp(&b.1)
                            .then_with(|| {
                                tight_15bp_for(a.0, a.1).total_cmp(&tight_15bp_for(b.0, b.1))
                            })
                            .then_with(|| match strand {
                                Strand::Minus => a.0.cmp(&b.0),
                                Strand::Plus | Strand::Unstranded => b.0.cmp(&a.0),
                            })
                    })
                {
                    let dom_dist = dom_pos.abs_diff(g_tss);
                    let dom_guide_ok = guide_near_sup < 0.15 * tot_sup
                        && (guide_near_sup < 1.0
                            || (!g.introns.is_empty()
                                && guide_near_sup < 0.05 * tot_sup
                                && dom_sup >= 10.0 * guide_near_sup));
                    if dom_dist > END_AGREE_TOL && !is_upstream_of(dom_pos, g_tss) && dom_guide_ok {
                        let cl_up: f32 = clusters
                            .iter()
                            .filter(|&&(p, _, _)| is_upstream_of(p, dom_pos))
                            .map(|&(_, s, _)| s)
                            .sum();
                        let raw_up: f32 = raw_obs
                            .iter()
                            .filter(|&&(p, _, _)| is_upstream_of(p, dom_pos))
                            .map(|&(_, s, _)| s)
                            .sum();
                        let upstream_of_dom = cl_up.max(raw_up);
                        let tight_15bp = tight_15bp_for(dom_pos, dom_sup);
                        let dom_frac = dom_sup / tot_sup;
                        let ok = if !is_noisy_lr {
                            tight_15bp >= (0.50 * dom_sup).max(3.0)
                                && upstream_of_dom <= 0.15 * tot_sup
                                && ((dom_sup >= 3.0 && dom_frac >= 0.55)
                                    || (dom_sup >= 5.0 && dom_frac >= 0.45))
                        } else {
                            guide_near_sup < 1.0
                                && upstream_of_dom <= 0.10 * tot_sup
                                && dom_sup >= 5.0
                                && dom_frac >= 0.45
                                && tight_15bp >= (0.50 * dom_sup).max(4.0)
                        };
                        if ok {
                            resolved_tss = dom_pos;
                        }
                    }
                }
            }
        }
    }

    let (resolved_start, resolved_end) = match strand {
        Strand::Minus => (resolved_tes, resolved_tss),
        Strand::Plus | Strand::Unstranded => (resolved_tss, resolved_tes),
    };

    let mut out = g.clone();
    if !out.exons.is_empty() && resolved_start < resolved_end {
        let mut new_exons = out.exons.clone();
        new_exons[0].0 = resolved_start;
        new_exons.last_mut().unwrap().1 = resolved_end;
        let valid = new_exons.iter().all(|&(es, ee)| es < ee)
            && new_exons.windows(2).all(|w| w[0].1 < w[1].0);
        if valid {
            out.start = resolved_start;
            out.end = resolved_end;
            out.exons = new_exons;
        }
    }
    out
}

/// Selects ONLY genuinely expressed `-G` guides supported by long reads in this locus (zero
/// unexpressed decoy leakage) and resolves jitter-resistant TSS/TES endpoints:
/// - **Tier 1 (Exact Multi-Exon FSM):** exact intron chain match (`support >= 1.0`), deduplicating
///   GENCODE UTR-variants to the closest guide per well-supported empirical `(TSS, TES)` cluster.
/// - **Tier 2A (Stitched Full-Intron-Span Rescue):** rescues long multi-intron guides (`>= 2`
///   introns) with 100% intron coverage by compatible subchains AND `>= 1` unexplained subchain
///   (blocking shared-intron decoys!).
/// - **Tier 3 (Single-Exon Guides):** admits mono-exonic guides backed by overlapping unspliced
///   reads with an anti-fragment guard inside expressed spliced exons.
#[allow(clippy::too_many_arguments)]
fn select_and_resolve_expressed_lr_guides(
    locus_guides: &[&GuideTranscript],
    chains: &[LongReadChain],
    is_5p_truncated: &[bool],
    strand: Strand,
    is_noisy_lr: bool,
    tile_group: &TileGroup,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Vec<GuideTranscript> {
    if locus_guides.is_empty() || chains.is_empty() || strand == Strand::Unstranded {
        return Vec::new();
    }

    let mut admitted: Vec<GuideTranscript> = Vec::new();
    let mut admitted_ids: BTreeSet<&str> = BTreeSet::new();

    // --- Tier 1: Exact Multi-Exon FSM ---
    let mut me_by_introns: BTreeMap<&[(u32, u32)], Vec<&GuideTranscript>> = BTreeMap::new();
    let mut se_candidates: Vec<&GuideTranscript> = Vec::new();
    for &g in locus_guides {
        if g.introns.is_empty() {
            if g.exons.len() == 1 {
                se_candidates.push(g);
            }
        } else {
            me_by_introns
                .entry(g.introns.as_slice())
                .or_default()
                .push(g);
        }
    }

    // Index chains by exact intron slice for O(1) lookup per guide intron chain.
    let mut chains_by_introns: BTreeMap<&[(u32, u32)], Vec<usize>> = BTreeMap::new();
    for (ci, c) in chains.iter().enumerate() {
        if !c.introns.is_empty() {
            chains_by_introns
                .entry(c.introns.as_slice())
                .or_default()
                .push(ci);
        }
    }

    let mut tier1_guides: Vec<&GuideTranscript> = Vec::new();
    struct Tier1IcGroup<'a> {
        g_introns: &'a [(u32, u32)],
        ic_chain_idxs: Vec<usize>,
        selected: Vec<(&'a GuideTranscript, f32, Vec<usize>)>,
    }
    let mut tier1_ic_groups: Vec<Tier1IcGroup<'_>> = Vec::new();
    let mut last_intron_tes_span: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
    let subchain_tol: u32 = if is_noisy_lr { 25 } else { 15 };
    // Precompute total observed support per distinct intron chain for the anti-decoy subchain check.
    let chain_sup_by_introns: Vec<(&[(u32, u32)], f32)> = chains_by_introns
        .iter()
        .map(|(&intr, idxs)| {
            let s: f32 = idxs
                .iter()
                .filter(|&&ci| !chains[ci].is_internal_priming_suspect)
                .map(|&ci| chains[ci].support)
                .sum();
            (intr, s)
        })
        .collect();

    for (g_introns, mut grp) in me_by_introns {
        let Some(c_idxs) = chains_by_introns.get(g_introns) else {
            continue;
        };
        let fsm_sup: f32 = c_idxs.iter().map(|&ci| chains[ci].support).sum();
        if fsm_sup < 1.0 {
            continue;
        }
        // Anti-decoy subchain guard: if `g_introns` is a strict contiguous sub-chain of a much
        // stronger observed full-length chain AND EVERY read matching `g_introns` is flagged
        // 5'-truncated or internal-primed, reject the truncated fragment from activating a
        // dormant/decoy sub-chain guide.
        let non_trunc_fsm_sup: f32 = c_idxs
            .iter()
            .filter(|&&ci| !is_5p_truncated[ci] && !chains[ci].is_internal_priming_suspect)
            .map(|&ci| chains[ci].support)
            .sum();
        if non_trunc_fsm_sup < 1.0 {
            let m = g_introns.len();
            let min_par = if is_noisy_lr { 15.0 } else { 25.0 };
            let max_rel = if is_noisy_lr { 0.25 } else { 0.15 };
            let max_par_sup = chain_sup_by_introns
                .iter()
                .filter(|&&(p_intr, p_sup)| {
                    p_intr.len() > m
                        && p_sup >= min_par
                        && (0..=(p_intr.len() - m)).any(|k| p_intr[k..(k + m)] == g_introns[..])
                })
                .map(|&(_, p_sup)| p_sup)
                .fold(0.0f32, f32::max);
            if max_par_sup >= min_par && fsm_sup < max_rel * max_par_sup {
                continue;
            }
        }
        grp.sort_by(|a, b| a.reference_id.cmp(&b.reference_id));

        // Group FSM chains into distinct empirical (TSS, TES) clusters (>150 bp apart).
        let mut ord: Vec<usize> = c_idxs.clone();
        ord.sort_by(|&a, &b| {
            chains[b]
                .support
                .total_cmp(&chains[a].support)
                .then_with(|| chains[a].start.cmp(&chains[b].start))
                .then_with(|| chains[a].end.cmp(&chains[b].end))
        });

        struct EndCluster {
            rep_start: u32,
            rep_end: u32,
            sup: f32,
            has_full: bool,
            members: Vec<usize>,
        }
        let mut end_clusters: Vec<EndCluster> = Vec::new();
        for ci in ord {
            let c = &chains[ci];
            let full = !is_5p_truncated[ci] && !c.is_internal_priming_suspect;
            if let Some(cl) = end_clusters.iter_mut().find(|cl| {
                c.start.abs_diff(cl.rep_start) <= 150 && c.end.abs_diff(cl.rep_end) <= 150
            }) {
                cl.sup += c.support;
                cl.has_full |= full;
                cl.members.push(ci);
            } else {
                end_clusters.push(EndCluster {
                    rep_start: c.start,
                    rep_end: c.end,
                    sup: c.support,
                    has_full: full,
                    members: vec![ci],
                });
            }
        }
        end_clusters.sort_by(|a, b| {
            b.sup
                .total_cmp(&a.sup)
                .then_with(|| a.rep_start.cmp(&b.rep_start))
                .then_with(|| a.rep_end.cmp(&b.rep_end))
        });

        // Keep primary cluster plus any secondary distinct-UTR cluster with >=2 reads and >=8%
        // share on multi-guide GENCODE ICs (aligned with the 0.08 distal-guide boundary; >=15%
        // otherwise). On noisy ONT, suppress pure 5'-downstream degradation clusters from
        // activating a second 5'-truncated guide unless strongly supported (>=4 reads, >=15%).
        let sec_min_frac = if grp.len() >= 2 { 0.08 } else { 0.15 };
        let mut kept_clusters: Vec<EndCluster> = Vec::new();
        let pri_rep = end_clusters
            .first()
            .map(|c| (c.rep_start, c.rep_end))
            .unwrap_or((0, 0));
        let (pri_rep_tss, pri_rep_tes) = match strand {
            Strand::Minus => (pri_rep.1, pri_rep.0),
            Strand::Plus | Strand::Unstranded => (pri_rep.0, pri_rep.1),
        };
        for (idx, cl) in end_clusters.into_iter().enumerate() {
            let (cl_tss, cl_tes) = match strand {
                Strand::Minus => (cl.rep_end, cl.rep_start),
                Strand::Plus | Strand::Unstranded => (cl.rep_start, cl.rep_end),
            };
            let ont_inward_tss_only = is_noisy_lr
                && cl_tes.abs_diff(pri_rep_tes) <= 100
                && match strand {
                    Strand::Minus => cl_tss.saturating_add(100) < pri_rep_tss,
                    Strand::Plus | Strand::Unstranded => cl_tss > pri_rep_tss.saturating_add(100),
                };
            let keep_sec = cl.has_full
                && if ont_inward_tss_only {
                    cl.sup >= 4.0 && cl.sup >= 0.15 * fsm_sup
                } else {
                    cl.sup >= 2.0 && cl.sup >= sec_min_frac * fsm_sup
                };
            if idx == 0 || keep_sec {
                kept_clusters.push(cl);
            } else if let Some(first) = kept_clusters.first_mut() {
                first.sup += cl.sup;
                first.members.extend(cl.members);
            }
        }

        let tes_intron = match strand {
            Strand::Minus => g_introns.first(),
            Strand::Plus | Strand::Unstranded => g_introns.last(),
        };

        // Map each kept empirical cluster (in descending support order) to an annotated guide in
        // `grp`. On multi-guide GENCODE ICs (`grp.len() >= 2`), assign distinct well-supported
        // clusters to distinct matching annotated guides ONLY when BOTH TSS and TES match within
        // `±150 bp` (preventing a secondary APA cluster from resurrecting a 0-read decoy guide
        // sharing only one end); non-matching clusters pool onto `best_idx` and flow cleanly into
        // `promote_coexisting_utr_variants` with `reference_id = ""`.
        let mut by_guide: BTreeMap<usize, (f32, Vec<usize>)> = BTreeMap::new();
        for cl in kept_clusters {
            let mut best_idx = grp
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = a.start.abs_diff(cl.rep_start) + a.end.abs_diff(cl.rep_end);
                    let db = b.start.abs_diff(cl.rep_start) + b.end.abs_diff(cl.rep_end);
                    da.cmp(&db)
                        .then_with(|| a.reference_id.cmp(&b.reference_id))
                })
                .map(|(gi, _)| gi)
                .unwrap_or(0);
            if grp.len() >= 2 && by_guide.contains_key(&best_idx) {
                if let Some((alt_idx, _)) = grp
                    .iter()
                    .enumerate()
                    .filter(|(gi, g)| {
                        !by_guide.contains_key(gi)
                            && g.start.abs_diff(cl.rep_start) <= 150
                            && g.end.abs_diff(cl.rep_end) <= 150
                    })
                    .min_by(|(_, a), (_, b)| {
                        let da = a.start.abs_diff(cl.rep_start) + a.end.abs_diff(cl.rep_end);
                        let db = b.start.abs_diff(cl.rep_start) + b.end.abs_diff(cl.rep_end);
                        da.cmp(&db)
                            .then_with(|| a.reference_id.cmp(&b.reference_id))
                    })
                {
                    best_idx = alt_idx;
                }
            }
            let entry = by_guide.entry(best_idx).or_insert((0.0, Vec::new()));
            entry.0 += cl.sup;
            entry.1.extend(cl.members);
        }

        let mut selected: Vec<(&GuideTranscript, f32, Vec<usize>)> = Vec::new();
        for (best_idx, (cl_sup, cl_members)) in by_guide {
            let best_g = grp[best_idx];
            if !admitted_ids.insert(best_g.reference_id.as_str()) {
                continue;
            }
            tier1_guides.push(best_g);
            if let Some(&li) = tes_intron {
                let g_tes = match strand {
                    Strand::Minus => best_g.start,
                    Strand::Plus | Strand::Unstranded => best_g.end,
                };
                last_intron_tes_span
                    .entry(li)
                    .and_modify(|(mn, mx)| {
                        *mn = (*mn).min(g_tes);
                        *mx = (*mx).max(g_tes);
                    })
                    .or_insert((g_tes, g_tes));
            }
            selected.push((best_g, cl_sup, cl_members));
        }
        if !selected.is_empty() {
            tier1_ic_groups.push(Tier1IcGroup {
                g_introns,
                ic_chain_idxs: c_idxs.clone(),
                selected,
            });
        }
    }

    for ic_grp in tier1_ic_groups {
        let tes_intron = match strand {
            Strand::Minus => ic_grp.g_introns.first(),
            Strand::Plus | Strand::Unstranded => ic_grp.g_introns.last(),
        };
        // Pool compatible 5'-truncated 3'-suffix chains whenever ALL Tier-1 FSM guides sharing
        // `tes_intron` agree on annotated `g_tes` within ±35 bp (recovering 3'-suffix evidence on
        // alternative-5'-spliced genes without cross-contaminating distinct 3' UTRs).
        let unambiguous_last_intron_tes = tes_intron
            .and_then(|li| last_intron_tes_span.get(li))
            .is_some_and(|&(mn, mx)| mx.saturating_sub(mn) <= 35);

        let mut ic_primaries: Vec<(GuideTranscript, &GuideTranscript, f32)> =
            Vec::with_capacity(ic_grp.selected.len());
        for (best_g, cl_sup, cl_members) in ic_grp.selected {
            let tss_refs: Vec<&LongReadChain> = cl_members.iter().map(|&ci| &chains[ci]).collect();
            let mut tes_refs: Vec<&LongReadChain> = tss_refs.clone();
            if unambiguous_last_intron_tes && (cl_sup < 2.0 || is_noisy_lr) {
                for c in chains {
                    if c.introns.len() < best_g.introns.len() {
                        if let Some(k) =
                            chain_is_compatible_subchain_of_guide(c, best_g, subchain_tol)
                        {
                            let is_3p_suffix = match strand {
                                Strand::Minus => k == 0,
                                Strand::Plus | Strand::Unstranded => {
                                    k + c.introns.len() == best_g.introns.len()
                                }
                            };
                            if is_3p_suffix {
                                tes_refs.push(c);
                            }
                        }
                    }
                }
            }
            let resolved = resolve_guide_endpoints_jitter_resistant(
                best_g,
                &tss_refs,
                &tes_refs,
                strand,
                is_noisy_lr,
                tile_group,
                fasta,
                chrom_id,
            );
            ic_primaries.push((resolved, best_g, cl_sup));
        }

        // Promote well-supported co-existing 3' APA / 5' Alt-TSS variants for this Tier-1 FSM
        // multi-exon IC (capped at MAX_UTR_VARIANTS_PER_IC = 3 with single-owner `reference_id`).
        let ic_chains: Vec<&LongReadChain> =
            ic_grp.ic_chain_idxs.iter().map(|&ci| &chains[ci]).collect();
        let ic_variants = promote_coexisting_utr_variants(
            ic_primaries,
            &ic_chains,
            strand,
            is_noisy_lr,
            tile_group,
            fasta,
            chrom_id,
        );
        admitted.extend(ic_variants);
    }

    // --- Tier 2A: Stitched Full-Intron-Span Rescue (anti-decoy unexplained-subchain gated) ---
    let mut explained = vec![false; chains.len()];
    for (ci, c) in chains.iter().enumerate() {
        if c.introns.is_empty() {
            continue;
        }
        if tier1_guides
            .iter()
            .any(|g| chain_is_compatible_subchain_of_guide(c, g, subchain_tol).is_some())
        {
            explained[ci] = true;
        }
    }

    // Mark unexplained sub-chains that are strict contiguous subchains of a stronger observed
    // non-guide novel chain:
    // - `covered_by_strong_novel` (for Tier 2A, where 100% of introns are covered): only suppress
    //   when an overwhelmingly stronger novel parent (`>= 10` reads and `>= 4x` support) explains
    //   the truncated fragment, blocking recombinant/dormant decoys without hurting long GENCODE
    //   guides in complex/multi-sample loci.
    // - `covered_by_novel` (for Tier 2B partial-ISM rescue): suppress whenever any stronger novel
    //   chain (`>= 2` reads and `>= c.support`) strictly contains the fragment.
    let mut covered_by_strong_novel = vec![false; chains.len()];
    let mut covered_by_novel = vec![false; chains.len()];
    let chain_compat_any_guide: Vec<bool> = chains
        .iter()
        .map(|c| {
            !c.introns.is_empty()
                && locus_guides
                    .iter()
                    .any(|g| chain_is_compatible_subchain_of_guide(c, g, subchain_tol).is_some())
        })
        .collect();
    for (ci, c) in chains.iter().enumerate() {
        if explained[ci] || c.introns.is_empty() {
            continue;
        }
        let m = c.introns.len();
        for (cj, c2) in chains.iter().enumerate() {
            if ci == cj
                || explained[cj]
                || chain_compat_any_guide[cj]
                || c2.introns.len() <= m
                || c2.support < 2.0
                || c2.support < c.support
            {
                continue;
            }
            if (0..=(c2.introns.len() - m)).any(|k| c2.introns[k..(k + m)] == c.introns[..]) {
                covered_by_novel[ci] = true;
                if c2.support >= 10.0 && c2.support >= 4.0 * c.support {
                    covered_by_strong_novel[ci] = true;
                    break;
                }
            }
        }
    }
    let locus_tot_sup: f32 = chains
        .iter()
        .filter(|c| !c.introns.is_empty())
        .map(|c| c.support)
        .sum();

    struct Tier2Cand<'a> {
        g: &'a GuideTranscript,
        unexp_sup: f32,
        tot_sup: f32,
        cov_cnt: usize,
        cov_frac: f32,
        compat: Vec<(usize, usize)>, // (chain_idx, start_intron_k)
    }
    let mut tier2_cands: Vec<Tier2Cand<'_>> = Vec::new();
    for &g in locus_guides {
        if g.introns.len() < 2 || admitted_ids.contains(g.reference_id.as_str()) {
            continue;
        }
        let n_int = g.introns.len();
        let mut cov_int = vec![false; n_int];
        let mut unexp_cov_int = vec![false; n_int];
        let mut compat: Vec<(usize, usize)> = Vec::new();
        let mut unexp_sup = 0.0f32;
        let mut tot_sup = 0.0f32;
        for (ci, c) in chains.iter().enumerate() {
            if let Some(k) = chain_is_compatible_subchain_of_guide(c, g, subchain_tol) {
                for slot in &mut cov_int[k..(k + c.introns.len())] {
                    *slot = true;
                }
                compat.push((ci, k));
                tot_sup += c.support;
                if !explained[ci] && !covered_by_strong_novel[ci] {
                    unexp_sup += c.support;
                    for slot in &mut unexp_cov_int[k..(k + c.introns.len())] {
                        *slot = true;
                    }
                }
            }
        }
        let unexp_cov_cnt = unexp_cov_int.iter().filter(|&&b| b).count();
        let is_multi_sample = tile_group.long_read_samples.len() > 1;
        let qual_2a = unexp_sup >= 1.0
            && cov_int.iter().all(|&b| b)
            && (is_multi_sample
                || locus_tot_sup < 80.0
                || (unexp_sup >= 2.0 && unexp_cov_cnt >= 2));
        if qual_2a {
            tier2_cands.push(Tier2Cand {
                g,
                unexp_sup,
                tot_sup,
                cov_cnt: n_int,
                cov_frac: 1.0,
                compat,
            });
        }
    }
    tier2_cands.sort_by(|a, b| {
        b.unexp_sup
            .total_cmp(&a.unexp_sup)
            .then_with(|| b.g.introns.len().cmp(&a.g.introns.len()))
            .then_with(|| b.tot_sup.total_cmp(&a.tot_sup))
            .then_with(|| a.g.reference_id.cmp(&b.g.reference_id))
    });
    for cand in tier2_cands {
        if !cand
            .compat
            .iter()
            .any(|&(ci, _)| !explained[ci] && !covered_by_strong_novel[ci])
        {
            continue;
        }
        if !admitted_ids.insert(cand.g.reference_id.as_str()) {
            continue;
        }
        for &(ci, _) in &cand.compat {
            explained[ci] = true;
        }
        let n_int = cand.g.introns.len();
        let (tss_refs, tes_refs): (Vec<&LongReadChain>, Vec<&LongReadChain>) = match strand {
            Strand::Minus => (
                cand.compat
                    .iter()
                    .filter(|&&(ci, k)| k + chains[ci].introns.len() == n_int)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
                cand.compat
                    .iter()
                    .filter(|&&(_, k)| k == 0)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
            ),
            Strand::Plus | Strand::Unstranded => (
                cand.compat
                    .iter()
                    .filter(|&&(_, k)| k == 0)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
                cand.compat
                    .iter()
                    .filter(|&&(ci, k)| k + chains[ci].introns.len() == n_int)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
            ),
        };
        admitted.push(resolve_guide_endpoints_jitter_resistant(
            cand.g,
            &tss_refs,
            &tes_refs,
            strand,
            is_noisy_lr,
            tile_group,
            fasta,
            chrom_id,
        ));
    }

    // --- Tier 2B: Anti-Decoy Maximal Unexplained Partial-ISM Rescue ---
    // Rescues genuine long multi-exon guides whose only reads are 5'-truncated (e.g. 3'-suffix
    // ONT/shallow-PacBio reads covering part of the intron chain), converting truncated ISM FPs
    // into TPs while blocking decoy leakage by excluding subchains of observed novel isoforms.
    let mut tier2b_cands: Vec<Tier2Cand<'_>> = Vec::new();
    for &g in locus_guides {
        if g.introns.len() < 2 || admitted_ids.contains(g.reference_id.as_str()) {
            continue;
        }
        let n_int = g.introns.len();
        let mut cov_int = vec![false; n_int];
        let mut compat: Vec<(usize, usize)> = Vec::new();
        let mut unexp_sup = 0.0f32;
        let mut tot_sup = 0.0f32;
        let mut has_3p_unexp = false;
        for (ci, c) in chains.iter().enumerate() {
            if let Some(k) = chain_is_compatible_subchain_of_guide(c, g, subchain_tol) {
                if !explained[ci] && !covered_by_novel[ci] {
                    for slot in &mut cov_int[k..(k + c.introns.len())] {
                        *slot = true;
                    }
                    let is_3p = match strand {
                        Strand::Minus => k == 0,
                        Strand::Plus | Strand::Unstranded => k + c.introns.len() == n_int,
                    };
                    if is_3p {
                        has_3p_unexp = true;
                    }
                    unexp_sup += c.support;
                    compat.push((ci, k));
                }
                tot_sup += c.support;
            }
        }
        let cov_cnt = cov_int.iter().filter(|&&b| b).count();
        let cov_frac = (cov_cnt as f32) / (n_int as f32);
        // Require empirical 3'-most intron evidence (`has_3p_unexp`) so TES stays empirically
        // anchored (`TES ±50 >= 84%+`), or multi-read >=50% internal intron span. Shallow loci
        // (`locus_tot_sup < 80`) admit 1-read 3'-suffix partial-ISM guides, while deep loci require
        // >=2 unexplained reads or >=40% intron span to block 1-read fragment decoys.
        let qual = unexp_sup >= 1.0
            && ((has_3p_unexp
                && ((cov_cnt >= 2
                    && (unexp_sup >= 2.0 || cov_frac >= 0.40 || locus_tot_sup < 80.0))
                    || (cov_cnt * 2 >= n_int && (unexp_sup >= 2.0 || locus_tot_sup < 80.0))))
                || (!has_3p_unexp && cov_cnt >= 2 && cov_frac >= 0.50 && unexp_sup >= 2.0));
        if qual {
            tier2b_cands.push(Tier2Cand {
                g,
                unexp_sup,
                tot_sup,
                cov_cnt,
                cov_frac,
                compat,
            });
        }
    }
    tier2b_cands.sort_by(|a, b| {
        b.unexp_sup
            .total_cmp(&a.unexp_sup)
            .then_with(|| b.cov_frac.total_cmp(&a.cov_frac))
            .then_with(|| b.cov_cnt.cmp(&a.cov_cnt))
            .then_with(|| b.tot_sup.total_cmp(&a.tot_sup))
            .then_with(|| a.g.reference_id.cmp(&b.g.reference_id))
    });
    for cand in tier2b_cands {
        if !cand
            .compat
            .iter()
            .any(|&(ci, _)| !explained[ci] && !covered_by_novel[ci])
        {
            continue;
        }
        if !admitted_ids.insert(cand.g.reference_id.as_str()) {
            continue;
        }
        for &(ci, _) in &cand.compat {
            explained[ci] = true;
        }
        let n_int = cand.g.introns.len();
        let (tss_refs, tes_refs): (Vec<&LongReadChain>, Vec<&LongReadChain>) = match strand {
            Strand::Minus => (
                cand.compat
                    .iter()
                    .filter(|&&(ci, k)| k + chains[ci].introns.len() == n_int)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
                cand.compat
                    .iter()
                    .filter(|&&(_, k)| k == 0)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
            ),
            Strand::Plus | Strand::Unstranded => (
                cand.compat
                    .iter()
                    .filter(|&&(_, k)| k == 0)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
                cand.compat
                    .iter()
                    .filter(|&&(ci, k)| k + chains[ci].introns.len() == n_int)
                    .map(|&(ci, _)| &chains[ci])
                    .collect(),
            ),
        };
        admitted.push(resolve_guide_endpoints_jitter_resistant(
            cand.g,
            &tss_refs,
            &tes_refs,
            strand,
            is_noisy_lr,
            tile_group,
            fasta,
            chrom_id,
        ));
    }

    // --- Tier 3: Single-Exon Guides ---
    let se_chains: Vec<&LongReadChain> = chains
        .iter()
        .filter(|c| c.introns.is_empty() && !c.is_internal_priming_suspect && c.support >= 1.0)
        .collect();
    if !se_candidates.is_empty() && !se_chains.is_empty() {
        let has_spliced = chains.iter().any(|c| !c.introns.is_empty());
        let mut spliced_exons: Vec<(u32, u32)> = Vec::new();
        if has_spliced {
            for c in chains {
                if !c.introns.is_empty() {
                    spliced_exons.extend(chain_exons(c));
                }
            }
        }
        struct SeCand<'a> {
            g: &'a GuideTranscript,
            max_cov_frac: f32,
            se_sup: f32,
            end_dist: u32,
            ov_chains: Vec<&'a LongReadChain>,
        }
        let mut qual_se: Vec<SeCand<'_>> = Vec::new();
        for g in se_candidates {
            let glen = g.end.saturating_sub(g.start).max(1);
            let mut ov_chains: Vec<&LongReadChain> = Vec::new();
            let mut se_sup = 0.0f32;
            let mut se_pa = 0.0f32;
            let mut max_cov_frac = 0.0f32;
            let mut best_dist = u32::MAX;
            for &c in &se_chains {
                let clen = c.end.saturating_sub(c.start).max(1);
                let ov = c.end.min(g.end).saturating_sub(c.start.max(g.start));
                if ov.saturating_mul(2) >= clen && (ov.saturating_mul(4) >= glen || ov >= 100) {
                    ov_chains.push(c);
                    se_sup += c.support;
                    se_pa += c.polya_support;
                    max_cov_frac = max_cov_frac.max((ov as f32) / (glen as f32));
                    let d = c.start.abs_diff(g.start) + c.end.abs_diff(g.end);
                    best_dist = best_dist.min(d);
                }
            }
            if ov_chains.is_empty() {
                continue;
            }
            let inside_spliced_exon = has_spliced
                && spliced_exons.iter().any(|&(es, ee)| {
                    es <= g.start.saturating_add(25) && g.end <= ee.saturating_add(25)
                });
            let ok = if inside_spliced_exon {
                (se_sup >= 3.0 && max_cov_frac >= 0.60) || (se_pa >= 1.0 && max_cov_frac >= 0.45)
            } else {
                se_sup >= 1.0 && max_cov_frac >= 0.30
            };
            if ok {
                qual_se.push(SeCand {
                    g,
                    max_cov_frac,
                    se_sup,
                    end_dist: best_dist,
                    ov_chains,
                });
            }
        }
        qual_se.sort_by(|a, b| {
            b.max_cov_frac
                .total_cmp(&a.max_cov_frac)
                .then_with(|| b.se_sup.total_cmp(&a.se_sup))
                .then_with(|| a.end_dist.cmp(&b.end_dist))
                .then_with(|| a.g.reference_id.cmp(&b.g.reference_id))
        });
        let mut kept_se_spans: Vec<(u32, u32)> = Vec::new();
        for cand in qual_se {
            let glen = cand.g.end.saturating_sub(cand.g.start).max(1);
            let dup = kept_se_spans.iter().any(|&(ks, ke)| {
                let klen = ke.saturating_sub(ks).max(1);
                let ov = cand.g.end.min(ke).saturating_sub(cand.g.start.max(ks));
                ov.saturating_mul(2) >= glen.min(klen)
            });
            if dup || !admitted_ids.insert(cand.g.reference_id.as_str()) {
                continue;
            }
            kept_se_spans.push((cand.g.start, cand.g.end));
            admitted.push(resolve_guide_endpoints_jitter_resistant(
                cand.g,
                &cand.ov_chains,
                &cand.ov_chains,
                strand,
                is_noisy_lr,
                tile_group,
                fasta,
                chrom_id,
            ));
        }
    }

    // Deduplicate by exact resolved exon list so map_guide_to_edges never seeds duplicate paths,
    // prioritizing non-empty annotated `reference_id` ahead of promoted `""` siblings.
    dedup_admitted_guides_by_exons(&mut admitted);
    admitted
}

/// Deterministically sorts and deduplicates admitted guides by exact `exons`, ensuring an
/// annotated non-empty `reference_id` always takes precedence over a promoted `""` sibling.
fn dedup_admitted_guides_by_exons(admitted: &mut Vec<GuideTranscript>) {
    admitted.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.introns.cmp(&b.introns))
            .then_with(|| a.reference_id.is_empty().cmp(&b.reference_id.is_empty()))
            .then_with(|| a.reference_id.cmp(&b.reference_id))
    });
    let mut seen_exons: BTreeSet<Vec<(u32, u32)>> = BTreeSet::new();
    admitted.retain(|g| seen_exons.insert(g.exons.clone()));
}

/// Promotes genuine co-existing 3' APA and 5' Alt-TSS UTR variants for a Tier-1 FSM multi-exon
/// guide intron chain in pure `--long -G` mode:
/// - Applies unconditional non-A-tract veto, PAS/poly(A)-calibrated PB and ONT cleavage gates,
///   shared `0.08` annotated-guide boundary, tight peak-sharpness & bimodal-valley anti-truncation
///   guards for 5' Alt-TSS, and 2D TSS-TES pairing with zero phantom cross-pairs.
/// - Caps variants per IC at `MAX_UTR_VARIANTS_PER_IC = 3`, deduplicates by exact `exons`, and
///   assigns each original annotated `reference_id` to the single closest variant (promoted
///   novel-UTR siblings carry `reference_id = ""` and inherit `ref_gene_name`).
#[allow(clippy::too_many_arguments)]
fn promote_coexisting_utr_variants(
    mut ic_primaries: Vec<(GuideTranscript, &GuideTranscript, f32)>,
    ic_chains: &[&LongReadChain],
    strand: Strand,
    is_noisy_lr: bool,
    tile_group: &TileGroup,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Vec<GuideTranscript> {
    const MAX_UTR_VARIANTS_PER_IC: usize = 3;
    const END_MERGE_TOL: u32 = 25;

    if ic_primaries.is_empty() || ic_chains.is_empty() || strand == Strand::Unstranded {
        return ic_primaries.into_iter().map(|(g, _, _)| g).collect();
    }

    // Order primaries descending by assigned cluster support so `ic_primaries[0]` is the dominant
    // anchor for separation, inward/outward orientation, and fallback pairing.
    ic_primaries.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.1.reference_id.cmp(&b.1.reference_id))
    });

    // Deduplicate primary resolved guides by exact exons while preserving original guide metadata.
    let orig_guides: Vec<&GuideTranscript> = ic_primaries.iter().map(|(_, og, _)| *og).collect();
    let mut variants: Vec<GuideTranscript> = Vec::with_capacity(MAX_UTR_VARIANTS_PER_IC);
    for (g, _, _) in &ic_primaries {
        if !variants.iter().any(|v| v.exons == g.exons) {
            variants.push(g.clone());
        }
    }
    if variants.is_empty()
        || variants[0].introns.is_empty()
        || variants.len() >= MAX_UTR_VARIANTS_PER_IC
    {
        assign_single_owner_reference_ids(&mut variants, &orig_guides);
        return variants;
    }

    let pri = variants[0].clone();
    let (fd, la) = (
        pri.introns.first().unwrap().0,
        pri.introns.last().unwrap().1,
    );
    let (pri_tss, pri_tes) = match strand {
        Strand::Minus => (pri.end, pri.start),
        Strand::Plus | Strand::Unstranded => (pri.start, pri.end),
    };

    let valid_tes = |pos: u32| -> bool {
        match strand {
            Strand::Minus => pos < fd,
            Strand::Plus | Strand::Unstranded => pos > la,
        }
    };
    let valid_tss = |pos: u32| -> bool {
        match strand {
            Strand::Minus => pos > la,
            Strand::Plus | Strand::Unstranded => pos < fd,
        }
    };
    let build_variant = |tss: u32, tes: u32| -> Option<GuideTranscript> {
        let (s, e) = match strand {
            Strand::Minus => (tes, tss),
            Strand::Plus | Strand::Unstranded => (tss, tes),
        };
        if s >= e || pri.exons.is_empty() {
            return None;
        }
        let mut ex = pri.exons.clone();
        ex[0].0 = s;
        ex.last_mut().unwrap().1 = e;
        if !(ex.iter().all(|&(es, ee)| es < ee) && ex.windows(2).all(|w| w[0].1 < w[1].0)) {
            return None;
        }
        let mut out = pri.clone();
        out.start = s;
        out.end = e;
        out.exons = ex;
        out.reference_id = String::new();
        Some(out)
    };

    let n_lr_samples = tile_group.long_read_samples.len().max(1) as f32;
    let sample_scale = n_lr_samples.sqrt();
    let min_apa_sep: u32 = if is_noisy_lr { 200 } else { 150 };
    let min_alt_tss_sep: u32 = if is_noisy_lr { 200 } else { 150 };

    // Shared helper to check whether a 5' TSS cluster passes strict peak-sharpness & anti-RT-
    // truncation gates relative to `pri_tss` (used for both standalone Alt-TSS and 2D APA pairing).
    let raw_tss_obs: Vec<(u32, f32, f32)> = ic_chains
        .iter()
        .filter(|c| c.support > 0.0)
        .map(|c| {
            let pos = if strand == Strand::Minus {
                c.end
            } else {
                c.start
            };
            (pos, c.support, 0.0)
        })
        .collect();
    let tot_tss_sup: f32 = raw_tss_obs.iter().map(|&(_, s, _)| s).sum();

    let tight_tss_for = |obs: &[(u32, f32, f32)], pos: u32, cl_sup: f32, win: u32| -> f32 {
        let obs_w: f32 = obs
            .iter()
            .filter(|&&(p, _, _)| p.abs_diff(pos) <= win)
            .map(|&(_, s, _)| s)
            .sum();
        let raw_1bp = sum_lr_tss_in_window(tile_group, strand, pos, win);
        if raw_1bp > 0.0 {
            if raw_1bp <= cl_sup + 1e-6 {
                raw_1bp
            } else if obs_w > 0.0 {
                obs_w.min(cl_sup)
            } else {
                raw_1bp.min(cl_sup)
            }
        } else {
            obs_w
        }
    };

    let passes_alt_tss_gate =
        |obs_for_sharpness: &[(u32, f32, f32)], sec_tss: u32, cl_sup: f32| -> bool {
            if !valid_tss(sec_tss) || tot_tss_sup <= 0.0 || cl_sup < 3.0 {
                return false;
            }
            let dist = sec_tss.abs_diff(pri_tss);
            if dist < min_alt_tss_sep {
                return false;
            }
            let frac = cl_sup / tot_tss_sup;
            let is_outward = match strand {
                Strand::Minus => sec_tss > pri_tss,
                Strand::Plus | Strand::Unstranded => sec_tss < pri_tss,
            };
            let tight_15 = tight_tss_for(obs_for_sharpness, sec_tss, cl_sup, 15);
            let tight_25 = tight_tss_for(obs_for_sharpness, sec_tss, cl_sup, 25);

            if is_outward {
                if !is_noisy_lr {
                    let min_sup = 8.0 * sample_scale;
                    cl_sup >= min_sup
                        && frac >= 0.25
                        && tight_15 >= (5.0 * sample_scale).min(cl_sup)
                        && tight_25 >= 0.65 * cl_sup
                        && dist <= 2000
                } else {
                    let min_sup = 15.0 * sample_scale;
                    cl_sup >= min_sup
                        && frac >= 0.30
                        && tight_25 >= (10.0 * sample_scale).min(cl_sup)
                        && tight_25 >= 0.60 * cl_sup
                        && dist <= 2000
                }
            } else {
                // Inward Alt-TSS promotion is disabled unless anchored to an original annotated
                // guide TSS (empirical UHRR/ENCODE audit showed >50% of unanchored inward Alt-TSS
                // siblings on both ONT dRNA and PB Kinnex were 5'-truncation artifacts with <10%
                // CAGE support).
                let anchored_orig = orig_guides.iter().any(|og| {
                    let og_tss = match strand {
                        Strand::Minus => og.end,
                        Strand::Plus | Strand::Unstranded => og.start,
                    };
                    sec_tss.abs_diff(og_tss) <= 35
                });
                let min_sup = (if is_noisy_lr { 10.0 } else { 6.0 }) * sample_scale;
                anchored_orig && cl_sup >= min_sup && frac >= 0.20 && tight_25 >= 0.60 * cl_sup
            }
        };

    struct PromotedCand {
        guide: GuideTranscript,
        tss: u32,
        tes: u32,
        rank_score: f32,
    }
    let mut promoted_apa: Vec<PromotedCand> = Vec::new();
    let mut promoted_tss: Vec<PromotedCand> = Vec::new();

    // --- Step 1: Secondary 3' APA TES Promotion (ignoring `is_5p_truncated`) ---
    let non_primed_ic: Vec<&LongReadChain> = ic_chains
        .iter()
        .copied()
        .filter(|c| !c.is_internal_priming_suspect && c.support > 0.0)
        .collect();
    let tot_tes_sup: f32 = non_primed_ic.iter().map(|c| c.support).sum();
    if tot_tes_sup >= 2.0 {
        let tes_cl_tol = if is_noisy_lr { 75 } else { 35 };
        let tes_refine_tol = if is_noisy_lr { 60 } else { 20 };
        let raw_tes_obs: Vec<(u32, f32, f32)> = non_primed_ic
            .iter()
            .map(|c| {
                let pos = if strand == Strand::Minus {
                    c.start
                } else {
                    c.end
                };
                (pos, c.support, c.polya_support)
            })
            .collect();
        let raw_tes_cl = cluster_end_obs(&raw_tes_obs, tes_cl_tol);
        let mut refined_tes_obs: Vec<(u32, f32, f32)> = Vec::with_capacity(raw_tes_cl.len());
        for (center, sup, pa) in raw_tes_cl {
            let pos = find_exact_lr_tes_mode(tile_group, strand, center, tes_refine_tol)
                .map(|(m, _, _)| m)
                .filter(|&m| valid_tes(m))
                .unwrap_or(center);
            refined_tes_obs.push((pos, sup, pa));
        }
        let tes_clusters = cluster_end_obs(&refined_tes_obs, END_MERGE_TOL);

        // Assign each non-primed IC chain to its nearest TES cluster for 2D TSS pairing.
        let mut chains_per_tes_cl: Vec<Vec<&LongReadChain>> = vec![Vec::new(); tes_clusters.len()];
        for &c in &non_primed_ic {
            let pos = if strand == Strand::Minus {
                c.start
            } else {
                c.end
            };
            if let Some((best_ci, _)) = tes_clusters
                .iter()
                .enumerate()
                .min_by_key(|&(ci, &(cp, _, _))| (cp.abs_diff(pos), ci))
            {
                chains_per_tes_cl[best_ci].push(c);
            }
        }

        let existing_tess: Vec<u32> = variants
            .iter()
            .map(|v| {
                if strand == Strand::Minus {
                    v.start
                } else {
                    v.end
                }
            })
            .collect();

        for (cl_idx, &(raw_sec_tes, cl_sup, cl_pa)) in tes_clusters.iter().enumerate() {
            if !valid_tes(raw_sec_tes) {
                continue;
            }
            // Check whether this cluster anchors an original annotated guide TES (±35 bp).
            let anchored_og_tes = orig_guides
                .iter()
                .map(|og| {
                    if strand == Strand::Minus {
                        og.start
                    } else {
                        og.end
                    }
                })
                .filter(|&og_tes| raw_sec_tes.abs_diff(og_tes) <= 35 && valid_tes(og_tes))
                .min_by_key(|&og_tes| raw_sec_tes.abs_diff(og_tes));
            let sec_tes = anchored_og_tes.unwrap_or(raw_sec_tes);

            if existing_tess
                .iter()
                .any(|&et| et.abs_diff(sec_tes) < min_apa_sep)
            {
                continue;
            }

            let pas_lo = FastaPriors::polya_hexamer_logodds(fasta, chrom_id, sec_tes, strand);
            // Hard unconditional non-A-tract veto (even if polya_support >= 2).
            let veto_atract = fasta.is_some_and(|fa| {
                has_downstream_genomic_a_tract(fa, chrom_id, sec_tes, strand) && pas_lo <= 0.0
            });
            if veto_atract {
                continue;
            }

            let frac = cl_sup / tot_tes_sup;
            let dist = sec_tes.abs_diff(pri_tes);
            let dist_ok = dist <= 15_000 || (pas_lo >= 1.5 && cl_pa >= 2.0);
            if !dist_ok {
                continue;
            }

            let admitted_apa = if anchored_og_tes.is_some() {
                // Annotated-guide-anchored secondary TES sharing the same intron chain.
                let min_sup = (if is_noisy_lr { 8.0 } else { 5.0 }) * sample_scale;
                let min_strong = (if is_noisy_lr { 12.0 } else { 8.0 }) * sample_scale;
                cl_sup >= min_sup
                    && frac >= 0.20
                    && (cl_pa >= 2.0 || pas_lo > 0.0 || cl_sup >= min_strong)
            } else {
                let is_inward = match strand {
                    Strand::Minus => sec_tes > pri_tes,
                    Strand::Plus | Strand::Unstranded => sec_tes < pri_tes,
                };
                let tight_win: u32 = if is_noisy_lr { 35 } else { 25 };
                let obs_tight: f32 = raw_tes_obs
                    .iter()
                    .filter(|&&(p, _, _)| p.abs_diff(sec_tes) <= tight_win)
                    .map(|&(_, s, _)| s)
                    .sum();
                let raw_1bp_tes = sum_lr_tes_in_window(tile_group, strand, sec_tes, tight_win);
                let tight_tes = if raw_1bp_tes > 0.0 {
                    if raw_1bp_tes <= cl_sup + 1e-6 {
                        raw_1bp_tes
                    } else if obs_tight > 0.0 {
                        obs_tight.min(cl_sup)
                    } else {
                        raw_1bp_tes.min(cl_sup)
                    }
                } else {
                    obs_tight
                };

                if !is_noisy_lr {
                    // High-confidence PacBio co-existing APA: admits strong bimodal APA
                    // (`>= 8*sqrt(N)` reads, `>= 25%` share) or a dominant (`>= 50%` share,
                    // `>= 6*sqrt(N)` reads) proximal APA when B1 preserved a minor distal GENCODE end.
                    let sup_ok = (cl_sup >= 8.0 * sample_scale && frac >= 0.25)
                        || (cl_sup >= 6.0 * sample_scale && frac >= 0.50);
                    let tight_ok = tight_tes >= (0.50 * cl_sup).max(3.0);
                    let cleavage_ok = if fasta.is_some() {
                        pas_lo > 0.0 || (cl_pa >= 4.0 * sample_scale && cl_pa >= 0.40 * cl_sup)
                    } else {
                        cl_pa >= 4.0 * sample_scale || cl_sup >= 10.0 * sample_scale
                    };
                    let outward_ok = is_inward || pas_lo > 0.0 || cl_pa >= 3.0;
                    sup_ok && tight_ok && cleavage_ok && outward_ok
                } else {
                    // High-confidence ONT PAS-aware co-existing APA calibrated to prevent
                    // low-depth/low-share redundancy inflation on deep dRNA & multi-platform cohorts.
                    let tight_ok = tight_tes >= (0.50 * cl_sup).max(5.0);
                    let pas_or_pa_ok = if pas_lo >= 1.5 {
                        (cl_sup >= 15.0 * sample_scale && frac >= 0.30)
                            || (cl_sup >= 10.0 * sample_scale && frac >= 0.50)
                    } else if pas_lo > 0.0 {
                        cl_sup >= 20.0 * sample_scale && frac >= 0.30
                    } else {
                        cl_pa >= 6.0 * sample_scale
                            && cl_pa >= 0.50 * cl_sup
                            && cl_sup >= 20.0 * sample_scale
                            && frac >= 0.35
                    };
                    let outward_ok = is_inward
                        || pas_lo > 0.0
                        || (cl_pa >= 6.0 * sample_scale && cl_pa >= 0.50 * cl_sup);
                    tight_ok && pas_or_pa_ok && outward_ok
                }
            };

            if !admitted_apa {
                continue;
            }

            // Joint 2D TSS pairing: inherit `pri_tss` unless the chains carrying `sec_tes`
            // themselves form a distinct 5' cluster passing the strict Alt-TSS gate.
            let mut paired_tss = pri_tss;
            let cl_chains = &chains_per_tes_cl[cl_idx];
            if !cl_chains.is_empty() {
                let sub_tss_obs: Vec<(u32, f32, f32)> = cl_chains
                    .iter()
                    .map(|c| {
                        let p = if strand == Strand::Minus {
                            c.end
                        } else {
                            c.start
                        };
                        (p, c.support, 0.0)
                    })
                    .collect();
                let tss_tol = if is_noisy_lr { 100 } else { 35 };
                let tss_ref_tol = if is_noisy_lr { 60 } else { 20 };
                let sub_cl = cluster_end_obs(&sub_tss_obs, tss_tol);
                if let Some(&(center, sub_sup, _)) = sub_cl.first() {
                    let cand_tss = find_exact_lr_tss_mode(tile_group, strand, center, tss_ref_tol)
                        .map(|(m, _)| m)
                        .filter(|&m| valid_tss(m))
                        .unwrap_or(center);
                    if cand_tss.abs_diff(pri_tss) >= min_alt_tss_sep
                        && sub_sup >= 0.60 * cl_sup
                        && passes_alt_tss_gate(&sub_tss_obs, cand_tss, sub_sup)
                    {
                        paired_tss = cand_tss;
                    }
                }
            }

            if let Some(guide) = build_variant(paired_tss, sec_tes) {
                let pas_bonus = if pas_lo >= 1.5 {
                    4.0
                } else if pas_lo > 0.0 {
                    2.0
                } else {
                    0.0
                };
                promoted_apa.push(PromotedCand {
                    guide,
                    tss: paired_tss,
                    tes: sec_tes,
                    rank_score: cl_sup + 2.0 * cl_pa + pas_bonus,
                });
            }
        }
    }

    // Sort APA promotions by score and select non-overlapping APA sites first (so Alt-TSS pairing
    // knows all admitted TES coordinates).
    promoted_apa.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| a.guide.start.cmp(&b.guide.start))
            .then_with(|| a.guide.end.cmp(&b.guide.end))
    });
    let mut kept_apa: Vec<PromotedCand> = Vec::new();
    for cand in promoted_apa {
        if kept_apa
            .iter()
            .any(|k| k.tes.abs_diff(cand.tes) < min_apa_sep)
        {
            continue;
        }
        kept_apa.push(cand);
    }

    // Admitted TES coordinates available for 2D pairing with Alt-TSS candidates.
    let mut candidate_admitted_tess: Vec<u32> = variants
        .iter()
        .map(|v| {
            if strand == Strand::Minus {
                v.start
            } else {
                v.end
            }
        })
        .collect();
    for k in &kept_apa {
        candidate_admitted_tess.push(k.tes);
    }
    let mut existing_tsss: Vec<u32> = variants
        .iter()
        .map(|v| {
            if strand == Strand::Minus {
                v.end
            } else {
                v.start
            }
        })
        .collect();
    for k in &kept_apa {
        existing_tsss.push(k.tss);
    }

    // --- Step 2: Secondary 5' Alt-TSS Promotion ---
    if tot_tss_sup >= 3.0 {
        let tss_cl_tol = if is_noisy_lr { 100 } else { 35 };
        let tss_refine_tol = if is_noisy_lr { 60 } else { 20 };
        let raw_tss_cl = cluster_end_obs(&raw_tss_obs, tss_cl_tol);
        let mut refined_tss_obs: Vec<(u32, f32, f32)> = Vec::with_capacity(raw_tss_cl.len());
        for (center, sup, _) in raw_tss_cl {
            let pos = find_exact_lr_tss_mode(tile_group, strand, center, tss_refine_tol)
                .map(|(m, _)| m)
                .filter(|&m| valid_tss(m))
                .unwrap_or(center);
            refined_tss_obs.push((pos, sup, 0.0));
        }
        let tss_clusters = cluster_end_obs(&refined_tss_obs, END_MERGE_TOL);

        let mut chains_per_tss_cl: Vec<Vec<&LongReadChain>> = vec![Vec::new(); tss_clusters.len()];
        for &c in ic_chains {
            if c.support <= 0.0 {
                continue;
            }
            let pos = if strand == Strand::Minus {
                c.end
            } else {
                c.start
            };
            if let Some((best_ci, _)) = tss_clusters
                .iter()
                .enumerate()
                .min_by_key(|&(ci, &(cp, _, _))| (cp.abs_diff(pos), ci))
            {
                chains_per_tss_cl[best_ci].push(c);
            }
        }

        for (cl_idx, &(sec_tss, cl_sup, _)) in tss_clusters.iter().enumerate() {
            if existing_tsss
                .iter()
                .any(|&et| et.abs_diff(sec_tss) < min_alt_tss_sep)
            {
                continue;
            }
            if !passes_alt_tss_gate(&raw_tss_obs, sec_tss, cl_sup) {
                continue;
            }

            // Joint 2D TES pairing: pair with the dominant nearest already-admitted TES among
            // chains carrying `sec_tss`.
            let mut tes_votes: BTreeMap<u32, f32> = BTreeMap::new();
            for &c in &chains_per_tss_cl[cl_idx] {
                if c.is_internal_priming_suspect {
                    continue;
                }
                let c_tes = if strand == Strand::Minus {
                    c.start
                } else {
                    c.end
                };
                if let Some(&nearest_tes) = candidate_admitted_tess
                    .iter()
                    .min_by_key(|&&at| (at.abs_diff(c_tes), at.abs_diff(pri_tes), at))
                {
                    *tes_votes.entry(nearest_tes).or_insert(0.0) += c.support;
                }
            }
            let paired_tes = tes_votes
                .into_iter()
                .max_by(|a, b| {
                    a.1.total_cmp(&b.1)
                        .then_with(|| b.0.abs_diff(pri_tes).cmp(&a.0.abs_diff(pri_tes)))
                        .then_with(|| b.0.cmp(&a.0))
                })
                .map(|(t, _)| t)
                .unwrap_or(pri_tes);

            if let Some(guide) = build_variant(sec_tss, paired_tes) {
                promoted_tss.push(PromotedCand {
                    guide,
                    tss: sec_tss,
                    tes: paired_tes,
                    rank_score: cl_sup,
                });
            }
        }
    }

    // Combine APA + Alt-TSS promotions, rank descending, deduplicate, and cap at 3 total per IC.
    let mut all_promoted = kept_apa;
    all_promoted.extend(promoted_tss);
    all_promoted.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| a.guide.start.cmp(&b.guide.start))
            .then_with(|| a.guide.end.cmp(&b.guide.end))
    });

    for cand in all_promoted {
        if variants.len() >= MAX_UTR_VARIANTS_PER_IC {
            break;
        }
        if variants.iter().any(|v| v.exons == cand.guide.exons) {
            continue;
        }
        let too_close = variants.iter().any(|v| {
            let (vtss, vtes) = match strand {
                Strand::Minus => (v.end, v.start),
                Strand::Plus | Strand::Unstranded => (v.start, v.end),
            };
            vtss.abs_diff(cand.tss) < min_alt_tss_sep && vtes.abs_diff(cand.tes) < min_apa_sep
        });
        if too_close {
            continue;
        }
        variants.push(cand.guide);
    }

    assign_single_owner_reference_ids(&mut variants, &orig_guides);
    variants
}

/// Ensures each original annotated `reference_id` is owned by at most ONE variant (the closest
/// variant to `(orig_g.start, orig_g.end)`), while promoted novel-UTR siblings carry
/// `reference_id = ""` and preserve `ref_gene_name`.
fn assign_single_owner_reference_ids(
    variants: &mut [GuideTranscript],
    orig_guides: &[&GuideTranscript],
) {
    if variants.is_empty() || orig_guides.is_empty() {
        return;
    }
    let fallback_gene_name = orig_guides[0].ref_gene_name.clone();
    for v in variants.iter_mut() {
        v.reference_id.clear();
        if v.ref_gene_name.is_empty() {
            v.ref_gene_name = fallback_gene_name.clone();
        }
    }
    let mut claimed = vec![false; variants.len()];
    for &og in orig_guides {
        if og.reference_id.is_empty() {
            continue;
        }
        let best_vi = variants
            .iter()
            .enumerate()
            .filter(|(vi, _)| !claimed[*vi])
            .min_by_key(|&(vi, v)| {
                (
                    (v.start.abs_diff(og.start) as u64) + (v.end.abs_diff(og.end) as u64),
                    vi,
                )
            })
            .map(|(vi, _)| vi);
        if let Some(vi) = best_vi {
            claimed[vi] = true;
            variants[vi].reference_id = og.reference_id.clone();
            variants[vi].ref_gene_name = og.ref_gene_name.clone();
        }
    }
}

/// Splits collapsed `snapped_chains` for any multi-exon IC that has `>= 2` expressed guides in
/// `expressed_guides` so `build_pure_long_read_graph_topology()` sees exact proximal-vs-distal
/// UTR step-down coverage and `graph.long_read_chains` preserves per-UTR support with exact mass
/// conservation (`sum_k s_k == S_tot`), updating `is_5p_truncated_flags` and `peak_end_supps` in
/// exact 1-to-1 lockstep.
fn split_snapped_chains_for_multi_utr_guides(
    snapped_chains: &mut Vec<LongReadChain>,
    is_5p_truncated_flags: &mut Vec<bool>,
    peak_end_supps: Option<&[(f32, f32)]>,
    guide_evidence_chains: Option<&[LongReadChain]>,
    expressed_guides: &[GuideTranscript],
    strand: Strand,
) -> Option<Vec<(f32, f32)>> {
    let mut guides_by_ic: BTreeMap<&[(u32, u32)], Vec<&GuideTranscript>> = BTreeMap::new();
    for g in expressed_guides {
        if !g.introns.is_empty() {
            guides_by_ic
                .entry(g.introns.as_slice())
                .or_default()
                .push(g);
        }
    }
    guides_by_ic.retain(|_, v| v.len() >= 2);
    if guides_by_ic.is_empty() {
        return None;
    }

    let raw_ev = guide_evidence_chains.unwrap_or(snapped_chains.as_slice());
    let mut new_chains: Vec<LongReadChain> = Vec::with_capacity(snapped_chains.len() + 4);
    let mut new_trunc: Vec<bool> = Vec::with_capacity(snapped_chains.len() + 4);
    let mut new_peaks: Option<Vec<(f32, f32)>> =
        peak_end_supps.map(|p| Vec::with_capacity(p.len() + 4));
    let mut emitted_ics: BTreeSet<Vec<(u32, u32)>> = BTreeSet::new();

    for (idx, sc) in snapped_chains.iter().enumerate() {
        if !sc.introns.is_empty() {
            if let Some(ic_guides) = guides_by_ic.get(sc.introns.as_slice()) {
                if !emitted_ics.insert(sc.introns.to_vec()) {
                    continue;
                }
                let s_tot: f32 = snapped_chains
                    .iter()
                    .filter(|c| c.introns.as_slice() == sc.introns.as_slice())
                    .map(|c| c.support)
                    .sum();
                let pa_tot: f32 = snapped_chains
                    .iter()
                    .filter(|c| c.introns.as_slice() == sc.introns.as_slice())
                    .map(|c| c.polya_support)
                    .sum();

                let mut raw_ic: Vec<&LongReadChain> = raw_ev
                    .iter()
                    .filter(|rc| {
                        rc.introns.as_slice() == sc.introns.as_slice()
                            && rc.support > 0.0
                            && !rc.is_internal_priming_suspect
                    })
                    .collect();
                if raw_ic.is_empty() {
                    raw_ic = raw_ev
                        .iter()
                        .filter(|rc| {
                            rc.introns.as_slice() == sc.introns.as_slice() && rc.support > 0.0
                        })
                        .collect();
                }

                // Choose distance metric matching the axis of UTR divergence (TES-only for APA,
                // TSS-only for Alt-TSS, L1 for 2D divergence).
                let (min_tss, max_tss, min_tes, max_tes) = ic_guides.iter().fold(
                    (u32::MAX, 0u32, u32::MAX, 0u32),
                    |(mn_s, mx_s, mn_e, mx_e), g| {
                        let (gtss, gtes) = match strand {
                            Strand::Minus => (g.end, g.start),
                            Strand::Plus | Strand::Unstranded => (g.start, g.end),
                        };
                        (
                            mn_s.min(gtss),
                            mx_s.max(gtss),
                            mn_e.min(gtes),
                            mx_e.max(gtes),
                        )
                    },
                );
                let same_tss = max_tss.saturating_sub(min_tss) <= 25;
                let same_tes = max_tes.saturating_sub(min_tes) <= 25;

                let k = ic_guides.len();
                let mut raw_s = vec![0.0f32; k];
                let mut raw_pa = vec![0.0f32; k];
                for rc in raw_ic {
                    let (rtss, rtes) = match strand {
                        Strand::Minus => (rc.end, rc.start),
                        Strand::Plus | Strand::Unstranded => (rc.start, rc.end),
                    };
                    let best_k = ic_guides
                        .iter()
                        .enumerate()
                        .min_by_key(|&(gi, g)| {
                            let (gtss, gtes) = match strand {
                                Strand::Minus => (g.end, g.start),
                                Strand::Plus | Strand::Unstranded => (g.start, g.end),
                            };
                            let d = if same_tss && !same_tes {
                                rtes.abs_diff(gtes) as u64
                            } else if !same_tss && same_tes {
                                rtss.abs_diff(gtss) as u64
                            } else {
                                (rc.start.abs_diff(g.start) as u64)
                                    + (rc.end.abs_diff(g.end) as u64)
                            };
                            (d, gi)
                        })
                        .map(|(gi, _)| gi)
                        .unwrap_or(0);
                    raw_s[best_k] += rc.support;
                    raw_pa[best_k] += rc.polya_support;
                }

                let raw_s_sum: f32 = raw_s.iter().sum();
                let raw_pa_sum: f32 = raw_pa.iter().sum();
                let mut emitted_any = false;
                if raw_s_sum > 0.0 && s_tot > 0.0 {
                    for (gi, &g) in ic_guides.iter().enumerate() {
                        if raw_s[gi] <= 0.0 {
                            continue;
                        }
                        let s_k = s_tot * (raw_s[gi] / raw_s_sum);
                        let pa_k = if raw_pa_sum > 0.0 {
                            (pa_tot * (raw_pa[gi] / raw_pa_sum)).min(s_k)
                        } else {
                            0.0
                        };
                        new_chains.push(LongReadChain {
                            start: g.start,
                            end: g.end,
                            strand: sc.strand,
                            introns: sc.introns.clone(),
                            support: s_k,
                            polya_support: pa_k,
                            five_prime_complete: 1.0,
                            is_internal_priming_suspect: false,
                        });
                        new_trunc.push(false);
                        if let Some(ref mut peaks) = new_peaks {
                            peaks.push((s_k, s_k));
                        }
                        emitted_any = true;
                    }
                }
                if !emitted_any {
                    new_chains.push(sc.clone());
                    new_trunc.push(is_5p_truncated_flags[idx]);
                    if let (Some(ref mut peaks), Some(orig_p)) = (&mut new_peaks, peak_end_supps) {
                        peaks.push(orig_p[idx]);
                    }
                }
                continue;
            }
        }
        new_chains.push(sc.clone());
        new_trunc.push(is_5p_truncated_flags[idx]);
        if let (Some(ref mut peaks), Some(orig_p)) = (&mut new_peaks, peak_end_supps) {
            peaks.push(orig_p[idx]);
        }
    }

    *snapped_chains = new_chains;
    *is_5p_truncated_flags = new_trunc;
    debug_assert_eq!(snapped_chains.len(), is_5p_truncated_flags.len());
    if let Some(ref peaks) = new_peaks {
        debug_assert_eq!(peaks.len(), snapped_chains.len());
    }
    new_peaks
}

/// Snaps chain terminal tips within `±25 bp` of a matching resolved guide's endpoints so exact
/// guide tips never fragment into tiny 1–25 bp low-coverage sliver exons.
fn snap_chains_to_resolved_guides(
    chains: &mut [LongReadChain],
    expressed_guides: &[GuideTranscript],
) {
    const TIP_SNAP_TOL: u32 = 25;
    const SHORT_CLIPPED_TERM_EXON_MAX_BP: u32 = 60;
    for c in chains.iter_mut() {
        if !c.introns.is_empty() {
            let best_g = expressed_guides
                .iter()
                .filter(|g| g.introns.as_slice() == c.introns.as_slice())
                .min_by_key(|g| g.start.abs_diff(c.start) + g.end.abs_diff(c.end));
            if let Some(g) = best_g {
                let fd = c.introns[0].0;
                let la = c.introns.last().unwrap().1;
                if c.start.abs_diff(g.start) <= TIP_SNAP_TOL && g.start < fd {
                    c.start = g.start;
                }
                if c.end.abs_diff(g.end) <= TIP_SNAP_TOL && g.end > la {
                    c.end = g.end;
                }
            } else {
                // Short-terminal-exon minimap2 soft-clip rescue: when a chain misses exactly one
                // terminal intron of a UNIQUE admitted guide whose skipped terminal exon is short
                // (<= 60 bp) AND the chain terminates right at (`<= 25 bp`) the skipped splice site,
                // restore the soft-clipped terminal exon/intron so flow & LRS accrue to the guide
                // rather than emitting a clipped novel false positive.
                let m = c.introns.len();
                let mut unique_match: Option<(&GuideTranscript, bool)> = None; // (guide, is_left)
                let mut match_cnt = 0usize;
                for g in expressed_guides {
                    if g.introns.len() != m + 1 || g.exons.len() != m + 2 {
                        continue;
                    }
                    let left_clip = g.introns[1..] == c.introns[..]
                        && c.start.abs_diff(g.introns[0].1) <= TIP_SNAP_TOL
                        && g.exons[0].1.saturating_sub(g.exons[0].0)
                            <= SHORT_CLIPPED_TERM_EXON_MAX_BP;
                    let right_clip = g.introns[..m] == c.introns[..]
                        && c.end.abs_diff(g.introns[m].0) <= TIP_SNAP_TOL
                        && g.exons[m + 1].1.saturating_sub(g.exons[m + 1].0)
                            <= SHORT_CLIPPED_TERM_EXON_MAX_BP;
                    if left_clip ^ right_clip {
                        match_cnt += 1;
                        if match_cnt == 1 {
                            unique_match = Some((g, left_clip));
                        } else {
                            break;
                        }
                    }
                }
                if match_cnt == 1 {
                    if let Some((g, is_left)) = unique_match {
                        c.introns = g.introns.iter().copied().collect();
                        if is_left {
                            c.start = g.start;
                            if c.end.abs_diff(g.end) <= TIP_SNAP_TOL && g.end > g.introns[m].1 {
                                c.end = g.end;
                            }
                        } else {
                            c.end = g.end;
                            if c.start.abs_diff(g.start) <= TIP_SNAP_TOL && g.start < g.introns[0].0
                            {
                                c.start = g.start;
                            }
                        }
                    }
                }
            }
        } else {
            let clen = c.end.saturating_sub(c.start).max(1);
            let best_se = expressed_guides
                .iter()
                .filter(|g| g.introns.is_empty() && g.exons.len() == 1)
                .filter(|g| {
                    let glen = g.end.saturating_sub(g.start).max(1);
                    let ov = c.end.min(g.end).saturating_sub(c.start.max(g.start));
                    ov.saturating_mul(2) >= clen && ov.saturating_mul(2) >= glen
                })
                .min_by_key(|g| g.start.abs_diff(c.start) + g.end.abs_diff(c.end));
            if let Some(g) = best_se {
                let new_s = if c.start.abs_diff(g.start) <= TIP_SNAP_TOL {
                    g.start
                } else {
                    c.start
                };
                let new_e = if c.end.abs_diff(g.end) <= TIP_SNAP_TOL {
                    g.end
                } else {
                    c.end
                };
                if new_s < new_e {
                    c.start = new_s;
                    c.end = new_e;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_pure_long_read_graph_topology(
    graph: &mut SpliceGraph,
    chains: &[LongReadChain],
    peak_end_supps: Option<&[(f32, f32)]>,
    is_5p_truncated: &[bool],
    expressed_guides: Vec<GuideTranscript>,
    n_samples: usize,
    is_noisy_lr: bool,
    tile_group: &TileGroup,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    let strand = graph.strand;

    // Collect exon blocks, splice cuts, and valid non-truncated TSS / non-primed TES distributions.
    let mut raw_blocks: Vec<(u32, u32, f32)> = Vec::new();
    let mut splice_cuts: BTreeSet<u32> = BTreeSet::new();
    let mut intron_support: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    let mut raw_tss: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
    let mut raw_tes: BTreeMap<u32, (f32, f32)> = BTreeMap::new();

    for (idx, c) in chains.iter().enumerate() {
        let trunc_5p = is_5p_truncated[idx];
        let prime_3p = c.is_internal_priming_suspect;
        if c.introns.is_empty() && (trunc_5p || prime_3p) {
            continue;
        }
        let exs = chain_exons(c);
        for &(es, ee) in &exs {
            raw_blocks.push((es, ee, c.support));
        }
        for &(d, a) in &c.introns {
            splice_cuts.insert(d);
            splice_cuts.insert(a);
            *intron_support.entry((d, a)).or_insert(0.0) += c.support;
        }
        let (tss_w, tes_w) = peak_end_supps
            .and_then(|v| v.get(idx))
            .copied()
            .unwrap_or((c.support, c.support));
        if !trunc_5p {
            let tss = match strand {
                Strand::Minus => c.end,
                Strand::Plus | Strand::Unstranded => c.start,
            };
            let entry = raw_tss.entry(tss).or_insert((0.0, 0.0));
            entry.0 += tss_w;
        }
        if !prime_3p {
            let tes = match strand {
                Strand::Minus => c.start,
                Strand::Plus | Strand::Unstranded => c.end,
            };
            let entry = raw_tes.entry(tes).or_insert((0.0, 0.0));
            entry.0 += tes_w;
            entry.1 += c.polya_support;
        }
    }

    if raw_blocks.is_empty() && expressed_guides.is_empty() {
        return;
    }

    // Collect mandatory guide exon spans, cuts, splice junctions, and protected terminal ends.
    let mut cov_spans: Vec<(u32, u32)> = raw_blocks.iter().map(|&(s, e, _)| (s, e)).collect();
    let mut guide_terminal_cuts: BTreeSet<u32> = BTreeSet::new();
    let mut guide_starts: BTreeSet<u32> = BTreeSet::new();
    let mut guide_ends: BTreeSet<u32> = BTreeSet::new();
    for g in &expressed_guides {
        for &(es, ee) in &g.exons {
            cov_spans.push((es, ee));
        }
        for &(d, a) in &g.introns {
            splice_cuts.insert(d);
            splice_cuts.insert(a);
            intron_support.entry((d, a)).or_insert(1.0);
        }
        guide_terminal_cuts.insert(g.start);
        guide_terminal_cuts.insert(g.end);
        guide_starts.insert(g.start);
        guide_ends.insert(g.end);
    }

    // Merge covered intervals to identify contiguous exonic islands.
    cov_spans.sort_unstable();
    let mut merged_islands: Vec<(u32, u32)> = Vec::new();
    for (s, e) in cov_spans {
        if let Some(last) = merged_islands.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged_islands.push((s, e));
    }

    // Select internal TSS/TES cuts:
    // - On clean PacBio (`!is_noisy_lr`), preserve 100% of v1.0.0 PacBio TSS/TES cuts without
    //   re-clustering or low-support pruning (only capping extreme mega-loci at 220 nodes).
    // - On noisy ONT (`is_noisy_lr`), cluster jittered ends & apply true local depth floors.
    let mut cuts: BTreeSet<u32> = splice_cuts.clone();
    let mut valid_tss_coords: BTreeSet<u32> = BTreeSet::new();
    let mut valid_tes_coords: BTreeSet<u32> = BTreeSet::new();
    for g in &expressed_guides {
        cuts.insert(g.start);
        cuts.insert(g.end);
        match strand {
            Strand::Minus => {
                valid_tss_coords.insert(g.end);
                valid_tes_coords.insert(g.start);
            }
            Strand::Plus | Strand::Unstranded => {
                valid_tss_coords.insert(g.start);
                valid_tes_coords.insert(g.end);
            }
        }
    }
    let tss_tol: u32 = 100;
    let tes_tol: u32 = 75;
    let tss_modes: Vec<(u32, f32, f32)>;
    let tes_modes: Vec<(u32, f32, f32)>;

    if is_noisy_lr {
        tss_modes = cluster_endpoint_modes(&raw_tss, tss_tol);
        tes_modes = cluster_endpoint_modes(&raw_tes, tes_tol);
        for &(p, _, _) in &tss_modes {
            valid_tss_coords.insert(p);
        }
        for &(p, _, _) in &tes_modes {
            valid_tes_coords.insert(p);
        }

        let mut internal_cand_cuts: Vec<(f32, u32, bool)> = Vec::new();
        let near_splice = |pos: u32| -> bool {
            splice_cuts
                .range(pos.saturating_sub(15)..=pos.saturating_add(15))
                .next()
                .is_some()
        };
        let cov_at_pos = |pos: u32| -> f32 {
            raw_blocks
                .iter()
                .filter(|&&(bs, be, _)| bs <= pos && pos <= be)
                .map(|&(_, _, s)| s)
                .sum::<f32>()
                .max(1.0)
        };
        for &(is, ie) in &merged_islands {
            for &(p, sup, _) in &tss_modes {
                if p > is.saturating_add(15) && p.saturating_add(15) < ie && !near_splice(p) {
                    let local_cov = cov_at_pos(p);
                    if sup >= (0.10 * local_cov).max(3.0) {
                        internal_cand_cuts.push((sup, p, true));
                    }
                }
            }
            for &(p, sup, pa) in &tes_modes {
                if p > is.saturating_add(15) && p.saturating_add(15) < ie && !near_splice(p) {
                    let local_cov = cov_at_pos(p);
                    if sup >= (0.10 * local_cov).max(3.0) || pa >= 1.0 {
                        internal_cand_cuts.push((sup + pa, p, false));
                    }
                }
            }
        }
        let base_node_est = merged_islands.len() + splice_cuts.len() + guide_terminal_cuts.len();
        let max_internal_cuts = MAX_PURE_LR_EXON_NODES.saturating_sub(base_node_est);
        if internal_cand_cuts.len() > max_internal_cuts {
            internal_cand_cuts.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            internal_cand_cuts.truncate(max_internal_cuts);
        }
        for (_, p, _) in internal_cand_cuts {
            cuts.insert(p);
        }
    } else {
        tss_modes = Vec::new();
        tes_modes = Vec::new();
        let mut raw_internal: Vec<(f32, u32)> = Vec::new();
        for (&p, &(sup, _)) in &raw_tss {
            valid_tss_coords.insert(p);
            if !splice_cuts.contains(&p) && !guide_terminal_cuts.contains(&p) {
                raw_internal.push((sup, p));
            }
        }
        for (&p, &(sup, pa)) in &raw_tes {
            valid_tes_coords.insert(p);
            if !splice_cuts.contains(&p) && !guide_terminal_cuts.contains(&p) {
                raw_internal.push((sup + pa, p));
            }
        }
        let base_node_est = merged_islands.len() + splice_cuts.len() + guide_terminal_cuts.len();
        let max_internal_cuts = MAX_PURE_LR_EXON_NODES.saturating_sub(base_node_est);
        if raw_internal.len() > max_internal_cuts {
            raw_internal.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            raw_internal.truncate(max_internal_cuts);
        }
        for (_, p) in raw_internal {
            cuts.insert(p);
        }
    }

    // Partition each covered island at splice/boundary cuts into disjoint ExonNodes.
    let mut exons: Vec<ExonNode> = Vec::new();
    for (is, ie) in &merged_islands {
        let mut pts = vec![*is];
        for &cut in cuts.range((*is + 1)..*ie) {
            pts.push(cut);
        }
        pts.push(*ie);
        for w in pts.windows(2) {
            let (es, ee) = (w[0], w[1]);
            if es >= ee {
                continue;
            }
            let cov: f32 = raw_blocks
                .iter()
                .filter(|&&(bs, be, _)| bs <= es && ee <= be)
                .map(|&(_, _, supp)| supp)
                .sum();
            let id = exons.len();
            exons.push(ExonNode {
                id,
                start: es,
                end: ee,
                is_tss_candidate: false,
                is_tes_candidate: false,
                p_tss: 0.25,
                p_tes: 0.25,
                cov_per_sample: vec![cov.max(1.0); n_samples],
                cov_cv_per_sample: vec![0.0; n_samples],
                adj_intron_cov_per_sample: vec![0.0; n_samples],
            });
        }
    }

    if exons.is_empty() {
        return;
    }

    let num_exons = exons.len();
    let source_node = num_exons;
    let sink_node = num_exons + 1;

    let mut start_to_node: HashMap<u32, usize> = HashMap::with_capacity(num_exons);
    let mut end_to_node: HashMap<u32, usize> = HashMap::with_capacity(num_exons);
    for ex in &exons {
        start_to_node.insert(ex.start, ex.id);
        end_to_node.insert(ex.end, ex.id);
    }

    let mut edges: Vec<GraphEdge> = Vec::new();
    let mut in_deg = vec![0usize; num_exons];
    let mut out_deg = vec![0usize; num_exons];

    // Contiguous edges where at least one long-read exon block or expressed guide exon spans the boundary.
    for i in 0..num_exons.saturating_sub(1) {
        if exons[i].end == exons[i + 1].start {
            let bpos = exons[i].end;
            let span_cov: f32 = raw_blocks
                .iter()
                .filter(|&&(bs, be, _)| bs < bpos && bpos < be)
                .map(|&(_, _, supp)| supp)
                .sum();
            let guide_spans = expressed_guides
                .iter()
                .any(|g| g.exons.iter().any(|&(gs, ge)| gs < bpos && bpos < ge));
            if span_cov > 0.0 || guide_spans {
                edges.push(GraphEdge {
                    id: edges.len(),
                    from: i,
                    to: i + 1,
                    kind: EdgeKind::Contiguous,
                    cov_per_sample: vec![span_cov.max(0.25); n_samples],
                    eff_len: 1.0,
                    overhang_entropy: 0.0,
                    junc_canonical_logodds: 0.0,
                    junc_active_sample_frac: 1.0,
                    junc_support: 0.0,
                    junc_phasing_ratio: 0.0,
                });
                out_deg[i] += 1;
                in_deg[i + 1] += 1;
            }
        }
    }

    // Splice edges from consensus snapped introns (and expressed guide introns).
    for ((d, a), supp) in intron_support {
        let (Some(&u), Some(&v)) = (end_to_node.get(&d), start_to_node.get(&a)) else {
            continue;
        };
        if u >= v {
            continue;
        }
        let canon = splice_dinucleotide_logodds(fasta, chrom_id, d, a, strand);
        edges.push(GraphEdge {
            id: edges.len(),
            from: u,
            to: v,
            kind: EdgeKind::Splice,
            cov_per_sample: vec![supp; n_samples],
            eff_len: 1.0,
            overhang_entropy: 0.5,
            junc_canonical_logodds: canon,
            junc_active_sample_frac: 1.0,
            junc_support: supp,
            junc_phasing_ratio: 0.0,
        });
        out_deg[u] += 1;
        in_deg[v] += 1;
    }

    // On noisy ONT (`is_noisy_lr`), snap outer terminal 3' exon boundaries back to exact 1-bp
    // long-read 3' terminus mode after ±75 bp chain-level endpoint clustering. Skip boundaries
    // already resolved for expressed guides so `map_guide_to_edges` always matches exact nodes!
    if is_noisy_lr {
        let snap_rad = 50;
        for i in 0..num_exons {
            let is_outer_tes = match strand {
                Strand::Minus => in_deg[i] == 0 && !guide_starts.contains(&exons[i].start),
                Strand::Plus => out_deg[i] == 0 && !guide_ends.contains(&exons[i].end),
                Strand::Unstranded => false,
            };
            if !is_outer_tes {
                continue;
            }
            let cur_tes = match strand {
                Strand::Minus => exons[i].start,
                Strand::Plus => exons[i].end,
                Strand::Unstranded => continue,
            };
            if let Some((mode_pos, tot_w, pa_w)) =
                find_exact_lr_tes_mode(tile_group, strand, cur_tes, snap_rad)
            {
                let veto_atract = fasta.is_some_and(|fa| {
                    has_downstream_genomic_a_tract(fa, chrom_id, mode_pos, strand)
                        && FastaPriors::polya_hexamer_logodds(Some(fa), chrom_id, mode_pos, strand)
                            <= 0.0
                });
                if !veto_atract && (tot_w >= 2.0 || pa_w >= 1.0) {
                    match strand {
                        Strand::Plus => {
                            let next_s = exons.get(i + 1).map(|e| e.start).unwrap_or(u32::MAX);
                            if mode_pos > exons[i].start && mode_pos <= next_s {
                                exons[i].end = mode_pos;
                            }
                        }
                        Strand::Minus => {
                            let prev_e = if i > 0 { exons[i - 1].end } else { 0 };
                            if mode_pos < exons[i].end && mode_pos >= prev_e {
                                exons[i].start = mode_pos;
                            }
                        }
                        Strand::Unstranded => {}
                    }
                }
            }
        }
    }

    // Terminal SourceToExon / ExonToSink edges respecting strand & nascent truncation/priming gates.
    // Attach every clustered valid TSS/TES mode to its nearest exon node boundary within `±tol`
    // (critical when a real dominant TSS/TES sits near a splice site of a low-support upstream/
    // downstream alternative exon, so dominant isoforms are NEVER forced through rare outer stubs!).
    let mut node_has_valid_tss = vec![false; num_exons];
    let mut node_has_valid_tes = vec![false; num_exons];

    for &(p, sup, _) in &tss_modes {
        let mut best: Option<(u32, usize)> = None;
        for (i, ex) in exons.iter().enumerate() {
            let ex_tss = match strand {
                Strand::Minus => ex.end,
                Strand::Plus | Strand::Unstranded => ex.start,
            };
            let d = ex_tss.abs_diff(p);
            if d <= tss_tol && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, i));
            }
        }
        if let Some((d, i)) = best {
            let node_cov = exons[i]
                .cov_per_sample
                .first()
                .copied()
                .unwrap_or(1.0)
                .max(1.0);
            let min_sup = if d == 0 {
                1.0
            } else if is_noisy_lr {
                (0.08 * node_cov).max(3.0)
            } else {
                (0.03 * node_cov).max(1.0)
            };
            if sup >= min_sup {
                node_has_valid_tss[i] = true;
            }
        }
    }

    for &(p, sup, pa) in &tes_modes {
        let mut best: Option<(u32, usize)> = None;
        for (i, ex) in exons.iter().enumerate() {
            let ex_tes = match strand {
                Strand::Minus => ex.start,
                Strand::Plus | Strand::Unstranded => ex.end,
            };
            let d = ex_tes.abs_diff(p);
            if d <= tes_tol && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, i));
            }
        }
        if let Some((d, i)) = best {
            let node_cov = exons[i]
                .cov_per_sample
                .first()
                .copied()
                .unwrap_or(1.0)
                .max(1.0);
            let min_sup = if d == 0 {
                1.0
            } else if is_noisy_lr {
                (0.08 * node_cov).max(3.0)
            } else {
                (0.05 * node_cov).max(1.0)
            };
            if pa >= 1.0 || sup >= min_sup {
                node_has_valid_tes[i] = true;
            }
        }
    }

    let is_single_exon_locus = chains.iter().all(|c| c.introns.is_empty());
    for i in 0..num_exons {
        let (tss_pos, tes_pos) = match strand {
            Strand::Minus => (exons[i].end, exons[i].start),
            Strand::Plus | Strand::Unstranded => (exons[i].start, exons[i].end),
        };
        let is_left_terminal = in_deg[i] == 0;
        let is_right_terminal = out_deg[i] == 0;
        let is_tss_terminal = match strand {
            Strand::Minus => is_right_terminal,
            Strand::Plus | Strand::Unstranded => is_left_terminal,
        };
        let is_tes_terminal = match strand {
            Strand::Minus => is_left_terminal,
            Strand::Plus | Strand::Unstranded => is_right_terminal,
        };

        let is_tss = node_has_valid_tss[i]
            || valid_tss_coords.contains(&tss_pos)
            || (is_tss_terminal && valid_tss_coords.is_empty());
        let is_tes = node_has_valid_tes[i]
            || valid_tes_coords.contains(&tes_pos)
            || (is_tes_terminal && valid_tes_coords.is_empty());

        exons[i].is_tss_candidate = is_tss;
        exons[i].is_tes_candidate = is_tes;
        if is_tss {
            exons[i].p_tss = if is_single_exon_locus {
                let tss_sup: f32 = raw_tss
                    .range(tss_pos.saturating_sub(25)..=tss_pos.saturating_add(25))
                    .map(|(_, &(s, _))| s)
                    .sum();
                if tss_sup >= 5.0 {
                    0.88
                } else {
                    0.78
                }
            } else {
                0.75
            };
        }
        if is_tes {
            exons[i].p_tes = if is_single_exon_locus {
                let (tes_sup, tes_pa): (f32, f32) = raw_tes
                    .range(tes_pos.saturating_sub(25)..=tes_pos.saturating_add(25))
                    .fold((0.0f32, 0.0f32), |acc, (_, &(s, pa))| {
                        (acc.0 + s, acc.1 + pa)
                    });
                let has_pas = strand != Strand::Unstranded
                    && FastaPriors::polya_hexamer_logodds(fasta, chrom_id, tes_pos, strand) >= 1.5;
                let mut p_val = 0.75f32;
                if tes_pa >= 1.0 {
                    p_val += 0.12;
                }
                if has_pas {
                    p_val += 0.08;
                }
                if tes_sup >= 5.0 {
                    p_val += 0.04;
                }
                p_val.min(0.95)
            } else {
                0.75
            };
        }

        let enter_from_source = match strand {
            Strand::Minus => is_tes || is_left_terminal,
            Strand::Plus | Strand::Unstranded => is_tss || is_left_terminal,
        };
        let exit_to_sink = match strand {
            Strand::Minus => is_tss || is_right_terminal,
            Strand::Plus | Strand::Unstranded => is_tes || is_right_terminal,
        };

        if enter_from_source {
            edges.push(GraphEdge {
                id: edges.len(),
                from: source_node,
                to: i,
                kind: EdgeKind::SourceToExon,
                cov_per_sample: exons[i].cov_per_sample.clone(),
                eff_len: 1.0,
                overhang_entropy: 0.0,
                junc_canonical_logodds: 0.0,
                junc_active_sample_frac: 1.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            });
        }
        if exit_to_sink {
            edges.push(GraphEdge {
                id: edges.len(),
                from: i,
                to: sink_node,
                kind: EdgeKind::ExonToSink,
                cov_per_sample: exons[i].cov_per_sample.clone(),
                eff_len: 1.0,
                overhang_entropy: 0.0,
                junc_canonical_logodds: 0.0,
                junc_active_sample_frac: 1.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            });
        }
    }

    // Populate Track-4 single-exon / boundary specificity fields (`exon_upstream_5p_cov`,
    // `exon_first100_5p_cov`, `exon_polya_clip_3p`) so `PathScorerNet`'s SE head receives real
    // 5' coverage rise steepness (`g[44]`) and 3' poly(A) clip density (`g[42]`) in pure `--long`.
    let locus_rle = build_chain_exon_cov_rle(chains);
    let mut exon_upstream_5p_cov: Vec<Vec<f32>> = Vec::with_capacity(num_exons);
    let mut exon_first100_5p_cov: Vec<Vec<f32>> = Vec::with_capacity(num_exons);
    let mut exon_polya_clip_3p: Vec<Vec<f32>> = Vec::with_capacity(num_exons);
    for ex in &exons {
        let es = ex.start;
        let ee = ex.end;
        let in_len = ee.saturating_sub(es).min(100);
        let (up_s, up_e, in_s, in_e, tes_pos) = match strand {
            Strand::Minus => (
                ee,
                ee.saturating_add(100),
                ee.saturating_sub(in_len),
                ee,
                es,
            ),
            Strand::Plus | Strand::Unstranded => (
                es.saturating_sub(100),
                es,
                es,
                es.saturating_add(in_len),
                ee,
            ),
        };
        let up_cov = rle_mean(&locus_rle, up_s, up_e);
        let in_cov = rle_mean(&locus_rle, in_s, in_e).max(ex.cov_per_sample[0]);
        let mut pa_clip = 0.0f32;
        if strand != Strand::Unstranded {
            // Pull poly(A) soft-clip weight from both chain-level polya_support and exact 1-bp sketch.
            let chain_pa: f32 = raw_tes
                .range(tes_pos.saturating_sub(25)..=tes_pos.saturating_add(25))
                .map(|(_, &(_, pa))| pa)
                .sum();
            let sketch_pa: f32 = find_exact_lr_tes_mode(tile_group, strand, tes_pos, 25)
                .map(|(_, _, pa)| pa)
                .unwrap_or(0.0);
            pa_clip = chain_pa.max(sketch_pa);
        }
        exon_upstream_5p_cov.push(vec![up_cov; n_samples]);
        exon_first100_5p_cov.push(vec![in_cov; n_samples]);
        exon_polya_clip_3p.push(vec![pa_clip; n_samples]);
    }

    graph.chrom_id = chrom_id;
    graph.start = exons.first().unwrap().start;
    graph.end = exons.last().unwrap().end;
    graph.source_node = source_node;
    graph.sink_node = sink_node;
    graph.exons = exons;
    graph.edges = edges;
    graph.exon_upstream_5p_cov = exon_upstream_5p_cov;
    graph.exon_first100_5p_cov = exon_first100_5p_cov;
    graph.exon_polya_clip_3p = exon_polya_clip_3p;
    graph.is_pure_long_read = true;
    graph.guide_transcripts = expressed_guides;
}

#[allow(clippy::too_many_arguments)]
fn augment_hybrid_graph_topology(
    graph: &mut SpliceGraph,
    chains: &[LongReadChain],
    is_5p_truncated: &[bool],
    n_samples: usize,
    is_noisy_lr: bool,
    neighbor_bounds: (u32, u32),
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    let strand = graph.strand;

    // Collect existing splice junctions in the graph.
    let existing_juncs: BTreeSet<(u32, u32)> = graph
        .edges
        .iter()
        .filter(|e| {
            e.kind == EdgeKind::Splice && e.from < graph.exons.len() && e.to < graph.exons.len()
        })
        .map(|e| (graph.exons[e.from].end, graph.exons[e.to].start))
        .collect();

    // Aggregate support for long-read introns missing from the short-read graph.
    let mut missing_junc_supp: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    for c in chains {
        for &(d, a) in &c.introns {
            if d < a && !existing_juncs.contains(&(d, a)) {
                *missing_junc_supp.entry((d, a)).or_insert(0.0) += c.support;
            }
        }
    }

    // Filter missing long-read junctions by strict hybrid canonical + support + anti-fragmentation
    // criteria (blocking 1-2 read artifacts while preserving exact v1.0.0 hybrid splice rescue).
    let mut novel_juncs: Vec<(u32, u32, f32, f32)> = Vec::new();
    for ((d, a), supp) in missing_junc_supp {
        let canon = splice_dinucleotide_logodds(fasta, chrom_id, d, a, strand);
        let base_admit = if fasta.is_some() {
            (canon >= 1.0 && supp >= MIN_NOVEL_CANONICAL_LR_JUNC_SUPPORT)
                || supp >= MIN_NOVEL_NONCANONICAL_LR_JUNC_SUPPORT
        } else {
            supp >= MIN_NOVEL_LR_JUNC_SUPPORT_NO_FASTA
        };
        if !base_admit {
            continue;
        }
        // Guard against fragmenting a high-depth existing short-read exon with a low-fraction
        // cryptic splice site (`< 2%` of that exon's short-read depth).
        let split_depth: f32 = graph
            .exons
            .iter()
            .filter(|ex| (ex.start < d && d < ex.end) || (ex.start < a && a < ex.end))
            .map(|ex| ex.cov_per_sample.iter().copied().sum::<f32>())
            .fold(0.0f32, f32::max);
        if split_depth > 0.0 && supp < 0.02 * split_depth {
            continue;
        }
        novel_juncs.push((d, a, supp, canon));
    }

    // If any novel high-support junction needs an exon block inserted or split, remap exons cleanly.
    if !novel_juncs.is_empty() {
        let mut required_blocks: Vec<(u32, u32, f32)> = Vec::new();
        let mut required_donors: BTreeSet<u32> = BTreeSet::new();
        let mut required_acceptors: BTreeSet<u32> = BTreeSet::new();
        let novel_set: BTreeSet<(u32, u32)> =
            novel_juncs.iter().map(|&(d, a, _, _)| (d, a)).collect();

        for &(d, a, _, _) in &novel_juncs {
            required_donors.insert(d);
            required_acceptors.insert(a);
        }

        // Only add exon blocks adjacent to admitted novel junctions.
        for c in chains {
            if !c.introns.iter().any(|intron| novel_set.contains(intron)) {
                continue;
            }
            for (es, ee) in chain_exons(c) {
                if required_acceptors.contains(&es) || required_donors.contains(&ee) {
                    required_blocks.push((es, ee, c.support));
                }
            }
        }

        ensure_exon_nodes_and_remap(
            graph,
            &required_blocks,
            &required_donors,
            &required_acceptors,
            n_samples,
        );

        let start_to_node: HashMap<u32, usize> =
            graph.exons.iter().map(|e| (e.start, e.id)).collect();
        let end_to_node: HashMap<u32, usize> = graph.exons.iter().map(|e| (e.end, e.id)).collect();

        for (d, a, supp, canon) in novel_juncs {
            let (Some(&u), Some(&v)) = (end_to_node.get(&d), start_to_node.get(&a)) else {
                continue;
            };
            if u >= v {
                continue;
            }
            let already_exists = graph
                .edges
                .iter()
                .any(|e| e.kind == EdgeKind::Splice && e.from == u && e.to == v);
            if !already_exists {
                let edge_cov = novel_edge_cov_vec(graph, u, v, supp, n_samples);
                push_graph_edge(
                    graph,
                    GraphEdge {
                        id: graph.edges.len(),
                        from: u,
                        to: v,
                        kind: EdgeKind::Splice,
                        cov_per_sample: edge_cov,
                        eff_len: 1.0,
                        overhang_entropy: 0.5,
                        junc_canonical_logodds: canon,
                        junc_active_sample_frac: 1.0 / (n_samples as f32),
                        junc_support: supp,
                        junc_phasing_ratio: 0.0,
                    },
                );
            }
        }
    }

    // Add valid full-length TSS / non-internal-primed TES terminal edges ONLY for chains passing
    // both nascent 5'-truncation and nascent-TTZ internal-priming gates!
    for (idx, c) in chains.iter().enumerate() {
        let trunc_5p = is_5p_truncated[idx];
        let prime_3p = c.is_internal_priming_suspect;

        let (tss_pos, tes_pos) = match strand {
            Strand::Minus => (c.end, c.start),
            Strand::Plus | Strand::Unstranded => (c.start, c.end),
        };

        // 5' TSS nomination (strictly blocked for 5'-truncated cDNA fragments!).
        if !trunc_5p && c.five_prime_complete >= FIVE_PRIME_TRUNCATED_THRESH {
            if let Some(tss_nid) = find_node_for_tss(graph, tss_pos, strand) {
                let is_terminal_tss = !graph.edges.iter().any(|e| {
                    matches!(
                        e.kind,
                        EdgeKind::Splice | EdgeKind::Contiguous | EdgeKind::RetainedIntron
                    ) && match strand {
                        Strand::Minus => e.from == tss_nid,
                        Strand::Plus | Strand::Unstranded => e.to == tss_nid,
                    }
                });
                let ex_tss = match strand {
                    Strand::Minus => graph.exons[tss_nid].end,
                    Strand::Plus | Strand::Unstranded => graph.exons[tss_nid].start,
                };
                if ex_tss.abs_diff(tss_pos) <= 100
                    && (c.support >= 2.0 || (is_terminal_tss && c.support >= 1.0))
                    && (is_terminal_tss || c.five_prime_complete >= 0.50)
                {
                    graph.exons[tss_nid].is_tss_candidate = true;
                    let boosted_p_tss = if c.five_prime_complete >= 0.55 {
                        c.five_prime_complete.max(0.60)
                    } else {
                        0.75 * c.five_prime_complete
                    };
                    graph.exons[tss_nid].p_tss = graph.exons[tss_nid]
                        .p_tss
                        .max(boosted_p_tss.clamp(0.0, 1.0));
                    match strand {
                        Strand::Minus => ensure_exit_to_sink_edge(graph, tss_nid),
                        Strand::Plus | Strand::Unstranded => {
                            ensure_source_to_exon_edge(graph, tss_nid)
                        }
                    }
                }
            }
        }

        // 3' TES nomination (strictly blocked for internal poly(A)-priming suspect chains,
        // and requiring genuine cleavage support on non-terminal internal exons so 3'-broken
        // pre-trimmed PacBio reads never punch spurious internal ExonToSink holes in RNA graphs).
        if !prime_3p {
            if let Some(tes_nid) = find_node_for_tes(graph, tes_pos, strand) {
                let is_terminal_tes = !graph.edges.iter().any(|e| {
                    matches!(
                        e.kind,
                        EdgeKind::Splice | EdgeKind::Contiguous | EdgeKind::RetainedIntron
                    ) && match strand {
                        Strand::Minus => e.to == tes_nid,
                        Strand::Plus | Strand::Unstranded => e.from == tes_nid,
                    }
                });
                let ex_tes = match strand {
                    Strand::Minus => graph.exons[tes_nid].start,
                    Strand::Plus | Strand::Unstranded => graph.exons[tes_nid].end,
                };
                if ex_tes.abs_diff(tes_pos) <= 100 {
                    let (allow_tes, boost_p_tes) = if is_terminal_tes {
                        (c.polya_support >= 1.0 || c.support >= 1.0, 0.0f32)
                    } else {
                        let (_, local_ttz_drop) =
                            eval_local_nascent_ttz_drop(tes_pos, strand, graph, tile_group, calib);
                        let has_pas = fasta.is_some_and(|fa| {
                            has_upstream_pas_hexamer(fa, chrom_id, tes_pos, strand)
                        });
                        let ok = c.polya_support >= 1.0
                            || local_ttz_drop >= 0.40
                            || has_pas
                            || graph.exons[tes_nid].p_tes >= 0.50
                            || (c.support >= 5.0
                                && (!graph.has_nascent_locus || local_ttz_drop >= 0.20));
                        let boost = if c.polya_support >= 1.0 {
                            0.70
                        } else if local_ttz_drop >= 0.40 || (has_pas && c.support >= 2.0) {
                            0.60
                        } else {
                            0.0
                        };
                        (ok, boost)
                    };
                    if allow_tes {
                        graph.exons[tes_nid].is_tes_candidate = true;
                        if boost_p_tes > 0.0 {
                            graph.exons[tes_nid].p_tes =
                                graph.exons[tes_nid].p_tes.max(boost_p_tes);
                        } else if c.polya_support >= 1.0 {
                            graph.exons[tes_nid].p_tes = graph.exons[tes_nid].p_tes.max(0.70);
                        }
                        match strand {
                            Strand::Minus => ensure_source_to_exon_edge(graph, tes_nid),
                            Strand::Plus | Strand::Unstranded => {
                                ensure_exit_to_sink_edge(graph, tes_nid)
                            }
                        }
                    }
                }
            }
        }
    }

    // Stage 2 Hook 2.2a: Apply verified long-read 3' TES Bayes log-odds prior directly onto
    // matching ExonNode.p_tes values (passing genomic A-tract veto, rescued by nascent TTZ drop)
    // without altering graph edge topology.
    if strand != Strand::Unstranded && !graph.exons.is_empty() {
        let verified_clusters = extract_verified_lr_tes_clusters(tile_group, strand, calib, fasta);
        if !verified_clusters.is_empty() {
            for idx in 0..graph.exons.len() {
                let ex_tes = match strand {
                    Strand::Minus => graph.exons[idx].start,
                    Strand::Plus => graph.exons[idx].end,
                    Strand::Unstranded => continue,
                };
                let lo = verified_clusters.partition_point(|cl| cl.pos < ex_tes.saturating_sub(35));
                let hi =
                    verified_clusters.partition_point(|cl| cl.pos <= ex_tes.saturating_add(35));
                let mut best_delta = 0.0f32;
                for cl in &verified_clusters[lo..hi] {
                    if cl.is_atract_no_pas {
                        let (has_ttz, ttz_drop) =
                            eval_local_nascent_ttz_drop(cl.pos, strand, graph, tile_group, calib);
                        if !(has_ttz && ttz_drop >= 0.40) {
                            continue;
                        }
                    }
                    best_delta = best_delta.max(cl.log_odds_delta);
                }
                if best_delta > 0.0 {
                    let p_cur = graph.exons[idx].p_tes.clamp(0.05, 0.999);
                    let logit = (p_cur / (1.0 - p_cur)).ln();
                    graph.exons[idx].p_tes =
                        graph.exons[idx].p_tes.max(sigmoid(logit + best_delta));
                }
            }
        }
    }

    // Stage 2 Hook 2.2b: Snap / extend / trim outer hybrid 3' terminal exons to verified
    // non-internal-primed long-read 3' cleavage anchors (strictly clamped away from adjacent
    // exons & neighboring same-strand spliced SpliceGraphs so 0% fusions and 0% intron changes).
    snap_hybrid_terminal_tes_anchors(
        graph,
        chains,
        is_noisy_lr,
        neighbor_bounds,
        tile_group,
        calib,
        fasta,
        chrom_id,
    );
}

/// Snaps, extends (under-extended short-read 3' UTRs), or trims (readthrough-dragged 3' UTRs)
/// outer terminal 3' exon boundaries of a hybrid `SpliceGraph` onto verified non-internal-primed
/// long-read 3' cleavage modes, protecting `-G` guide ends, PAS-verified proximal ends, and
/// neighboring same-strand genes (`>= 100 bp` inter-locus buffer).
#[allow(clippy::too_many_arguments)]
fn snap_hybrid_terminal_tes_anchors(
    graph: &mut SpliceGraph,
    chains: &[LongReadChain],
    is_noisy_lr: bool,
    neighbor_bounds: (u32, u32),
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    let strand = graph.strand;
    if strand == Strand::Unstranded || graph.exons.is_empty() || chains.is_empty() {
        return;
    }

    let (safe_left, safe_right) = neighbor_bounds;
    let num_exons = graph.exons.len();

    // Never modify exact -G guide 3' TES coordinates.
    let guide_tes: BTreeSet<u32> = graph
        .guide_transcripts
        .iter()
        .map(|gt| match strand {
            Strand::Minus => gt.start,
            Strand::Plus | Strand::Unstranded => gt.end,
        })
        .collect();

    // Identify outer 3' terminal exons, contiguous 3' UTR chains, and splice-anchored boundaries.
    let mut has_downstream_edge = vec![false; num_exons];
    let mut has_upstream_splice = vec![false; num_exons];
    let mut has_splice_at_start = vec![false; num_exons];
    let mut has_splice_at_end = vec![false; num_exons];
    let mut has_tes_exit = vec![false; num_exons];
    let mut contig_prev: Vec<Option<usize>> = vec![None; num_exons];
    let mut contig_next: Vec<Option<usize>> = vec![None; num_exons];

    for e in &graph.edges {
        if e.kind == EdgeKind::ExonToSink && strand == Strand::Plus && e.from < num_exons {
            has_tes_exit[e.from] = true;
            continue;
        }
        if e.kind == EdgeKind::SourceToExon && strand == Strand::Minus && e.to < num_exons {
            has_tes_exit[e.to] = true;
            continue;
        }
        if e.from >= num_exons || e.to >= num_exons {
            continue;
        }
        match e.kind {
            EdgeKind::Splice | EdgeKind::Contiguous | EdgeKind::RetainedIntron => {
                if e.kind == EdgeKind::Splice {
                    has_splice_at_end[e.from] = true;
                    has_splice_at_start[e.to] = true;
                }
                match strand {
                    Strand::Plus => {
                        has_downstream_edge[e.from] = true;
                        if e.kind == EdgeKind::Splice {
                            has_upstream_splice[e.to] = true;
                        }
                    }
                    Strand::Minus => {
                        has_downstream_edge[e.to] = true;
                        if e.kind == EdgeKind::Splice {
                            has_upstream_splice[e.from] = true;
                        }
                    }
                    Strand::Unstranded => {}
                }
                if e.kind == EdgeKind::Contiguous {
                    contig_next[e.from] = Some(e.to);
                    contig_prev[e.to] = Some(e.from);
                }
            }
            EdgeKind::SourceToExon | EdgeKind::ExonToSink => {}
        }
    }

    let mut any_modified = false;

    for nid in 0..num_exons {
        if has_downstream_edge[nid] {
            continue;
        }
        let cur_tes = match strand {
            Strand::Plus => graph.exons[nid].end,
            Strand::Minus => graph.exons[nid].start,
            Strand::Unstranded => continue,
        };
        if guide_tes
            .range(cur_tes.saturating_sub(5)..=cur_tes.saturating_add(5))
            .next()
            .is_some()
        {
            continue;
        }

        // Trace back across contiguous segments to find the entire terminal 3' UTR exon chain
        // `[head, ..., nid]` (in biological 5'->3' order) and its upstream splice site (`utr_anchor`).
        let mut utr_chain: Vec<usize> = vec![nid];
        let mut head = nid;
        let mut steps = 0usize;
        while steps < num_exons {
            let prev = match strand {
                Strand::Plus => contig_prev[head],
                Strand::Minus => contig_next[head],
                Strand::Unstranded => None,
            };
            if let Some(p) = prev {
                head = p;
                utr_chain.push(head);
                steps += 1;
            } else {
                break;
            }
        }
        utr_chain.reverse(); // biological 5' -> 3' order: utr_chain[0] == head, last == nid
        let utr_is_spliced = has_upstream_splice[head];
        let utr_anchor = match strand {
            Strand::Plus => graph.exons[head].start,
            Strand::Minus => graph.exons[head].end,
            Strand::Unstranded => continue,
        };

        // Hard non-overlapping bounds `[min_tes, max_tes]` for `nid`'s outer 3' boundary.
        // IMPORTANT: neighbor / graph clamps ONLY restrict OUTWARD moves away from `cur_tes`
        // so a close neighbor never blocks an INWARD trim moving away from that neighbor!
        let (min_tes, max_tes, full_utr_min, full_utr_max) = match strand {
            Strand::Plus => {
                let min_t = graph.exons[nid].start.saturating_add(10);
                let max_graph = graph
                    .exons
                    .get(nid + 1)
                    .map(|e| e.start.saturating_sub(50).max(cur_tes))
                    .unwrap_or(u32::MAX);
                let max_nb = if safe_right < u32::MAX {
                    safe_right.saturating_sub(100).max(cur_tes)
                } else {
                    u32::MAX
                };
                let max_t = max_graph.min(max_nb).min(cur_tes.saturating_add(3000));
                (min_t, max_t, utr_anchor.saturating_add(10), max_t)
            }
            Strand::Minus => {
                let max_t = graph.exons[nid].end.saturating_sub(10);
                let min_graph = if nid > 0 {
                    graph.exons[nid - 1].end.saturating_add(50).min(cur_tes)
                } else {
                    0
                };
                let min_nb = if safe_left > 0 {
                    safe_left.saturating_add(100).min(cur_tes)
                } else {
                    0
                };
                let min_t = min_graph.max(min_nb).max(cur_tes.saturating_sub(3000));
                (min_t, max_t, min_t, utr_anchor.saturating_sub(10))
            }
            Strand::Unstranded => continue,
        };
        if full_utr_min >= full_utr_max {
            continue;
        }

        // Collect verified non-internal-primed long-read chains terminating on this terminal exon.
        let mut raw_tes: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
        for c in chains {
            if c.is_internal_priming_suspect || !strands_compatible(c.strand, strand) {
                continue;
            }
            let (matched, c_tes) = match strand {
                Strand::Plus => {
                    let last_acc = c.introns.last().map(|&(_, a)| a);
                    let m = if let Some(la) = last_acc {
                        la == utr_anchor
                    } else if !utr_is_spliced {
                        // Single-exon terminal node: require >=50 bp overlap.
                        let ov_s = c.start.max(utr_anchor);
                        let ov_e = c.end.min(cur_tes);
                        ov_e.saturating_sub(ov_s) >= 50
                    } else {
                        // Un-spliced 5'-truncated long read ending inside this terminal exon.
                        c.start >= utr_anchor && c.start < cur_tes && c.end > utr_anchor
                    };
                    (m, c.end)
                }
                Strand::Minus => {
                    let first_don = c.introns.first().map(|&(d, _)| d);
                    let m = if let Some(fd) = first_don {
                        fd == utr_anchor
                    } else if !utr_is_spliced {
                        let ov_s = c.start.max(cur_tes);
                        let ov_e = c.end.min(utr_anchor);
                        ov_e.saturating_sub(ov_s) >= 50
                    } else {
                        c.end <= utr_anchor && c.end > cur_tes && c.start < utr_anchor
                    };
                    (m, c.start)
                }
                Strand::Unstranded => (false, 0),
            };
            if !matched || c_tes < full_utr_min || c_tes > full_utr_max {
                continue;
            }

            // Refine clustered chain endpoint back to exact 1-bp long-read terminus mode (±35 bp).
            let mut pos = c_tes;
            if let Some((mp, _, _)) = find_exact_lr_tes_mode(tile_group, strand, c_tes, 35) {
                if mp >= full_utr_min && mp <= full_utr_max {
                    pos = mp;
                }
            }
            let entry = raw_tes.entry(pos).or_insert((0.0, 0.0));
            entry.0 += c.support;
            entry.1 += c.polya_support;
        }

        if raw_tes.is_empty() {
            continue;
        }

        // Cluster matched 3' termini within ±35 bp and apply strict A-tract internal-priming veto.
        struct CandTes {
            pos: u32,
            sup: f32,
            pa: f32,
            has_pas: bool,
            score: f32,
        }
        let modes = cluster_endpoint_modes(&raw_tes, 35);
        let mut cands: Vec<CandTes> = Vec::with_capacity(modes.len());
        for (mpos, msup, mpa) in modes {
            if mpos < full_utr_min || mpos > full_utr_max {
                continue;
            }
            // Pull exact polyA support at `mpos` in case chain clustering diluted it.
            let (eff_pos, eff_pa) = if let Some((exact_p, _, exact_pa)) =
                find_exact_lr_tes_mode(tile_group, strand, mpos, 25)
            {
                let p = if exact_p >= full_utr_min && exact_p <= full_utr_max {
                    exact_p
                } else {
                    mpos
                };
                (p, mpa.max(exact_pa))
            } else {
                (mpos, mpa)
            };

            let has_pas = fasta.is_some_and(|fa| {
                FastaPriors::polya_hexamer_logodds(Some(fa), chrom_id, eff_pos, strand) > 0.0
                    || has_upstream_pas_hexamer(fa, chrom_id, eff_pos, strand)
            });
            let has_atract = fasta
                .is_some_and(|fa| has_downstream_genomic_a_tract(fa, chrom_id, eff_pos, strand));
            if has_atract && !has_pas {
                let (has_ttz, ttz_drop) =
                    eval_local_nascent_ttz_drop(eff_pos, strand, graph, tile_group, calib);
                if !(has_ttz && ttz_drop >= 0.40) {
                    continue;
                }
            }
            let score = msup + 2.0 * eff_pa + if has_pas { 2.0 } else { 0.0 };
            cands.push(CandTes {
                pos: eff_pos,
                sup: msup,
                pa: eff_pa,
                has_pas,
                score,
            });
        }
        if cands.is_empty() {
            continue;
        }

        let min_local_sup = if is_noisy_lr { 3.0 } else { 2.0 };

        // 1) Snap internal contiguous APA segment boundaries (sharing no Splice edge) to exact
        //    1-bp verified LR cleavage modes within ±120 bp!
        if utr_chain.len() >= 2 {
            for w in utr_chain.windows(2) {
                let (seg, next_seg) = (w[0], w[1]);
                if !has_tes_exit[seg] {
                    continue;
                }
                let (seg_tes, splice_anchored, lo_lim, hi_lim) = match strand {
                    Strand::Plus => (
                        graph.exons[seg].end,
                        has_splice_at_end[seg] || has_splice_at_start[next_seg],
                        graph.exons[seg].start.saturating_add(10),
                        graph.exons[next_seg].end.saturating_sub(10),
                    ),
                    Strand::Minus => (
                        graph.exons[seg].start,
                        has_splice_at_start[seg] || has_splice_at_end[next_seg],
                        graph.exons[next_seg].start.saturating_add(10),
                        graph.exons[seg].end.saturating_sub(10),
                    ),
                    Strand::Unstranded => continue,
                };
                if splice_anchored
                    || lo_lim >= hi_lim
                    || guide_tes
                        .range(seg_tes.saturating_sub(5)..=seg_tes.saturating_add(5))
                        .next()
                        .is_some()
                {
                    continue;
                }
                let local_best = cands
                    .iter()
                    .filter(|c| {
                        c.pos >= lo_lim
                            && c.pos <= hi_lim
                            && c.pos.abs_diff(seg_tes) <= 120
                            && (c.pa >= 1.0
                                || c.sup >= min_local_sup
                                || (c.sup >= 2.0 && c.has_pas))
                    })
                    .max_by(|a, b| {
                        a.score
                            .total_cmp(&b.score)
                            .then_with(|| b.pos.abs_diff(seg_tes).cmp(&a.pos.abs_diff(seg_tes)))
                    });
                if let Some(lb) = local_best {
                    if lb.pos != seg_tes {
                        match strand {
                            Strand::Plus => {
                                graph.exons[seg].end = lb.pos;
                                graph.exons[next_seg].start = lb.pos;
                            }
                            Strand::Minus => {
                                graph.exons[seg].start = lb.pos;
                                graph.exons[next_seg].end = lb.pos;
                            }
                            Strand::Unstranded => {}
                        }
                        any_modified = true;
                    }
                    let delta = (0.85
                        + 0.75 * lb.sup.ln_1p()
                        + if lb.pa >= 1.0 { 1.0 } else { 0.0 }
                        + if lb.has_pas { 0.5 } else { 0.0 })
                    .min(3.2);
                    let p_cur = graph.exons[seg].p_tes.clamp(0.08, 0.999);
                    let logit = (p_cur / (1.0 - p_cur)).ln();
                    graph.exons[seg].p_tes = graph.exons[seg].p_tes.max(sigmoid(logit + delta));
                    graph.exons[seg].is_tes_candidate = true;
                }
            }
        }

        // 2) Now evaluate outer terminal node `nid` against verified candidates inside `[min_tes, max_tes]`.
        if min_tes >= max_tes {
            continue;
        }
        let outer_cands: Vec<&CandTes> = cands
            .iter()
            .filter(|c| c.pos >= min_tes && c.pos <= max_tes)
            .collect();
        if outer_cands.is_empty() {
            continue;
        }

        // Only canonical AATAAA/ATTAAA (>= 1.5 logodds) counts as a strong PAS protection on `cur_tes`
        // (weak AT-rich hexamers like TTTAAA occur randomly every ~400 bp and must not block 10+ read LR TES!).
        let cur_pas_lo = fasta.map_or(0.0, |fa| {
            FastaPriors::polya_hexamer_logodds(Some(fa), chrom_id, cur_tes, strand)
        });
        let cur_has_canon_pas = cur_pas_lo >= 1.5;
        let cur_lr_sup: f32 = outer_cands
            .iter()
            .filter(|c| c.pos.abs_diff(cur_tes) <= 50)
            .map(|c| c.sup)
            .sum();

        // Pick highest-scoring verified candidate in `[min_tes, max_tes]`.
        let best = *outer_cands
            .iter()
            .max_by(|a, b| {
                a.score
                    .total_cmp(&b.score)
                    .then_with(|| a.pa.total_cmp(&b.pa))
                    .then_with(|| a.sup.total_cmp(&b.sup))
                    .then_with(|| b.pos.abs_diff(cur_tes).cmp(&a.pos.abs_diff(cur_tes)))
                    .then_with(|| b.pos.cmp(&a.pos))
            })
            .unwrap();

        let dist = best.pos.abs_diff(cur_tes);
        if dist == 0 {
            // Even when already exact, boost p_tes if verified long reads agree!
            let delta = (0.8
                + 0.7 * best.sup.ln_1p()
                + if best.pa >= 1.0 { 1.0 } else { 0.0 }
                + if best.has_pas { 0.5 } else { 0.0 })
            .min(3.0);
            let p_cur = graph.exons[nid].p_tes.clamp(0.05, 0.999);
            let logit = (p_cur / (1.0 - p_cur)).ln();
            graph.exons[nid].p_tes = graph.exons[nid].p_tes.max(sigmoid(logit + delta));
            graph.exons[nid].is_tes_candidate = true;
            continue;
        }

        let is_outward = match strand {
            Strand::Plus => best.pos > cur_tes,
            Strand::Minus => best.pos < cur_tes,
            Strand::Unstranded => false,
        };
        let cur_verified_pas = cur_has_canon_pas && graph.exons[nid].p_tes >= 0.50;
        let cur_strong_pas = cur_has_canon_pas && graph.exons[nid].p_tes >= 0.75;
        let cur_strong_bn = graph.exons[nid].p_tes >= 0.60 || cur_pas_lo > 0.0;
        let best_is_verified = best.has_pas || best.pa >= 1.0;

        let downstream_lr_sup: f32 = outer_cands
            .iter()
            .filter(|c| match strand {
                Strand::Plus => c.pos > best.pos.saturating_add(50),
                Strand::Minus => c.pos.saturating_add(50) < best.pos,
                Strand::Unstranded => false,
            })
            .map(|c| c.sup)
            .sum();

        let apply_move = if dist <= 150 {
            let sup_ok =
                best.pa >= 1.0 || best.sup >= min_local_sup || (best.sup >= 2.0 && best.has_pas);
            if !is_outward {
                // Biological asymmetry: inward 30-150 bp shifts onto non-PAS/non-polyA clusters
                // often reflect 3'-trimmed long reads shortening a true sharp short-read TES!
                if cur_verified_pas {
                    best_is_verified
                        && (dist <= 35
                            || (cur_lr_sup < 1.0
                                && (best.pa >= 2.0 || (best.has_pas && best.sup >= 5.0))))
                        && downstream_lr_sup <= 0.15 * best.sup
                } else if cur_strong_bn && dist > 25 {
                    best_is_verified && sup_ok && downstream_lr_sup <= 0.15 * best.sup
                } else {
                    sup_ok && (cur_lr_sup < 1.0 || downstream_lr_sup <= 0.20 * best.sup)
                }
            } else if cur_verified_pas {
                if !best_is_verified || (dist > 50 && cur_strong_pas && cur_lr_sup >= 2.0) {
                    false
                } else {
                    sup_ok
                }
            } else {
                sup_ok
            }
        } else if is_outward {
            // Outward 3' UTR extension (151..=3000 bp) — hard-clamped >=100 bp from spliced neighbors!
            let far_ok = dist <= 2000 || best.pa >= 2.0 || (best.has_pas && best.sup >= 3.0);
            let sup_ok = (best.pa >= 1.0 && best.sup >= 2.0)
                || (best.has_pas && best.sup >= min_local_sup)
                || best.sup >= (if is_noisy_lr { 4.0 } else { 3.0 });
            let protect = if cur_verified_pas {
                if cur_lr_sup < 1.0 && (best.pa >= 2.0 || (best.has_pas && best.sup >= 5.0)) {
                    false
                } else {
                    !best_is_verified || (cur_lr_sup >= 2.0 && best.sup < 2.0 * cur_lr_sup)
                }
            } else {
                false
            };
            far_ok && sup_ok && !protect
        } else {
            // Inward 3' readthrough trim (151..=2500 bp) — require strict PAS/polyA verification
            // when `cur_tes` has any PAS signal, and almost zero LR extending past `best.pos`!
            let sup_ok = if cur_verified_pas {
                cur_lr_sup < 1.0 && (best.pa >= 2.0 || (best.has_pas && best.sup >= 6.0))
            } else {
                best.pa >= 1.0
                    || (best.has_pas && best.sup >= min_local_sup)
                    || best.sup >= (if is_noisy_lr { 5.0 } else { 4.0 })
            };
            dist <= 2500 && sup_ok && cur_lr_sup < 1.0 && downstream_lr_sup <= 0.12 * best.sup
        };

        if apply_move {
            match strand {
                Strand::Plus => graph.exons[nid].end = best.pos,
                Strand::Minus => graph.exons[nid].start = best.pos,
                Strand::Unstranded => {}
            }
            graph.exons[nid].is_tes_candidate = true;
            let delta = (0.85
                + 0.75 * best.sup.ln_1p()
                + if best.pa >= 1.0 { 1.0 } else { 0.0 }
                + if best.has_pas { 0.5 } else { 0.0 })
            .min(3.2);
            let p_cur = graph.exons[nid].p_tes.clamp(0.08, 0.999);
            let logit = (p_cur / (1.0 - p_cur)).ln();
            graph.exons[nid].p_tes = graph.exons[nid].p_tes.max(sigmoid(logit + delta));
            any_modified = true;
        }
    }

    if any_modified {
        if let Some(first) = graph.exons.first() {
            graph.start = first.start;
        }
        if let Some(last) = graph.exons.last() {
            graph.end = last.end;
        }
    }
}

fn novel_edge_cov_vec(
    graph: &SpliceGraph,
    u: usize,
    v: usize,
    lr_support: f32,
    n_samples: usize,
) -> Vec<f32> {
    let mut cov = vec![0.0f32; n_samples];
    let mut any_pos = false;
    for (s, slot) in cov.iter_mut().enumerate() {
        let cu = graph.exons[u].cov_per_sample.get(s).copied().unwrap_or(0.0);
        let cv = graph.exons[v].cov_per_sample.get(s).copied().unwrap_or(0.0);
        let flank = cu.max(cv);
        if flank > 0.0 {
            *slot = lr_support.min(flank).max(0.5);
            any_pos = true;
        }
    }
    if !any_pos && !cov.is_empty() {
        cov[0] = lr_support.max(1.0);
    }
    cov
}

fn push_graph_edge(graph: &mut SpliceGraph, edge: GraphEdge) {
    graph.edges.push(edge);
    if !graph.nascent_intron_rate_per_edge.is_empty() {
        let n_nasc = graph
            .nascent_intron_rate_per_edge
            .first()
            .map(|v| v.len())
            .unwrap_or(0);
        graph.nascent_intron_rate_per_edge.push(vec![0.0; n_nasc]);
    }
}

fn ensure_source_to_exon_edge(graph: &mut SpliceGraph, nid: usize) {
    let src = graph.source_node;
    let exists = graph
        .edges
        .iter()
        .any(|e| e.kind == EdgeKind::SourceToExon && e.from == src && e.to == nid);
    if !exists {
        let cov = graph.exons[nid].cov_per_sample.clone();
        push_graph_edge(
            graph,
            GraphEdge {
                id: graph.edges.len(),
                from: src,
                to: nid,
                kind: EdgeKind::SourceToExon,
                cov_per_sample: cov,
                eff_len: 1.0,
                overhang_entropy: 0.0,
                junc_canonical_logodds: 0.0,
                junc_active_sample_frac: 0.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            },
        );
    }
}

fn ensure_exit_to_sink_edge(graph: &mut SpliceGraph, nid: usize) {
    let snk = graph.sink_node;
    let exists = graph
        .edges
        .iter()
        .any(|e| e.kind == EdgeKind::ExonToSink && e.from == nid && e.to == snk);
    if !exists {
        let cov = graph.exons[nid].cov_per_sample.clone();
        push_graph_edge(
            graph,
            GraphEdge {
                id: graph.edges.len(),
                from: nid,
                to: snk,
                kind: EdgeKind::ExonToSink,
                cov_per_sample: cov,
                eff_len: 1.0,
                overhang_entropy: 0.0,
                junc_canonical_logodds: 0.0,
                junc_active_sample_frac: 0.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            },
        );
    }
}

/// Inserts missing long-read exon blocks and/or splits existing exon nodes at novel splice cuts
/// while preserving all existing edge IDs, `PhasedSubpath` edge indices, and per-node nascent vectors.
fn ensure_exon_nodes_and_remap(
    graph: &mut SpliceGraph,
    required_blocks: &[(u32, u32, f32)],
    required_donors: &BTreeSet<u32>,
    required_acceptors: &BTreeSet<u32>,
    n_samples: usize,
) {
    let existing_starts: BTreeSet<u32> = graph.exons.iter().map(|e| e.start).collect();
    let existing_ends: BTreeSet<u32> = graph.exons.iter().map(|e| e.end).collect();
    let all_present = required_donors.iter().all(|d| existing_ends.contains(d))
        && required_acceptors
            .iter()
            .all(|a| existing_starts.contains(a));
    if all_present {
        return;
    }

    let old_exons = graph.exons.clone();
    let old_src = graph.source_node;
    let old_snk = graph.sink_node;
    let old_tss_pause = graph.nascent_tss_pause_per_node.clone();
    let old_ttz_drop = graph.nascent_ttz_drop_per_node.clone();

    // Merge existing exon intervals with uncovered portions of `required_blocks`.
    let mut all_spans: Vec<(u32, u32)> = old_exons.iter().map(|e| (e.start, e.end)).collect();
    for &(bs, be, _) in required_blocks {
        if bs < be {
            all_spans.push((bs, be));
        }
    }
    all_spans.sort_unstable();
    let mut merged_islands: Vec<(u32, u32)> = Vec::new();
    for (s, e) in all_spans {
        if let Some(last) = merged_islands.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged_islands.push((s, e));
    }

    let mut all_cuts: BTreeSet<u32> = BTreeSet::new();
    for &d in required_donors {
        all_cuts.insert(d);
    }
    for &a in required_acceptors {
        all_cuts.insert(a);
    }
    for e in &old_exons {
        all_cuts.insert(e.start);
        all_cuts.insert(e.end);
    }

    let mut new_exons: Vec<ExonNode> = Vec::new();
    let mut new_tss_pause: Vec<f32> = Vec::new();
    let mut new_ttz_drop: Vec<f32> = Vec::new();
    // Map each old_node_id -> (leftmost_new_id, rightmost_new_id, vec of child new_ids)
    let mut old_to_children: Vec<Vec<usize>> = vec![Vec::new(); old_exons.len()];

    for (is, ie) in merged_islands {
        let mut pts = vec![is];
        for &c in all_cuts.range((is + 1)..ie) {
            pts.push(c);
        }
        pts.push(ie);
        for w in pts.windows(2) {
            let (es, ee) = (w[0], w[1]);
            if es >= ee {
                continue;
            }
            let new_id = new_exons.len();
            // Check if this segment came from an existing old ExonNode.
            if let Some(old_idx) = old_exons
                .iter()
                .position(|oe| oe.start <= es && ee <= oe.end)
            {
                let oe = &old_exons[old_idx];
                let mut node = oe.clone();
                node.id = new_id;
                node.start = es;
                node.end = ee;
                // Only preserve left/right candidate flags on the matching outer child segment.
                match graph.strand {
                    Strand::Minus => {
                        if ee != oe.end {
                            node.is_tss_candidate = false;
                            node.p_tss = 0.25;
                        }
                        if es != oe.start {
                            node.is_tes_candidate = false;
                            node.p_tes = 0.25;
                        }
                    }
                    Strand::Plus | Strand::Unstranded => {
                        if es != oe.start {
                            node.is_tss_candidate = false;
                            node.p_tss = 0.25;
                        }
                        if ee != oe.end {
                            node.is_tes_candidate = false;
                            node.p_tes = 0.25;
                        }
                    }
                }
                new_exons.push(node);
                old_to_children[old_idx].push(new_id);
                if !old_tss_pause.is_empty() {
                    new_tss_pause.push(old_tss_pause.get(old_idx).copied().unwrap_or(0.0));
                }
                if !old_ttz_drop.is_empty() {
                    new_ttz_drop.push(old_ttz_drop.get(old_idx).copied().unwrap_or(0.0));
                }
            } else {
                // Brand-new exon block rescued by high-support long reads.
                let lr_cov: f32 = required_blocks
                    .iter()
                    .filter(|&&(bs, be, _)| bs <= es && ee <= be)
                    .map(|&(_, _, supp)| supp)
                    .sum::<f32>()
                    .max(1.0);
                let mut cov = vec![0.0f32; n_samples];
                if !cov.is_empty() {
                    cov[0] = lr_cov;
                }
                new_exons.push(ExonNode {
                    id: new_id,
                    start: es,
                    end: ee,
                    is_tss_candidate: false,
                    is_tes_candidate: false,
                    p_tss: 0.25,
                    p_tes: 0.25,
                    cov_per_sample: cov,
                    cov_cv_per_sample: vec![0.0; n_samples],
                    adj_intron_cov_per_sample: vec![0.0; n_samples],
                });
                if !old_tss_pause.is_empty() {
                    new_tss_pause.push(0.0);
                }
                if !old_ttz_drop.is_empty() {
                    new_ttz_drop.push(0.0);
                }
            }
        }
    }

    let new_src = new_exons.len();
    let new_snk = new_exons.len() + 1;

    // Remap all existing edges IN PLACE so existing edge IDs and PhasedSubpath indices stay intact!
    for e in &mut graph.edges {
        e.from = if e.from == old_src {
            new_src
        } else if e.from == old_snk {
            new_snk
        } else {
            // Outgoing edges from an exon leave its rightmost child segment.
            *old_to_children[e.from].last().unwrap_or(&e.from)
        };
        e.to = if e.to == old_src {
            new_src
        } else if e.to == old_snk {
            new_snk
        } else {
            // Incoming edges into an exon enter its leftmost child segment.
            *old_to_children[e.to].first().unwrap_or(&e.to)
        };
    }

    // Add Contiguous edges linking split children of any old ExonNode that was subdivided.
    for (old_idx, children) in old_to_children.iter().enumerate() {
        for w in children.windows(2) {
            let (u, v) = (w[0], w[1]);
            let already = graph
                .edges
                .iter()
                .any(|e| e.kind == EdgeKind::Contiguous && e.from == u && e.to == v);
            if !already {
                let cov = old_exons[old_idx].cov_per_sample.clone();
                push_graph_edge(
                    graph,
                    GraphEdge {
                        id: graph.edges.len(),
                        from: u,
                        to: v,
                        kind: EdgeKind::Contiguous,
                        cov_per_sample: cov,
                        eff_len: 1.0,
                        overhang_entropy: 0.0,
                        junc_canonical_logodds: 0.0,
                        junc_active_sample_frac: 0.0,
                        junc_support: 0.0,
                        junc_phasing_ratio: 0.0,
                    },
                );
            }
        }
    }

    // Also add Contiguous edges across boundaries where a rescued long-read block extends an
    // existing exon into an adjacent newly created segment.
    for i in 0..new_exons.len().saturating_sub(1) {
        if new_exons[i].end == new_exons[i + 1].start {
            let bpos = new_exons[i].end;
            let span_supp: f32 = required_blocks
                .iter()
                .filter(|&&(bs, be, _)| bs < bpos && bpos < be)
                .map(|&(_, _, supp)| supp)
                .sum();
            if span_supp > 0.0 {
                let already = graph
                    .edges
                    .iter()
                    .any(|e| e.kind == EdgeKind::Contiguous && e.from == i && e.to == i + 1);
                if !already {
                    let mut cov = vec![0.0f32; n_samples];
                    if !cov.is_empty() {
                        cov[0] = span_supp;
                    }
                    push_graph_edge(
                        graph,
                        GraphEdge {
                            id: graph.edges.len(),
                            from: i,
                            to: i + 1,
                            kind: EdgeKind::Contiguous,
                            cov_per_sample: cov,
                            eff_len: 1.0,
                            overhang_entropy: 0.0,
                            junc_canonical_logodds: 0.0,
                            junc_active_sample_frac: 0.0,
                            junc_support: 0.0,
                            junc_phasing_ratio: 0.0,
                        },
                    );
                }
            }
        }
    }

    graph.start = new_exons.first().map(|e| e.start).unwrap_or(graph.start);
    graph.end = new_exons.last().map(|e| e.end).unwrap_or(graph.end);
    graph.source_node = new_src;
    graph.sink_node = new_snk;
    graph.exons = new_exons;
    if !old_tss_pause.is_empty() {
        graph.nascent_tss_pause_per_node = new_tss_pause;
    }
    if !old_ttz_drop.is_empty() {
        graph.nascent_ttz_drop_per_node = new_ttz_drop;
    }
}

fn emit_long_read_phased_subpaths(
    graph: &mut SpliceGraph,
    chains: &[LongReadChain],
    n_samples: usize,
    calib: &CohortCalibration,
) {
    let mut junc_to_eid: HashMap<(u32, u32), usize> = HashMap::new();
    for e in &graph.edges {
        if e.kind == EdgeKind::Splice && e.from < graph.exons.len() && e.to < graph.exons.len() {
            let d = graph.exons[e.from].end;
            let a = graph.exons[e.to].start;
            junc_to_eid.insert((d, a), e.id);
        }
    }

    if junc_to_eid.is_empty() {
        return;
    }

    let mut aggregated: BTreeMap<SmallVec<[usize; 6]>, (f32, u32)> = BTreeMap::new();
    for c in chains {
        if c.introns.len() < 2 {
            continue;
        }
        let mut edge_seq: SmallVec<[usize; 6]> = SmallVec::with_capacity(c.introns.len());
        let mut ok = true;
        let mut prev_to: Option<usize> = None;
        for &(d, a) in &c.introns {
            let Some(&eid) = junc_to_eid.get(&(d, a)) else {
                ok = false;
                break;
            };
            let ef = graph.edges[eid].from;
            let et = graph.edges[eid].to;
            if let Some(pt) = prev_to {
                if pt > ef {
                    ok = false;
                    break;
                }
            }
            edge_seq.push(eid);
            prev_to = Some(et);
        }
        if !ok || edge_seq.len() < 2 {
            continue;
        }

        // Internal spliced exonic span between the first and last splice junctions.
        let expected_span_bp: u32 = c
            .introns
            .windows(2)
            .map(|w| w[1].0.saturating_sub(w[0].1))
            .fold(0u32, |acc, x| acc.saturating_add(x));

        let entry = aggregated
            .entry(edge_seq)
            .or_insert((0.0, expected_span_bp));
        entry.0 += c.support;
        entry.1 = entry.1.max(expected_span_bp);
    }

    if aggregated.is_empty() {
        return;
    }

    let is_pure_lr = calib.num_rna() == 0;
    let mut lr_phased_per_edge: HashMap<usize, f32> = HashMap::new();

    for (edge_seq, (lr_support, expected_span_bp)) in aggregated {
        let mut counts_per_sample = vec![0.0f32; n_samples];
        if is_pure_lr {
            counts_per_sample.fill(lr_support);
        } else {
            // Partial long-read cohort integration: project long-read phasing onto each RNA
            // sample that expresses all junctions of this chain, capped by the sample's own
            // bottleneck junction coverage so silent samples are never polluted.
            let mut any_expressed = false;
            for (s, slot) in counts_per_sample.iter_mut().enumerate() {
                let min_edge_cov = edge_seq
                    .iter()
                    .map(|&eid| {
                        graph.edges[eid]
                            .cov_per_sample
                            .get(s)
                            .copied()
                            .unwrap_or(0.0)
                    })
                    .fold(f32::INFINITY, f32::min);
                if min_edge_cov.is_finite() && min_edge_cov > 0.0 {
                    *slot = lr_support.min(min_edge_cov).max(min_edge_cov.min(1.0));
                    any_expressed = true;
                }
            }
            if !any_expressed && !counts_per_sample.is_empty() {
                counts_per_sample[0] = lr_support;
            }
        }

        for &eid in &edge_seq {
            *lr_phased_per_edge.entry(eid).or_insert(0.0) += lr_support;
        }

        graph.phased_subpaths.push(PhasedSubpath {
            edge_seq,
            counts_per_sample,
            is_gapped: false,
            is_long_read: true,
            is_snv_phased: false,
            expected_span_bp,
        });
    }

    // Update `junc_phasing_ratio` on covered splice edges.
    for e in &mut graph.edges {
        if e.kind == EdgeKind::Splice {
            if let Some(&lr_ph) = lr_phased_per_edge.get(&e.id) {
                if e.junc_support > 0.0 {
                    let ratio = (lr_ph / e.junc_support).clamp(0.0, 1.0);
                    e.junc_phasing_ratio = e.junc_phasing_ratio.max(ratio);
                } else {
                    e.junc_phasing_ratio = 1.0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::solve_nmf_flow;
    use crate::sketch::NascentTileBuilder;
    use crate::types::{
        ChromRegistry, LongReadCalibration, LongReadTileSketch, NascentCalibration,
        NascentPolarity, NascentResolution, RnaCalibration, StrandMode,
    };
    use smallvec::smallvec;
    use std::io::Write;
    use tempfile::TempDir;

    fn make_fasta_store(seq: &[u8]) -> (TempDir, FastaStore) {
        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("ref.fa");
        let fai_path = dir.path().join("ref.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(
                f,
                "chr1\t{}\t6\t{}\t{}",
                seq.len(),
                seq.len(),
                seq.len() + 1
            )
            .unwrap();
        }
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", seq.len() as u32);
        let store = FastaStore::open_with_registry(&fa_path, &reg).unwrap();
        (dir, store)
    }

    fn make_exon(
        id: usize,
        start: u32,
        end: u32,
        covs: Vec<f32>,
        p_tss: f32,
        p_tes: f32,
    ) -> ExonNode {
        let n = covs.len();
        ExonNode {
            id,
            start,
            end,
            is_tss_candidate: p_tss >= 0.5,
            is_tes_candidate: p_tes >= 0.5,
            p_tss,
            p_tes,
            cov_per_sample: covs,
            cov_cv_per_sample: vec![0.1; n],
            adj_intron_cov_per_sample: vec![0.0; n],
        }
    }

    fn make_edge(id: usize, from: usize, to: usize, kind: EdgeKind, covs: Vec<f32>) -> GraphEdge {
        let supp: f32 = covs.iter().sum();
        GraphEdge {
            id,
            from,
            to,
            kind,
            cov_per_sample: covs,
            eff_len: 1.0,
            overhang_entropy: 0.7,
            junc_canonical_logodds: if kind == EdgeKind::Splice { 2.5 } else { 0.0 },
            junc_active_sample_frac: 1.0,
            junc_support: if kind == EdgeKind::Splice { supp } else { 0.0 },
            junc_phasing_ratio: 0.0,
        }
    }

    fn make_3exon_graph(strand: Strand) -> SpliceGraph {
        let exons = vec![
            make_exon(0, 100, 200, vec![20.0], 0.85, 0.1),
            make_exon(1, 500, 600, vec![20.0], 0.1, 0.1),
            make_exon(2, 900, 1000, vec![20.0], 0.1, 0.85),
        ];
        let src = 3;
        let snk = 4;
        let edges = vec![
            make_edge(0, src, 0, EdgeKind::SourceToExon, vec![20.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
            make_edge(2, 1, 2, EdgeKind::Splice, vec![20.0]),
            make_edge(3, 2, snk, EdgeKind::ExonToSink, vec![20.0]),
        ];
        SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1000,
            strand,
            source_node: src,
            sink_node: snk,
            exons,
            edges,
            has_nascent_locus: true,
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        }
    }

    #[test]
    fn ont_jittered_splice_junctions_snap_exactly_to_short_read_and_canonical_fasta() {
        // 1) Short-read snapping (±8 bp jitter collapses multiple ONT reads to exact SR splice coords)
        let mut graph = make_3exon_graph(Strand::Plus);
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            ..Default::default()
        });
        calib.long_reads.push(LongReadCalibration::default());

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // Jittered by +7 / -8 on intron 1, -6 / +8 on intron 2
                    LongReadChain {
                        start: 105,
                        end: 995,
                        strand: Strand::Plus,
                        introns: smallvec![(207, 492), (594, 908)],
                        support: 3.0,
                        polya_support: 2.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Differently jittered ONT read (-4 / +5 on intron 1, +3 / -4 on intron 2)
                    LongReadChain {
                        start: 102,
                        end: 998,
                        strand: Strand::Plus,
                        introns: smallvec![(196, 505), (603, 896)],
                        support: 4.0,
                        polya_support: 1.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        fuse_long_reads_into_graph(&mut graph, &tg, &calib, None, 0);

        // Both jittered ONT reads snapped to exact [(200, 500), (600, 900)] and collapsed to support=7!
        assert_eq!(graph.long_read_chains.len(), 1);
        assert_eq!(
            graph.long_read_chains[0].introns.as_slice(),
            &[(200, 500), (600, 900)]
        );
        assert!((graph.long_read_chains[0].support - 7.0).abs() < 1e-5);
        assert_eq!(graph.phased_subpaths.len(), 1);
        assert!(graph.phased_subpaths[0].is_long_read);
        assert!(!graph.phased_subpaths[0].is_gapped);
        assert_eq!(graph.phased_subpaths[0].edge_seq.as_slice(), &[1, 2]);
        assert_eq!(graph.phased_subpaths[0].expected_span_bp, 100);

        // 2) FASTA canonical GT-AG motif snapping without short-read edges (+ and - strand!)
        let mut seq = vec![b'C'; 2000];
        // Plus GT-AG intron at [300, 700)
        seq[300..302].copy_from_slice(b"GT");
        seq[698..700].copy_from_slice(b"AG");
        // Minus GT-AG intron (CT..AC on + reference) at [1100, 1500)
        seq[1100..1102].copy_from_slice(b"CT");
        seq[1498..1500].copy_from_slice(b"AC");
        let (_dir, fa) = make_fasta_store(&seq);

        // +8 bp donor jitter, -7 bp acceptor jitter -> snaps exactly to (300, 700)
        assert_eq!(
            snap_intron_coords(308, 693, Strand::Plus, &[], Some(&fa), 0),
            (300, 700)
        );
        // Minus strand -6 bp donor jitter, +8 bp acceptor jitter -> snaps exactly to (1100, 1500)
        assert_eq!(
            snap_intron_coords(1094, 1508, Strand::Minus, &[], Some(&fa), 0),
            (1100, 1500)
        );
    }

    #[test]
    fn nascent_tss_pause_distinguishes_full_length_vs_5p_truncated_vs_alt_promoter() {
        // 4-exon gene E0[100..200] -> E1[400..500] -> E2[700..800] -> E3[1000..1100]
        // Strong nascent Pol II TSS pause at E0 (9.0), ZERO pause at E1 (0.05),
        // and genuine alt internal promoter pause at E2 (6.0)!
        let build_base = || {
            let exons = vec![
                make_exon(0, 100, 200, vec![25.0], 0.9, 0.1),
                make_exon(1, 400, 500, vec![25.0], 0.1, 0.1),
                make_exon(2, 700, 800, vec![25.0], 0.1, 0.1),
                make_exon(3, 1000, 1100, vec![25.0], 0.1, 0.9),
            ];
            let src = 4;
            let snk = 5;
            let edges = vec![
                make_edge(0, src, 0, EdgeKind::SourceToExon, vec![25.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![25.0]),
                make_edge(2, 1, 2, EdgeKind::Splice, vec![25.0]),
                make_edge(3, 2, 3, EdgeKind::Splice, vec![25.0]),
                make_edge(4, 3, snk, EdgeKind::ExonToSink, vec![25.0]),
            ];
            SpliceGraph {
                chrom_id: 0,
                start: 100,
                end: 1100,
                strand: Strand::Plus,
                source_node: src,
                sink_node: snk,
                exons,
                edges,
                has_nascent_locus: true,
                locus_bg_per_sample: vec![0.05],
                nascent_tss_pause_per_node: vec![9.0, 0.05, 6.0, 0.05],
                ..Default::default()
            }
        };

        let mut graph = build_base();
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // Full-length chain starting at E0
                    LongReadChain {
                        start: 100,
                        end: 1100,
                        strand: Strand::Plus,
                        introns: smallvec![(200, 400), (500, 700), (800, 1000)],
                        support: 10.0,
                        polya_support: 0.0, // Pre-trimmed PacBio!
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // 5'-truncated cDNA fragment starting at E1 (no nascent pause!)
                    LongReadChain {
                        start: 410,
                        end: 1100,
                        strand: Strand::Plus,
                        introns: smallvec![(500, 700), (800, 1000)],
                        support: 5.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Genuine internal alternative promoter starting at E2 (strong nascent pause=6.0!)
                    LongReadChain {
                        start: 700,
                        end: 1100,
                        strand: Strand::Plus,
                        introns: smallvec![(800, 1000)],
                        support: 6.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        fuse_long_reads_into_graph(&mut graph, &tg, &calib, None, 0);

        assert_eq!(graph.long_read_chains.len(), 3);
        let full = graph
            .long_read_chains
            .iter()
            .find(|c| c.start == 100)
            .unwrap();
        let trunc = graph
            .long_read_chains
            .iter()
            .find(|c| c.start == 410)
            .unwrap();
        let alt_prom = graph
            .long_read_chains
            .iter()
            .find(|c| c.start == 700)
            .unwrap();

        assert!(
            full.five_prime_complete >= 0.75,
            "full-length chain should have high 5' completeness, got {}",
            full.five_prime_complete
        );
        assert!(
            trunc.five_prime_complete < 0.35,
            "5'-truncated fragment without nascent pause must score low, got {}",
            trunc.five_prime_complete
        );
        assert!(
            alt_prom.five_prime_complete >= 0.65,
            "internal alt promoter WITH nascent pause must score high, got {}",
            alt_prom.five_prime_complete
        );

        // Truncated chain at E1 MUST NOT create a spurious SourceToExon edge to node 1!
        assert!(
            !graph
                .edges
                .iter()
                .any(|e| e.kind == EdgeKind::SourceToExon && e.to == 1),
            "5'-truncated fragment must NOT create SourceToExon at E1"
        );
        // Genuine internal alt promoter at E2 SHOULD receive a valid SourceToExon edge!
        assert!(
            graph
                .edges
                .iter()
                .any(|e| e.kind == EdgeKind::SourceToExon && e.to == 2),
            "nascent-paused internal alt promoter at E2 should get SourceToExon"
        );
        // Truncated chain STILL contributes its internal junction phasing [e2, e3]!
        assert!(
            graph
                .phased_subpaths
                .iter()
                .any(|ps| ps.is_long_read && ps.edge_seq.as_slice() == [2, 3]),
            "truncated chain should still contribute internal junction phasing"
        );
    }

    #[test]
    fn nascent_ttz_and_pas_gate_internal_polya_priming_rejection_on_plus_and_minus() {
        // Genomic sequence (2000 bp) with:
        // - Site A at pos 600 (+): downstream A-tract [600..610) = AAAAAAAAAA, NO upstream PAS
        // - Site B at pos 1000 (+): downstream A-tract [1000..1010) = AAAAAAAAAA, WITH upstream AATAAA at 978..984
        // - Minus site C at pos 500 (-): upstream (left) T-tract [490..500) = TTTTTTTTTT, NO downstream (+right) TTTATT
        let mut seq = vec![b'C'; 2000];
        seq[600..610].copy_from_slice(b"AAAAAAAAAA");
        seq[978..984].copy_from_slice(b"AATAAA");
        seq[1000..1010].copy_from_slice(b"AAAAAAAAAA");
        seq[490..500].copy_from_slice(b"TTTTTTTTTT");
        let (_dir, fa) = make_fasta_store(&seq);

        assert!(has_downstream_genomic_a_tract(&fa, 0, 600, Strand::Plus));
        assert!(!has_upstream_pas_hexamer(&fa, 0, 600, Strand::Plus));
        assert!(has_downstream_genomic_a_tract(&fa, 0, 1000, Strand::Plus));
        assert!(has_upstream_pas_hexamer(&fa, 0, 1000, Strand::Plus));
        assert!(has_downstream_genomic_a_tract(&fa, 0, 500, Strand::Minus));
        assert!(!has_upstream_pas_hexamer(&fa, 0, 500, Strand::Minus));

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        // Case 1 (+): E1 ends at 600 (genomic A-tract, no PAS, NO nascent TTZ drop = 0.05) -> REJECTED!
        //             E2 ends at 1000 (genomic A-tract, WITH upstream AATAAA) -> ACCEPTED!
        let mut g_reject = make_3exon_graph(Strand::Plus);
        g_reject.nascent_ttz_drop_per_node = vec![0.0, 0.05, 0.85];
        let tg_plus = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // Internal-primed chain stopping at E1 (600)
                    LongReadChain {
                        start: 100,
                        end: 600,
                        strand: Strand::Plus,
                        introns: smallvec![(200, 500)],
                        support: 6.0,
                        polya_support: 4.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Full-length chain ending at E2 (1000) with upstream AATAAA
                    LongReadChain {
                        start: 100,
                        end: 1000,
                        strand: Strand::Plus,
                        introns: smallvec![(200, 500), (600, 900)],
                        support: 8.0,
                        polya_support: 5.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        fuse_long_reads_into_graph(&mut g_reject, &tg_plus, &calib, Some(&fa), 0);

        let ip_chain = g_reject
            .long_read_chains
            .iter()
            .find(|c| c.end == 600)
            .unwrap();
        let true_chain = g_reject
            .long_read_chains
            .iter()
            .find(|c| c.end == 1000)
            .unwrap();
        assert!(ip_chain.is_internal_priming_suspect);
        assert!(!true_chain.is_internal_priming_suspect);
        assert!(
            !g_reject
                .edges
                .iter()
                .any(|e| e.kind == EdgeKind::ExonToSink && e.from == 1),
            "internal-primed chain must NOT create spurious ExonToSink edge at E1"
        );

        // Case 2 (+): Same genomic A-tract at 600 without PAS, BUT strong nascent TTZ drop = 0.85 -> RESCUED!
        let mut g_rescue = make_3exon_graph(Strand::Plus);
        g_rescue.nascent_ttz_drop_per_node = vec![0.0, 0.85, 0.85];
        fuse_long_reads_into_graph(&mut g_rescue, &tg_plus, &calib, Some(&fa), 0);

        let rescued_chain = g_rescue
            .long_read_chains
            .iter()
            .find(|c| c.end == 600)
            .unwrap();
        assert!(
            !rescued_chain.is_internal_priming_suspect,
            "nascent TTZ cleavage drop must rescue genuine APA near genomic A-tract"
        );
        assert!(
            g_rescue
                .edges
                .iter()
                .any(|e| e.kind == EdgeKind::ExonToSink && e.from == 1),
            "rescued APA chain should add valid ExonToSink edge at E1"
        );

        // Case 3 (-): Minus strand internal priming at pos 500 (genomic T-tract [490..500), no TTTATT, low TTZ)
        // must NOT create spurious SourceToExon (3' TES on minus strand!) at E1!
        let mut g_minus = make_3exon_graph(Strand::Minus);
        g_minus.nascent_ttz_drop_per_node = vec![0.85, 0.05, 0.0];
        let tg_minus = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![LongReadChain {
                    start: 500,
                    end: 1000,
                    strand: Strand::Minus,
                    introns: smallvec![(600, 900)],
                    support: 6.0,
                    polya_support: 4.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        fuse_long_reads_into_graph(&mut g_minus, &tg_minus, &calib, Some(&fa), 0);
        assert!(g_minus.long_read_chains[0].is_internal_priming_suspect);
        assert!(
            !g_minus
                .edges
                .iter()
                .any(|e| e.kind == EdgeKind::SourceToExon && e.to == 1),
            "minus-strand internal priming must NOT add spurious SourceToExon TES edge at E1"
        );
    }

    #[test]
    fn partial_long_read_cohort_phases_2_bubble_gene_through_nmf_flow_without_polluting_silent_sample(
    ) {
        // Classic 2-bubble gene separated by a 1.2 kb constitutive exon E3 (unphaseable by short reads!):
        //   E0 (0: 100..200) -> Bubble 1: E1A (1: 400..500) | E1B (2: 600..700)
        //                    -> E3 (3: 1000..2200)
        //                    -> Bubble 2: E4A (4: 2500..2600) | E4B (5: 2700..2800)
        //                    -> E5 (6: 3100..3200)
        // Sample 0 expresses Isoform A (E0-E1A-E3-E4A-E5) & Isoform B (E0-E1B-E3-E4B-E5) at EQUAL 20x/20x!
        // Sample 1 is SILENT (0x) at this locus -> must remain 0.0 on long-read PhasedSubpath!
        let exons = vec![
            make_exon(0, 100, 200, vec![40.0, 0.0], 0.9, 0.1),
            make_exon(1, 400, 500, vec![20.0, 0.0], 0.1, 0.1),
            make_exon(2, 600, 700, vec![20.0, 0.0], 0.1, 0.1),
            make_exon(3, 1000, 2200, vec![40.0, 0.0], 0.1, 0.1),
            make_exon(4, 2500, 2600, vec![20.0, 0.0], 0.1, 0.1),
            make_exon(5, 2700, 2800, vec![20.0, 0.0], 0.1, 0.1),
            make_exon(6, 3100, 3200, vec![40.0, 0.0], 0.1, 0.9),
        ];
        let src = 7;
        let snk = 8;
        let edges = vec![
            make_edge(0, src, 0, EdgeKind::SourceToExon, vec![40.0, 0.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0, 0.0]), // 200..400
            make_edge(2, 0, 2, EdgeKind::Splice, vec![20.0, 0.0]), // 200..600
            make_edge(3, 1, 3, EdgeKind::Splice, vec![20.0, 0.0]), // 500..1000
            make_edge(4, 2, 3, EdgeKind::Splice, vec![20.0, 0.0]), // 700..1000
            make_edge(5, 3, 4, EdgeKind::Splice, vec![20.0, 0.0]), // 2200..2500
            make_edge(6, 3, 5, EdgeKind::Splice, vec![20.0, 0.0]), // 2200..2700
            make_edge(7, 4, 6, EdgeKind::Splice, vec![20.0, 0.0]), // 2600..3100
            make_edge(8, 5, 6, EdgeKind::Splice, vec![20.0, 0.0]), // 2800..3100
            make_edge(9, 6, snk, EdgeKind::ExonToSink, vec![40.0, 0.0]),
        ];
        let mut graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 3200,
            strand: Strand::Plus,
            source_node: src,
            sink_node: snk,
            exons,
            edges,
            locus_bg_per_sample: vec![0.05, 0.05],
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 5000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    LongReadChain {
                        start: 100,
                        end: 3200,
                        strand: Strand::Plus,
                        introns: smallvec![(200, 400), (500, 1000), (2200, 2500), (2600, 3100)],
                        support: 15.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    LongReadChain {
                        start: 100,
                        end: 3200,
                        strand: Strand::Plus,
                        introns: smallvec![(200, 600), (700, 1000), (2200, 2700), (2800, 3100)],
                        support: 15.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        fuse_long_reads_into_graph(&mut graph, &tg, &calib, None, 0);

        assert_eq!(graph.phased_subpaths.len(), 2);
        for ps in &graph.phased_subpaths {
            assert!(ps.is_long_read);
            assert!(!ps.is_gapped);
            assert!(ps.counts_per_sample[0] > 0.0);
            assert_eq!(
                ps.counts_per_sample[1], 0.0,
                "silent RNA sample 1 must stay 0.0 on long-read phased subpath"
            );
        }

        let cands = solve_nmf_flow(&graph, &calib);
        let intron_sets: Vec<Vec<(u32, u32)>> = cands.iter().map(|c| c.introns.clone()).collect();
        let iso_a = vec![(200, 400), (500, 1000), (2200, 2500), (2600, 3100)];
        let iso_b = vec![(200, 600), (700, 1000), (2200, 2700), (2800, 3100)];
        assert!(
            intron_sets.contains(&iso_a),
            "expected Isoform A in {intron_sets:?}"
        );
        assert!(
            intron_sets.contains(&iso_b),
            "expected Isoform B in {intron_sets:?}"
        );
        // Zero chimeric crossovers!
        let cross_ab = vec![(200, 400), (500, 1000), (2200, 2700), (2800, 3100)];
        let cross_ba = vec![(200, 600), (700, 1000), (2200, 2500), (2600, 3100)];
        assert!(!intron_sets.contains(&cross_ab));
        assert!(!intron_sets.contains(&cross_ba));
    }

    #[test]
    fn hybrid_rescues_missing_canonical_exon_and_pure_long_read_nascent_mode_builds_valid_graph() {
        // 1) Hybrid mode: short-read graph has E0 [100..200) -> E2 [800..900), missing middle exon [400..500)!
        let mut seq = vec![b'C'; 1500];
        seq[200..202].copy_from_slice(b"GT");
        seq[398..400].copy_from_slice(b"AG");
        seq[500..502].copy_from_slice(b"GT");
        seq[798..800].copy_from_slice(b"AG");
        let (_dir, fa) = make_fasta_store(&seq);

        let exons = vec![
            make_exon(0, 100, 200, vec![10.0], 0.9, 0.1),
            make_exon(1, 800, 900, vec![10.0], 0.1, 0.9),
        ];
        let edges = vec![
            make_edge(0, 2, 0, EdgeKind::SourceToExon, vec![10.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![10.0]),
            make_edge(2, 1, 3, EdgeKind::ExonToSink, vec![10.0]),
        ];
        let mut graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 900,
            strand: Strand::Plus,
            source_node: 2,
            sink_node: 3,
            exons,
            edges,
            locus_bg_per_sample: vec![0.05],
            nascent_tss_pause_per_node: vec![5.0, 0.1],
            nascent_ttz_drop_per_node: vec![0.0, 0.8],
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 1500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![LongReadChain {
                    start: 100,
                    end: 900,
                    strand: Strand::Plus,
                    introns: smallvec![(200, 400), (500, 800)],
                    support: 5.0,
                    polya_support: 3.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                }],
                ..Default::default()
            }],
            ..Default::default()
        };

        fuse_long_reads_into_graph(&mut graph, &tg, &calib, Some(&fa), 0);

        assert_eq!(graph.exons.len(), 3);
        assert_eq!(
            graph
                .exons
                .iter()
                .map(|e| (e.start, e.end))
                .collect::<Vec<_>>(),
            vec![(100, 200), (400, 500), (800, 900)]
        );
        assert_eq!(graph.source_node, 3);
        assert_eq!(graph.sink_node, 4);
        assert_eq!(graph.nascent_tss_pause_per_node.len(), 3);
        assert_eq!(graph.nascent_ttz_drop_per_node.len(), 3);
        assert!(graph
            .phased_subpaths
            .iter()
            .any(|ps| ps.is_long_read && ps.edge_seq.len() == 2));

        // 2) Pure long-read + nascent mode (zero RNA samples!)
        let mut nasc_builder = NascentTileBuilder::new(0);
        nasc_builder.ingest_nascent_track_intervals(
            0,
            Strand::Plus,
            &[(100, 220, 12.0), (220, 900, 3.0)],
        );
        let (nasc_tiles, _) = nasc_builder.finish();
        let tg_pure = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 1500,
            tile_indices: vec![0],
            rna_samples: vec![],
            nascent_samples: vec![nasc_tiles[0].2.clone()],
            long_read_samples: tg.long_read_samples.clone(),
        };
        let pure_calib = CohortCalibration {
            rna: vec![],
            nascent: vec![NascentCalibration {
                sample_name: "pro0".into(),
                polarity: NascentPolarity::PairedTrack,
                resolution: NascentResolution::FragmentBody,
                noise_floor: 0.1,
                active_uq_norm: 1.0,
                total_signal: 100.0,
            }],
            long_reads: vec![LongReadCalibration::default()],
            ..Default::default()
        };

        let pure_graphs = build_long_read_splice_graphs(&tg_pure, &[], &pure_calib, Some(&fa));
        assert_eq!(pure_graphs.len(), 1);
        let pg = &pure_graphs[0];
        assert_eq!(pg.exons.len(), 3);
        assert!(pg.has_nascent_locus);
        assert!(pg.long_read_chains[0].five_prime_complete >= 0.70);
        let pure_cands = solve_nmf_flow(pg, &pure_calib);
        assert_eq!(pure_cands.len(), 1);
        assert_eq!(pure_cands[0].introns, vec![(200, 400), (500, 800)]);
    }

    #[test]
    fn intronic_island_receives_zero_clones_and_multi_graph_assigns_each_chain_once() {
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        // Main 3-exon gene: E0[100..200) -> E1[1000..1100) -> E2[2000..2100)
        let main_graph = || {
            let exons = vec![
                make_exon(0, 100, 200, vec![25.0], 0.9, 0.1),
                make_exon(1, 1000, 1100, vec![25.0], 0.1, 0.1),
                make_exon(2, 2000, 2100, vec![25.0], 0.1, 0.9),
            ];
            let edges = vec![
                make_edge(0, 3, 0, EdgeKind::SourceToExon, vec![25.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![25.0]),
                make_edge(2, 1, 2, EdgeKind::Splice, vec![25.0]),
                make_edge(3, 2, 4, EdgeKind::ExonToSink, vec![25.0]),
            ];
            SpliceGraph {
                chrom_id: 0,
                start: 100,
                end: 2100,
                strand: Strand::Plus,
                source_node: 3,
                sink_node: 4,
                exons,
                edges,
                locus_bg_per_sample: vec![0.05],
                ..Default::default()
            }
        };

        // Tiny unspliced intronic pre-mRNA island [400..650) deep inside intron (200, 1000)!
        let intronic_island = || SpliceGraph {
            chrom_id: 0,
            start: 400,
            end: 650,
            strand: Strand::Plus,
            source_node: 1,
            sink_node: 2,
            exons: vec![make_exon(0, 400, 650, vec![2.0], 0.2, 0.2)],
            edges: vec![
                make_edge(0, 1, 0, EdgeKind::SourceToExon, vec![2.0]),
                make_edge(1, 0, 2, EdgeKind::ExonToSink, vec![2.0]),
            ],
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };

        // Overlapping neighbor spliced locus sharing exon [2000..2100) only (0 shared introns).
        let neighbor_graph = || {
            let exons = vec![
                make_exon(0, 2000, 2100, vec![10.0], 0.8, 0.1),
                make_exon(1, 2500, 2600, vec![10.0], 0.1, 0.8),
            ];
            let edges = vec![
                make_edge(0, 2, 0, EdgeKind::SourceToExon, vec![10.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![10.0]),
                make_edge(2, 1, 3, EdgeKind::ExonToSink, vec![10.0]),
            ];
            SpliceGraph {
                chrom_id: 0,
                start: 2000,
                end: 2600,
                strand: Strand::Plus,
                source_node: 2,
                sink_node: 3,
                exons,
                edges,
                locus_bg_per_sample: vec![0.05],
                ..Default::default()
            }
        };

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 3000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![LongReadChain {
                    start: 100,
                    end: 2100,
                    strand: Strand::Plus,
                    introns: smallvec![(200, 1000), (1100, 2000)],
                    support: 10.0,
                    polya_support: 0.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                }],
                ..Default::default()
            }],
            ..Default::default()
        };

        // 1) Direct single-graph call on intronic island must inject 0 chains and 0 exons!
        let mut island_only = intronic_island();
        fuse_long_reads_into_graph(&mut island_only, &tg, &calib, None, 0);
        assert!(
            island_only.long_read_chains.is_empty(),
            "intronic island must receive 0 long-read chains"
        );
        assert_eq!(island_only.exons.len(), 1);
        assert_eq!(island_only.edges.len(), 2);

        // 2) Cohort multi-graph fusion must assign the chain EXCLUSIVELY to `main_graph` (0 clones!).
        let mut graphs = vec![intronic_island(), main_graph(), neighbor_graph()];
        fuse_long_reads_into_graphs(&mut graphs, &tg, &calib, None, 0);

        assert!(graphs[0].long_read_chains.is_empty());
        assert_eq!(graphs[0].exons.len(), 1);
        assert_eq!(graphs[1].long_read_chains.len(), 1);
        assert_eq!(graphs[1].phased_subpaths.len(), 1);
        assert!(
            graphs[2].long_read_chains.is_empty(),
            "neighbor graph with 0 shared introns must not receive a duplicate clone"
        );
        let total_chains: usize = graphs.iter().map(|g| g.long_read_chains.len()).sum();
        assert_eq!(total_chains, 1);
    }

    #[test]
    fn hybrid_novel_intron_threshold_blocks_low_support_artifacts_and_admits_3read_canonical() {
        // Reference with canonical GT-AG for exon [400..500) and non-canonical AA-TT for exon [600..660).
        let mut seq = vec![b'C'; 1500];
        seq[200..202].copy_from_slice(b"GT");
        seq[398..400].copy_from_slice(b"AG");
        seq[500..502].copy_from_slice(b"GT");
        seq[798..800].copy_from_slice(b"AG");
        seq[600..602].copy_from_slice(b"AA");
        seq[658..660].copy_from_slice(b"TT");
        let (_dir, fa) = make_fasta_store(&seq);

        let make_sr_graph = || {
            let exons = vec![
                make_exon(0, 100, 200, vec![20.0], 0.9, 0.1),
                make_exon(1, 800, 900, vec![20.0], 0.1, 0.9),
            ];
            let edges = vec![
                make_edge(0, 2, 0, EdgeKind::SourceToExon, vec![20.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
                make_edge(2, 1, 3, EdgeKind::ExonToSink, vec![20.0]),
            ];
            SpliceGraph {
                chrom_id: 0,
                start: 100,
                end: 900,
                strand: Strand::Plus,
                source_node: 2,
                sink_node: 3,
                exons,
                edges,
                locus_bg_per_sample: vec![0.05],
                ..Default::default()
            }
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        let run_with_chain = |introns: SmallVec<[(u32, u32); 6]>, supp: f32| -> SpliceGraph {
            let mut g = make_sr_graph();
            let tg = TileGroup {
                chrom_id: 0,
                start: 0,
                end: 1500,
                tile_indices: vec![0],
                long_read_samples: vec![LongReadTileSketch {
                    chains: vec![LongReadChain {
                        start: 100,
                        end: 900,
                        strand: Strand::Plus,
                        introns,
                        support: supp,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            };
            fuse_long_reads_into_graph(&mut g, &tg, &calib, Some(&fa), 0);
            g
        };

        // 1-read and 2-read canonical novel introns must NOT fragment or inject into short-read graph!
        let g1 = run_with_chain(smallvec![(200, 400), (500, 800)], 1.0);
        assert_eq!(
            g1.exons.len(),
            2,
            "1-read novel intron must NOT be injected"
        );
        let g2 = run_with_chain(smallvec![(200, 400), (500, 800)], 2.0);
        assert_eq!(
            g2.exons.len(),
            2,
            "2-read novel intron must NOT be injected"
        );

        // >= 3-read canonical GT-AG novel intron IS admitted!
        let g3 = run_with_chain(smallvec![(200, 400), (500, 800)], 3.0);
        assert_eq!(
            g3.exons.len(),
            3,
            "3-read canonical novel intron must be admitted"
        );
        assert!(g3
            .phased_subpaths
            .iter()
            .any(|ps| ps.is_long_read && ps.edge_seq.len() == 2));

        // 5-read non-canonical novel intron is REJECTED (< 8.0), while 8-read non-canonical IS admitted!
        let g_nc5 = run_with_chain(smallvec![(200, 600), (660, 800)], 5.0);
        assert_eq!(
            g_nc5.exons.len(),
            2,
            "5-read non-canonical novel intron must be rejected (< 8.0)"
        );
        let g_nc8 = run_with_chain(smallvec![(200, 600), (660, 800)], 8.0);
        assert_eq!(
            g_nc8.exons.len(),
            3,
            "8-read non-canonical novel intron must be admitted (>= 8.0)"
        );
    }

    #[test]
    fn non_pas_five_read_internal_tes_rescued_when_not_primed() {
        // Internal exon 1 (400..700) has outgoing splice to exon 2 (900..1100), weak p_tes = 0.30,
        // no polyA tail, and no nascent locus: 5-read non-primed long read terminating at 700
        // must nominate exon 1 as an APA TES candidate.
        let exons = vec![
            make_exon(0, 100, 200, vec![20.0], 0.9, 0.1),
            make_exon(1, 400, 700, vec![20.0], 0.1, 0.30),
            make_exon(2, 900, 1100, vec![12.0], 0.1, 0.9),
        ];
        let edges = vec![
            make_edge(0, 3, 0, EdgeKind::SourceToExon, vec![20.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
            make_edge(2, 1, 2, EdgeKind::Splice, vec![12.0]),
            make_edge(3, 2, 4, EdgeKind::ExonToSink, vec![12.0]),
        ];
        let mut g = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1100,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 1500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![LongReadChain {
                    start: 100,
                    end: 700,
                    strand: Strand::Plus,
                    introns: smallvec![(200, 400)],
                    support: 5.0,
                    polya_support: 0.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                }],
                ..Default::default()
            }],
            ..Default::default()
        };

        fuse_long_reads_into_graph(&mut g, &tg, &calib, None, 0);
        assert!(
            g.exons[1].is_tes_candidate,
            "5-read non-primed long read ending at internal exon without PAS must nominate TES"
        );
        assert!(
            g.edges
                .iter()
                .any(|e| e.kind == EdgeKind::ExonToSink && e.from == 1 && e.to == g.sink_node),
            "ExonToSink must be added for rescued 5-read internal TES"
        );
    }

    #[test]
    fn noisy_ont_standalone_clusters_jitter_blocks_unstranded_dups_and_separates_nested_genes() {
        // Reference with:
        // - Host gene (+) introns: (200, 1500), (1600, 1900) — canonical GT-AG
        // - Nested same-strand gene (+) inside host intron (200, 1500): intron (600, 900) — canonical GT-AG
        // - Spurious 8-bp minimap2 micro-exon stub at (40..48) -> (48, 120)
        let mut seq = vec![b'C'; 2500];
        for &(d, a) in &[(200usize, 1500usize), (1600, 1900), (600, 900), (48, 120)] {
            seq[d..d + 2].copy_from_slice(b"GT");
            seq[a - 2..a].copy_from_slice(b"AG");
        }
        let (_dir, fa) = make_fasta_store(&seq);

        let mut noisy_calib = CohortCalibration::default();
        noisy_calib.long_reads.push(LongReadCalibration {
            sample_name: "ont".into(),
            read_count: 10_000,
            mean_error_rate: 0.03,
            mean_indel_rate: 0.025,
            junc_singleton_frac: 0.65,
            junc_jitter_frac: 0.18,
            ..Default::default()
        });

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // 4 exact host reads + 2 jittered (±7 bp) host reads -> collapse to 6!
                    LongReadChain {
                        start: 100,
                        end: 2100,
                        strand: Strand::Plus,
                        introns: smallvec![(200, 1500), (1600, 1900)],
                        support: 4.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    LongReadChain {
                        start: 105,
                        end: 2105,
                        strand: Strand::Plus,
                        introns: smallvec![(207, 1493), (1594, 1906)],
                        support: 2.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // 2 reads with spurious 8-bp outer stub (40..48) -> intron (48, 120) must be trimmed!
                    LongReadChain {
                        start: 40,
                        end: 2100,
                        strand: Strand::Plus,
                        introns: smallvec![(48, 120), (200, 1500), (1600, 1900)],
                        support: 2.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Nested same-strand gene inside host intron (200, 1500)!
                    LongReadChain {
                        start: 500,
                        end: 1100,
                        strand: Strand::Plus,
                        introns: smallvec![(600, 900)],
                        support: 5.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Single-read non-canonical ONT noise -> must be filtered!
                    LongReadChain {
                        start: 100,
                        end: 2100,
                        strand: Strand::Plus,
                        introns: smallvec![(250, 1400)],
                        support: 1.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Overlapping unspliced unstranded reads -> must NOT spawn a `.`-strand ghost graph!
                    LongReadChain {
                        start: 150,
                        end: 500,
                        strand: Strand::Unstranded,
                        introns: smallvec![],
                        support: 20.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        let graphs = build_long_read_splice_graphs(&tg, &[], &noisy_calib, Some(&fa));
        // Must yield EXACTLY 2 distinct Plus-strand graphs (host + nested), ZERO Unstranded ghosts!
        assert_eq!(
            graphs.len(),
            2,
            "expected 2 separated Plus graphs, got {}",
            graphs.len()
        );
        assert!(graphs.iter().all(|g| g.strand == Strand::Plus));

        let host = graphs.iter().find(|g| g.end > 1900).unwrap();
        let nested = graphs.iter().find(|g| g.end <= 1200).unwrap();

        // Host graph must have exact canonical introns [(200, 1500), (1600, 1900)] and NO 8-bp stub (48, 120)!
        let host_juncs: Vec<(u32, u32)> = host
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Splice)
            .map(|e| (host.exons[e.from].end, host.exons[e.to].start))
            .collect();
        assert_eq!(host_juncs, vec![(200, 1500), (1600, 1900)]);

        // Nested graph cleanly separated with intron (600, 900)!
        let nested_juncs: Vec<(u32, u32)> = nested
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Splice)
            .map(|e| (nested.exons[e.from].end, nested.exons[e.to].start))
            .collect();
        assert_eq!(nested_juncs, vec![(600, 900)]);
    }

    #[test]
    fn hybrid_terminal_tes_snaps_extends_across_utr_gap_protects_pas_and_clamps_neighbor() {
        // Reference (6000 bp):
        // - Gene A (+): E0[100..200) -> E1[500..900) (short-read under-extended; true PAS AATAAA at 1475, TES 1500!)
        // - Coverage-gap UTR sliver (+): [1000..1450) (0 splice edges; subsumed when Gene A extends to 1500!)
        // - Neighbor spliced Gene B (+): [2200..2400) -> [2700..3000) (canonical AATAAA at 2975, TES 3000)
        // - Gene C (+): [3500..3600) -> [4000..4300), but LR wants to extend to 5000 while Neighbor D starts at 4700 -> clamped!
        let mut seq = vec![b'C'; 6000];
        seq[1475..1481].copy_from_slice(b"AATAAA");
        seq[2975..2981].copy_from_slice(b"AATAAA");
        let (_dir, fa) = make_fasta_store(&seq);

        let gene_a = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 900,
            strand: Strand::Plus,
            source_node: 2,
            sink_node: 3,
            exons: vec![
                make_exon(0, 100, 200, vec![20.0], 0.9, 0.1),
                make_exon(1, 500, 900, vec![20.0], 0.1, 0.35),
            ],
            edges: vec![
                make_edge(0, 2, 0, EdgeKind::SourceToExon, vec![20.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
                make_edge(2, 1, 3, EdgeKind::ExonToSink, vec![20.0]),
            ],
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let utr_sliver = SpliceGraph {
            chrom_id: 0,
            start: 1000,
            end: 1450,
            strand: Strand::Plus,
            source_node: 1,
            sink_node: 2,
            exons: vec![make_exon(0, 1000, 1450, vec![10.0], 0.3, 0.4)],
            edges: vec![
                make_edge(0, 1, 0, EdgeKind::SourceToExon, vec![10.0]),
                make_edge(1, 0, 2, EdgeKind::ExonToSink, vec![10.0]),
            ],
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let gene_b = SpliceGraph {
            chrom_id: 0,
            start: 2200,
            end: 3000,
            strand: Strand::Plus,
            source_node: 2,
            sink_node: 3,
            exons: vec![
                make_exon(0, 2200, 2400, vec![20.0], 0.9, 0.1),
                make_exon(1, 2700, 3000, vec![20.0], 0.1, 0.85), // PAS-verified TES at 3000!
            ],
            edges: vec![
                make_edge(0, 2, 0, EdgeKind::SourceToExon, vec![20.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
                make_edge(2, 1, 3, EdgeKind::ExonToSink, vec![20.0]),
            ],
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let gene_c = SpliceGraph {
            chrom_id: 0,
            start: 3500,
            end: 4300,
            strand: Strand::Plus,
            source_node: 2,
            sink_node: 3,
            exons: vec![
                make_exon(0, 3500, 3600, vec![20.0], 0.9, 0.1),
                make_exon(1, 4000, 4300, vec![20.0], 0.1, 0.35),
            ],
            edges: vec![
                make_edge(0, 2, 0, EdgeKind::SourceToExon, vec![20.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
                make_edge(2, 1, 3, EdgeKind::ExonToSink, vec![20.0]),
            ],
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let neighbor_d = SpliceGraph {
            chrom_id: 0,
            start: 4700,
            end: 5500,
            strand: Strand::Plus,
            source_node: 2,
            sink_node: 3,
            exons: vec![
                make_exon(0, 4700, 4900, vec![20.0], 0.9, 0.1),
                make_exon(1, 5200, 5500, vec![20.0], 0.1, 0.85),
            ],
            edges: vec![
                make_edge(0, 2, 0, EdgeKind::SourceToExon, vec![20.0]),
                make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
                make_edge(2, 1, 3, EdgeKind::ExonToSink, vec![20.0]),
            ],
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 6000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // Gene A: 6 verified poly(A) reads ending at 1500 (past UTR gap sliver!)
                    LongReadChain {
                        start: 100,
                        end: 1500,
                        strand: Strand::Plus,
                        introns: smallvec![(200, 500)],
                        support: 6.0,
                        polya_support: 4.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Gene B: 3 clipped non-PAS reads ending 80 bp inward at 2920 -> MUST NOT break PAS TES 3000!
                    LongReadChain {
                        start: 2200,
                        end: 2920,
                        strand: Strand::Plus,
                        introns: smallvec![(2400, 2700)],
                        support: 3.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Gene C: readthrough LR ending at 5000 (past neighbor_d start 4700!) -> MUST NOT cross 4600!
                    LongReadChain {
                        start: 3500,
                        end: 5000,
                        strand: Strand::Plus,
                        introns: smallvec![(3600, 4000)],
                        support: 5.0,
                        polya_support: 2.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                tes_ends: vec![(1499, Strand::Plus, 6.0), (2919, Strand::Plus, 3.0)],
                polya_tes_ends: vec![(1499, Strand::Plus, 4.0)],
                ..Default::default()
            }],
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        calib.long_reads.push(LongReadCalibration::default());

        let mut graphs = vec![gene_a, utr_sliver, gene_b, gene_c, neighbor_d];
        fuse_long_reads_into_graphs(&mut graphs, &tg, &calib, Some(&fa), 0);

        // 1) Gene A extended cleanly to exact 1500 (AATAAA + polyA), retiring subsumed UTR sliver!
        assert_eq!(graphs[0].exons[1].end, 1500);
        assert_eq!(graphs[0].end, 1500);
        assert!(graphs[0].exons[1].p_tes > 0.85);
        assert!(
            graphs[1].edges.is_empty(),
            "subsumed coverage-gap UTR sliver must be retired"
        );

        // 2) Gene B's canonical PAS TES at 3000 protected from 80 bp inward non-PAS shift!
        assert_eq!(graphs[2].exons[1].end, 3000);

        // 3) Gene C blocked from fusing into neighbor_d (remains 4300, strictly < 4600)!
        assert_eq!(graphs[3].exons[1].end, 4300);
    }

    #[test]
    fn pure_long_read_ct_ac_antisense_flip_and_noncanon_local_depth_guard() {
        // Reference (8000 bp) filled with 'C' so no accidental GT/AG pairs exist near test sites:
        // - Locus 1 (Minus gene aligned as Plus CT-AC): introns (500, 900) & (1100, 1500) are CT..AC!
        // - Locus 2 (Plus canonical gene at 200x): canonical GT-AG (3200, 3600), canonical 1-read
        //   GT-AG alt intron (3200, 3800), plus non-canonical TG-CC artifact (3250, 3550) at 2x
        //   (1.0% of 200x local flanking depth -> pruned by 1.5% guard!).
        // - Locus 3 (corrupted non-canonical web): TG-CC (5200, 5600) with GT at 5204 & AG at 5596
        //   within ±12 bp — under `has_noncanon_noise`, must NOT hallucinate fake GT-AG!
        let mut seq = vec![b'C'; 8000];
        // Minus gene CT..AC on forward strand (= GT..AG on Minus!)
        seq[500..502].copy_from_slice(b"CT");
        seq[898..900].copy_from_slice(b"AC");
        seq[1100..1102].copy_from_slice(b"CT");
        seq[1498..1500].copy_from_slice(b"AC");
        // Plus gene canonical GT..AG
        seq[3200..3202].copy_from_slice(b"GT");
        seq[3598..3600].copy_from_slice(b"AG");
        seq[3798..3800].copy_from_slice(b"AG");
        // Non-canonical TG..CC inside Locus 2
        seq[3250..3252].copy_from_slice(b"TG");
        seq[3548..3550].copy_from_slice(b"CC");
        // Non-canonical TG..CC at Locus 3 with decoy nearby GT..AG at ±4 bp
        seq[5200..5202].copy_from_slice(b"TG");
        seq[5598..5600].copy_from_slice(b"CC");
        seq[5204..5206].copy_from_slice(b"GT");
        seq[5594..5596].copy_from_slice(b"AG");
        let (_dir, fa) = make_fasta_store(&seq);

        // 1) Corrupted HEYA8_PacBio-style library (has_noncanon_noise + has_antisense_contam):
        let mut bad_calib = CohortCalibration::default();
        bad_calib.long_reads.push(LongReadCalibration {
            read_count: 10_000,
            mean_indel_rate: 0.002,
            noncanon_junc_frac: 0.45,
            antisense_flip_junc_frac: 0.15,
            ..Default::default()
        });
        let tg_bad = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 8000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // Mis-oriented Plus chain whose introns are CT-AC -> must flip to Minus!
                    LongReadChain {
                        start: 300,
                        end: 1700,
                        strand: Strand::Plus,
                        introns: smallvec![(500, 900), (1100, 1500)],
                        support: 10.0,
                        polya_support: 4.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Low-support TG-CC artifact near decoy GT..AG -> must NOT be hallucinated!
                    LongReadChain {
                        start: 5000,
                        end: 5800,
                        strand: Strand::Plus,
                        introns: smallvec![(5200, 5600)],
                        support: 3.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let bad_graphs = build_long_read_splice_graphs(&tg_bad, &[], &bad_calib, Some(&fa));
        assert_eq!(
            bad_graphs.len(),
            1,
            "flipped CT-AC gene kept on Minus; TG-CC decoy pruned without hallucinating GT-AG"
        );
        assert_eq!(bad_graphs[0].strand, Strand::Minus);
        assert!(bad_graphs[0].is_pure_long_read);
        assert!(
            bad_graphs[0]
                .long_read_chains
                .iter()
                .all(|c| c.polya_support == 0.0),
            "flipped chain must clear stale wrong-strand polya_support"
        );

        // 2) Clean PacBio HiFi library: 100% canonical recall (1-read GT-AG kept!) while 2-read
        //    non-canonical TG-CC (< 1.5% of 200x local flanking depth) is pruned!
        let mut clean_calib = CohortCalibration::default();
        clean_calib.long_reads.push(LongReadCalibration {
            read_count: 10_000,
            mean_indel_rate: 0.002,
            ..Default::default()
        });
        let tg_clean = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 8000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    LongReadChain {
                        start: 3000,
                        end: 4000,
                        strand: Strand::Plus,
                        introns: smallvec![(3200, 3600)],
                        support: 200.0,
                        polya_support: 50.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Clean 1-read canonical GT-AG alternative isoform -> MUST BE PRESERVED!
                    LongReadChain {
                        start: 3000,
                        end: 4000,
                        strand: Strand::Plus,
                        introns: smallvec![(3200, 3800)],
                        support: 1.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // 2-read non-canonical TG-CC (1.0% of 200x flanking depth < 1.5%) -> PRUNED!
                    LongReadChain {
                        start: 3000,
                        end: 4000,
                        strand: Strand::Plus,
                        introns: smallvec![(3250, 3550)],
                        support: 2.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let clean_graphs = build_long_read_splice_graphs(&tg_clean, &[], &clean_calib, Some(&fa));
        assert_eq!(clean_graphs.len(), 1);
        let juncs: Vec<(u32, u32)> = clean_graphs[0]
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Splice)
            .map(|e| {
                (
                    clean_graphs[0].exons[e.from].end,
                    clean_graphs[0].exons[e.to].start,
                )
            })
            .collect();
        assert_eq!(juncs, vec![(3200, 3600), (3200, 3800)]);
    }

    #[test]
    fn pure_long_read_confident_se_recovery_and_intronic_junk_rejection() {
        // Reference (12,000 bp) filled with 'C':
        // - SE1 (Plus, 500..1500): unoriented cDNA (2 Plus polyA + 25 unstranded reads), AATAAA at 1475
        // - SE2 (Minus, 2500..3500): intergenic unstranded (30 unstranded reads), Minus PAS TTATTT at 2520
        // - SE3 (Plus, 4500..5500): dominant SE (80 unspliced Plus reads + 2 noisy spliced reads), AATAAA at 5475
        // - Spliced host gene (Plus, 6500..9000): GT-AG intron (6800, 8600) at 50x, with intronic
        //   debris SE (7200..7800, 4 reads) inside intron -> MUST BE REJECTED!
        // - Short debris (Plus, 9500..9620, 120 bp, 20 reads) -> MUST BE REJECTED (< 200 bp)!
        // - Genomic A-tract priming without PAS (Plus, 10200..11000, 15 reads, AAAAAAAAAA at 11000) -> REJECTED!
        let mut seq = vec![b'C'; 12_000];
        seq[1475..1481].copy_from_slice(b"AATAAA");
        seq[2520..2526].copy_from_slice(b"TTTATT"); // revcomp(AATAAA) = TTTATT on Minus!
        seq[5475..5481].copy_from_slice(b"AATAAA");
        seq[4700..4702].copy_from_slice(b"GT");
        seq[5198..5200].copy_from_slice(b"AG");
        seq[6800..6802].copy_from_slice(b"GT");
        seq[8598..8600].copy_from_slice(b"AG");
        seq[11_000..11_010].copy_from_slice(b"AAAAAAAAAA");
        let (_dir, fa) = make_fasta_store(&seq);

        let mut noisy_calib = CohortCalibration::default();
        noisy_calib.long_reads.push(LongReadCalibration {
            read_count: 10_000,
            mean_indel_rate: 0.025,
            junc_jitter_frac: 0.15,
            ..Default::default()
        });

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 12_000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // SE1: 2 polyA-oriented Plus reads + 25 unstranded cDNA reads -> pooled onto Plus!
                    LongReadChain {
                        start: 500,
                        end: 1500,
                        strand: Strand::Plus,
                        introns: smallvec![],
                        support: 2.0,
                        polya_support: 2.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    LongReadChain {
                        start: 505,
                        end: 1500,
                        strand: Strand::Unstranded,
                        introns: smallvec![],
                        support: 25.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // SE2: 30 intergenic unstranded reads -> oriented to Minus via exclusive PAS!
                    LongReadChain {
                        start: 2500,
                        end: 3500,
                        strand: Strand::Unstranded,
                        introns: smallvec![],
                        support: 30.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // SE3: dominant SE (80 reads) overlapping 2 noisy spliced reads -> SE survives!
                    LongReadChain {
                        start: 4500,
                        end: 5500,
                        strand: Strand::Plus,
                        introns: smallvec![],
                        support: 80.0,
                        polya_support: 5.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    LongReadChain {
                        start: 4500,
                        end: 5500,
                        strand: Strand::Plus,
                        introns: smallvec![(4700, 5200)],
                        support: 2.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Host spliced gene (50x) + intronic pre-mRNA debris (4x inside intron)
                    LongReadChain {
                        start: 6500,
                        end: 9000,
                        strand: Strand::Plus,
                        introns: smallvec![(6800, 8600)],
                        support: 50.0,
                        polya_support: 10.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    LongReadChain {
                        start: 7200,
                        end: 7800,
                        strand: Strand::Plus,
                        introns: smallvec![],
                        support: 4.0,
                        polya_support: 0.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Short <200 bp debris -> REJECTED!
                    LongReadChain {
                        start: 9500,
                        end: 9620,
                        strand: Strand::Plus,
                        introns: smallvec![],
                        support: 20.0,
                        polya_support: 2.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                    // Genomic A-tract internal priming without PAS -> REJECTED!
                    LongReadChain {
                        start: 10_200,
                        end: 11_000,
                        strand: Strand::Plus,
                        introns: smallvec![],
                        support: 15.0,
                        polya_support: 5.0,
                        five_prime_complete: 1.0,
                        is_internal_priming_suspect: false,
                    },
                ],
                polya_tes_ends: vec![(1499, Strand::Plus, 2.0), (5499, Strand::Plus, 5.0)],
                ..Default::default()
            }],
            ..Default::default()
        };

        let graphs = build_long_read_splice_graphs(&tg, &[], &noisy_calib, Some(&fa));
        let se_graphs: Vec<&SpliceGraph> = graphs
            .iter()
            .filter(|g| !g.edges.iter().any(|e| e.kind == EdgeKind::Splice))
            .collect();
        assert_eq!(
            se_graphs.len(),
            3,
            "expected exactly 3 confident SE loci (SE1, SE2, SE3), got {:?}",
            se_graphs
                .iter()
                .map(|g| (g.start, g.end, g.strand))
                .collect::<Vec<_>>()
        );
        // SE1 absorbed all 27 reads onto Plus and populated SE boundary features!
        let se1 = se_graphs.iter().find(|g| g.start < 1000).unwrap();
        assert_eq!(se1.strand, Strand::Plus);
        assert!(se1.is_pure_long_read);
        assert!((se1.exons[0].cov_per_sample[0] - 27.0).abs() < 1e-3);
        assert_eq!(se1.exon_upstream_5p_cov.len(), se1.exons.len());
        assert_eq!(se1.exon_first100_5p_cov.len(), se1.exons.len());
        assert_eq!(se1.exon_polya_clip_3p.len(), se1.exons.len());
        assert!(se1.exon_polya_clip_3p[0][0] >= 2.0);
        // SE2 oriented cleanly to Minus via exclusive canonical PAS!
        let se2 = se_graphs
            .iter()
            .find(|g| g.start >= 2400 && g.end <= 3600)
            .unwrap();
        assert_eq!(se2.strand, Strand::Minus);
        // SE3 survived 2 overlapping noisy spliced reads!
        assert!(se_graphs
            .iter()
            .any(|g| g.start >= 4400 && g.end <= 5600 && g.strand == Strand::Plus));
        // Intronic debris, <200 bp debris, and genomic A-tract priming were all rejected!
        assert!(!se_graphs.iter().any(|g| g.start >= 7000));
    }

    #[test]
    fn pure_long_read_2d_truncation_aware_tss_tes_modes_and_pb_stability() {
        // Reference (5000 bp) with canonical AATAAA upstream of true TES = 3000 (2975..2981).
        let mut seq = vec![b'C'; 5000];
        seq[2975..2981].copy_from_slice(b"AATAAA");
        let (_dir, fa) = make_fasta_store(&seq);

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 5000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(1000, Strand::Plus, 5.0), (1280, Strand::Plus, 8.0)],
                tes_ends: vec![
                    (2849, Strand::Plus, 6.0),
                    (2999, Strand::Plus, 8.0),
                    (3179, Strand::Plus, 3.0),
                ],
                polya_tes_ends: vec![(2999, Strand::Plus, 6.0)],
                ..Default::default()
            }],
            ..Default::default()
        };

        // 1) Noisy truncated ONT: 25% full-length reads at TSS=1000 vs 75% truncated downstream at
        //    1180/1280/1400; 3' poly(A)+PAS reads at TES=3000 vs unclipped/ragged ends at 2850/3180.
        let introns = vec![(1600u32, 2200u32)];
        let ont_chains = vec![
            LongReadChain {
                start: 1000,
                end: 3000,
                strand: Strand::Plus,
                introns: smallvec![(1600, 2200)],
                support: 5.0,
                polya_support: 4.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            },
            LongReadChain {
                start: 1280,
                end: 2850,
                strand: Strand::Plus,
                introns: smallvec![(1600, 2200)],
                support: 8.0,
                polya_support: 0.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            },
            LongReadChain {
                start: 1400,
                end: 3000,
                strand: Strand::Plus,
                introns: smallvec![(1600, 2200)],
                support: 4.0,
                polya_support: 2.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            },
            LongReadChain {
                start: 1180,
                end: 3180,
                strand: Strand::Plus,
                introns: smallvec![(1600, 2200)],
                support: 3.0,
                polya_support: 0.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            },
        ];
        let ont_res = estimate_2d_chain_endpoints(
            &ont_chains,
            Strand::Plus,
            &introns,
            true,
            &tg,
            Some(&fa),
            0,
        )
        .expect("must estimate 2D ONT endpoints");
        assert_eq!(
            ont_res.start, 1000,
            "5'-truncated ONT must pick 5'-most supported cluster at 1000, not truncated median 1280"
        );
        assert_eq!(
            ont_res.end, 3000,
            "3' TES must prioritize poly(A)+PAS mode at 3000 over ragged 2850/3180 ends"
        );
        assert!(
            (ont_res.tss_peak_supp - 5.0).abs() < 1e-3,
            "tss_peak_supp must reflect local ±50bp peak (5.0), not pooled total (20.0)"
        );

        // 2) Clean PacBio (!is_noisy_lr): 85% reads at TSS=1000, 15% minor upstream noise at 850
        //    -> must hold dominant TSS=1000 rather than drifting upstream!
        let pb_chains = vec![
            LongReadChain {
                start: 1000,
                end: 3000,
                strand: Strand::Plus,
                introns: smallvec![(1600, 2200)],
                support: 17.0,
                polya_support: 10.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            },
            LongReadChain {
                start: 850,
                end: 3000,
                strand: Strand::Plus,
                introns: smallvec![(1600, 2200)],
                support: 3.0,
                polya_support: 2.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            },
        ];
        let pb_res = estimate_2d_chain_endpoints(
            &pb_chains,
            Strand::Plus,
            &introns,
            false,
            &tg,
            Some(&fa),
            0,
        )
        .expect("must estimate 2D PacBio endpoints");
        assert_eq!(pb_res.start, 1000);
        assert_eq!(pb_res.end, 3000);
    }

    #[test]
    fn snap_intron_coords_preserves_gc_ag_and_at_ac_and_gates_clean_hifi() {
        let mut seq = vec![b'A'; 2000];
        let put = |buf: &mut [u8], pos: usize, s: &[u8]| {
            buf[pos..pos + s.len()].copy_from_slice(s);
        };

        // 1) Plus-strand exact GC-AG at (200, 400) with decoy GT-AG 3 bp away at (203, 403).
        put(&mut seq, 200, b"GC");
        put(&mut seq, 398, b"AG");
        put(&mut seq, 203, b"GT");
        put(&mut seq, 401, b"AG");

        // 2) Plus-strand exact AT-AC at (600, 800) with decoy GT-AG 2 bp away at (602, 802).
        put(&mut seq, 600, b"AT");
        put(&mut seq, 798, b"AC");
        put(&mut seq, 602, b"GT");
        put(&mut seq, 800, b"AG");

        // 3) Minus-strand exact GC-AG (CT..GC on + ref) at (1000, 1200) with decoy CT..AC at (1003, 1203).
        put(&mut seq, 1000, b"CT");
        put(&mut seq, 1198, b"GC");
        put(&mut seq, 1003, b"CT");
        put(&mut seq, 1201, b"AC");

        // 4) Minus-strand exact AT-AC (GT..AT on + ref) at (1300, 1500) with decoy CT..AC at (1302, 1502).
        put(&mut seq, 1300, b"GT");
        put(&mut seq, 1498, b"AT");
        put(&mut seq, 1302, b"CT");
        put(&mut seq, 1500, b"AC");

        // 5) Non-canonical TT-CC at (1600, 1800) with nearby canonical GT-AG at (1603, 1803)
        //    and another GT-AG at (1607, 1807) for Priority-1b observed-canonical snapping test.
        put(&mut seq, 1600, b"TT");
        put(&mut seq, 1798, b"CC");
        put(&mut seq, 1603, b"GT");
        put(&mut seq, 1801, b"AG");
        put(&mut seq, 1607, b"GT");
        put(&mut seq, 1805, b"AG");

        let (_td, fa) = make_fasta_store(&seq);

        // Exact GC-AG and AT-AC must NEVER be warped on either strand!
        assert_eq!(
            snap_intron_coords(200, 400, Strand::Plus, &[], Some(&fa), 0),
            (200, 400)
        );
        assert_eq!(
            snap_intron_coords(600, 800, Strand::Plus, &[], Some(&fa), 0),
            (600, 800)
        );
        assert_eq!(
            snap_intron_coords(1000, 1200, Strand::Minus, &[], Some(&fa), 0),
            (1000, 1200)
        );
        assert_eq!(
            snap_intron_coords(1300, 1500, Strand::Minus, &[], Some(&fa), 0),
            (1300, 1500)
        );
        // Non-canonical TT-CC snaps to nearest GT-AG at (1603, 1803).
        assert_eq!(
            snap_intron_coords(1600, 1800, Strand::Plus, &[], Some(&fa), 0),
            (1603, 1803)
        );

        // Clean HiFi gating in snap_and_collapse_chains:
        // (a) Well-supported (support >= 2.0) isolated non-canonical TT-CC is NOT warped!
        let hifi_ge2 = snap_and_collapse_chains(
            vec![LongReadChain {
                start: 1550,
                end: 1900,
                strand: Strand::Plus,
                introns: smallvec![(1600, 1800)],
                support: 3.0,
                polya_support: 1.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            }],
            &[],
            false,
            &[],
            Some(&fa),
            0,
        );
        assert_eq!(hifi_ge2[0].introns.as_slice(), &[(1600, 1800)]);

        // (b) Singleton (support = 1.0) non-canonical TT-CC IS snapped to (1603, 1803).
        let hifi_sing = snap_and_collapse_chains(
            vec![LongReadChain {
                start: 1550,
                end: 1900,
                strand: Strand::Plus,
                introns: smallvec![(1600, 1800)],
                support: 1.0,
                polya_support: 0.0,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            }],
            &[],
            false,
            &[],
            Some(&fa),
            0,
        );
        assert_eq!(hifi_sing[0].introns.as_slice(), &[(1603, 1803)]);

        // (c) Priority-1b: low-fraction non-canonical jitter (sup = 2.0) next to a dominant
        //     observed canonical intron at (1607, 1807) (sup = 30.0) snaps to (1607, 1807),
        //     NOT to the closer unobserved FASTA decoy (1603, 1803)!
        let hifi_p1b = snap_and_collapse_chains(
            vec![
                LongReadChain {
                    start: 1550,
                    end: 1900,
                    strand: Strand::Plus,
                    introns: smallvec![(1607, 1807)],
                    support: 30.0,
                    polya_support: 10.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                },
                LongReadChain {
                    start: 1550,
                    end: 1900,
                    strand: Strand::Plus,
                    introns: smallvec![(1600, 1800)],
                    support: 2.0,
                    polya_support: 0.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                },
            ],
            &[],
            false,
            &[],
            Some(&fa),
            0,
        );
        assert_eq!(hifi_p1b.len(), 1);
        assert_eq!(hifi_p1b[0].introns.as_slice(), &[(1607, 1807)]);
        assert!((hifi_p1b[0].support - 32.0).abs() < 1e-4);
    }

    #[test]
    fn pure_lr_guide_seeding_anti_decoy_jitter_ends_and_novel() {
        use crate::flow::solve_nmf_flow;

        let mut seq = vec![b'C'; 9000];
        let set_gtag = |buf: &mut [u8], d: usize, a: usize| {
            buf[d..d + 2].copy_from_slice(b"GT");
            buf[a - 2..a].copy_from_slice(b"AG");
        };
        // Locus 1 (anti-decoy + novel + Priority-1 guide intron snap):
        set_gtag(&mut seq, 200, 400);
        set_gtag(&mut seq, 500, 700);
        set_gtag(&mut seq, 550, 700);
        set_gtag(&mut seq, 800, 1000);
        set_gtag(&mut seq, 520, 700); // novel isoform intron (withheld)
                                      // Locus 2 (Tier-2A stitched full-intron-span rescue):
        set_gtag(&mut seq, 2200, 2400);
        set_gtag(&mut seq, 2500, 2700);
        set_gtag(&mut seq, 2800, 3000);
        // Locus 3 (Jittered guide ends vs empirical reads):
        set_gtag(&mut seq, 4200, 4400);
        // Locus 4 (Exact guide ends within ±25 bp):
        set_gtag(&mut seq, 5200, 5400);
        // Locus 5 (Sparse 5'-truncated read falls back to guide TSS):
        set_gtag(&mut seq, 6200, 6400);
        let (_td, fa) = make_fasta_store(&seq);

        let mk_guide = |id: &str, exons: Vec<(u32, u32)>| -> GuideTranscript {
            let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
            GuideTranscript {
                chrom_id: 0,
                start: exons.first().unwrap().0,
                end: exons.last().unwrap().1,
                strand: Strand::Plus,
                reference_id: id.into(),
                ref_gene_name: id.into(),
                exons,
                introns,
            }
        };

        let guides = vec![
            // Locus 1: expressed A & B, plus unexpressed shared-intron DECOY D!
            mk_guide("G_EXP_A", vec![(100, 200), (400, 500), (700, 850)]),
            mk_guide(
                "G_EXP_B",
                vec![(100, 200), (400, 550), (700, 800), (1000, 1150)],
            ),
            // Decoy D combines introns from A (500,700) and B (800,1000) — 100% of its introns
            // exist in expressed isoforms, yet D itself is unexpressed!
            mk_guide(
                "G_DECOY_SHARED",
                vec![(100, 200), (400, 500), (700, 800), (1000, 1150)],
            ),
            // Locus 2: 3-intron guide rescued via two overlapping compatible subchains (Tier 2A).
            mk_guide(
                "G_STITCH",
                vec![(2100, 2200), (2400, 2500), (2700, 2800), (3000, 3150)],
            ),
            // Locus 3: Jittered guide ends (TSS shifted -120 bp upstream, TES shifted +140 bp downstream).
            mk_guide("G_JITTER", vec![(3880, 4200), (4400, 4940)]),
            // Locus 4: Exact guide ends within ±25 bp of reads.
            mk_guide("G_EXACT", vec![(5000, 5200), (5400, 5800)]),
            // Locus 5: Sparse 5'-truncated read (1 read starting 150 bp downstream) -> keep guide TSS!
            mk_guide("G_TRUNC_RESCUE", vec![(6000, 6200), (6400, 6800)]),
            // Locus 6: Single-exon guide (tested with unstranded unspliced read!).
            mk_guide("G_SE", vec![(7200, 7900)]),
        ];

        let mk_chain = |s: u32,
                        e: u32,
                        st: Strand,
                        introns: Vec<(u32, u32)>,
                        sup: f32,
                        pa: f32|
         -> LongReadChain {
            LongReadChain {
                start: s,
                end: e,
                strand: st,
                introns: SmallVec::from_vec(introns),
                support: sup,
                polya_support: pa,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            }
        };

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 9000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // Locus 1: G_EXP_A (with 1 jittered non-canonical read snapping to (200,400)),
                    // G_EXP_B, and novel withheld isoform [(200,400), (520,700)].
                    mk_chain(
                        100,
                        850,
                        Strand::Plus,
                        vec![(200, 400), (500, 700)],
                        10.0,
                        5.0,
                    ),
                    mk_chain(
                        100,
                        850,
                        Strand::Plus,
                        vec![(202, 402), (500, 700)],
                        1.0,
                        1.0,
                    ),
                    mk_chain(
                        100,
                        1150,
                        Strand::Plus,
                        vec![(200, 400), (550, 700), (800, 1000)],
                        10.0,
                        5.0,
                    ),
                    mk_chain(
                        100,
                        850,
                        Strand::Plus,
                        vec![(200, 400), (520, 700)],
                        8.0,
                        4.0,
                    ),
                    // Locus 2: Two unexplained compatible subchains covering G_STITCH.
                    mk_chain(
                        2100,
                        2750,
                        Strand::Plus,
                        vec![(2200, 2400), (2500, 2700)],
                        6.0,
                        0.0,
                    ),
                    mk_chain(
                        2450,
                        3150,
                        Strand::Plus,
                        vec![(2500, 2700), (2800, 3000)],
                        6.0,
                        4.0,
                    ),
                    // Locus 3: 8 tight poly(A) reads at (4000, 4800) disagreeing with jittered G_JITTER (3880, 4940)!
                    mk_chain(4000, 4800, Strand::Plus, vec![(4200, 4400)], 8.0, 6.0),
                    // Locus 4: Reads at (5012, 5790) within ±25 bp of G_EXACT (5000, 5800).
                    mk_chain(5012, 5790, Strand::Plus, vec![(5200, 5400)], 6.0, 4.0),
                    // Locus 5: Single 5'-truncated read at (6150, 6795) -> guide TSS 6000 preserved!
                    mk_chain(6150, 6795, Strand::Plus, vec![(6200, 6400)], 1.0, 1.0),
                    // Locus 6: Unstranded unspliced read overlapping G_SE (7200, 7900).
                    mk_chain(7210, 7895, Strand::Unstranded, vec![], 5.0, 3.0),
                ],
                tss_ends: vec![(4000, Strand::Plus, 8.0)],
                tes_ends: vec![(4799, Strand::Plus, 8.0)],
                polya_tes_ends: vec![(4799, Strand::Plus, 6.0)],
                ..Default::default()
            }],
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.long_reads.push(LongReadCalibration::default());

        let graphs = build_long_read_splice_graphs(&tg, &guides, &calib, Some(&fa));
        let mut all_cands = Vec::new();
        for g in &graphs {
            // Confirm G_DECOY_SHARED is NEVER admitted into any graph's guide_transcripts!
            assert!(
                !g.guide_transcripts
                    .iter()
                    .any(|gt| gt.reference_id == "G_DECOY_SHARED"),
                "unexpressed shared-intron decoy must never be admitted"
            );
            all_cands.extend(solve_nmf_flow(g, &calib));
        }

        let find_ref = |rid: &str| {
            all_cands
                .iter()
                .find(|c| c.reference_id.as_deref() == Some(rid))
        };

        // 1) Expressed guides A & B present, decoy D absent, novel withheld isoform present!
        assert!(find_ref("G_EXP_A").is_some(), "G_EXP_A must be emitted");
        assert!(find_ref("G_EXP_B").is_some(), "G_EXP_B must be emitted");
        assert!(
            find_ref("G_DECOY_SHARED").is_none(),
            "G_DECOY_SHARED must NOT be emitted"
        );
        assert!(
            all_cands
                .iter()
                .any(|c| c.reference_id.is_none() && c.introns == vec![(200, 400), (520, 700)]),
            "novel withheld isoform must co-assemble alongside expressed guides"
        );

        // 2) Tier-2A stitched rescue of G_STITCH!
        let stitch = find_ref("G_STITCH").expect("G_STITCH must be rescued via Tier 2A");
        assert_eq!(
            stitch.introns,
            vec![(2200, 2400), (2500, 2700), (2800, 3000)]
        );

        // 3) Jitter-resistant endpoints: empirical (4000, 4800) overrides jittered (3880, 4940)!
        let jitter = find_ref("G_JITTER").expect("G_JITTER must be emitted");
        assert_eq!(jitter.exons.first().unwrap().0, 4000);
        assert_eq!(jitter.exons.last().unwrap().1, 4800);

        // 4) Exact guide ends within ±25 bp preserved!
        let exact = find_ref("G_EXACT").expect("G_EXACT must be emitted");
        assert_eq!(exact.exons.first().unwrap().0, 5000);
        assert_eq!(exact.exons.last().unwrap().1, 5800);

        // 5) Sparse 5'-truncated read falls back to guide TSS 6000!
        let trunc = find_ref("G_TRUNC_RESCUE").expect("G_TRUNC_RESCUE must be emitted");
        assert_eq!(trunc.exons.first().unwrap().0, 6000);
        assert_eq!(trunc.exons.last().unwrap().1, 6800);

        // 6) Unstranded SE read oriented to Plus via G_SE and emitted!
        let se = find_ref("G_SE").expect("G_SE must be emitted");
        assert_eq!(se.strand, Strand::Plus);
        assert_eq!(se.exons, vec![(7200, 7900)]);
    }

    #[test]
    fn pure_lr_integrated_guide_symmetric_tes_2d_novel_se_and_gc_ag_canon() {
        use crate::flow::solve_nmf_flow;

        // Reference (10,000 bp) filled with 'C':
        // - Locus 1 (Plus): GC-AG intron (200, 400), AT-AC intron (500, 700), novel GT-AG (540, 700)
        //   Guide G_DISTAL has distal TES = 1800; 20 reads end proximally at 1100 (APA/internal
        //   priming) while 4 reads extend to distal TES = 1800 -> symmetric 3' TES guard must KEEP
        //   distal g_tes = 1800 (NOT truncate to 1100!), while novel isoform (540, 700) in the SAME
        //   locus gets 2D-refined endpoints (100, 950) via `collapse_multi_exon_group`!
        // - Locus 2 (Plus): Jittered guide G_JITTER_TES (3000..4200, intron 3200..3400) where ALL
        //   10 reads end at 3900 with ZERO downstream reads -> cleanly overridden to 3900!
        // - Locus 3 (Plus): SE guide G_SE_DISTAL (6000..7500) where 15 reads end proximally at 6600
        //   and 4 reads reach 7500 -> raw SE evidence preserves exact distal g_tes = 7500 with ZERO
        //   duplicate SE loci!
        let mut seq = vec![b'C'; 10_000];
        seq[200..202].copy_from_slice(b"GC");
        seq[398..400].copy_from_slice(b"AG");
        seq[500..502].copy_from_slice(b"AT");
        seq[698..700].copy_from_slice(b"AC");
        seq[540..542].copy_from_slice(b"GT");
        seq[3200..3202].copy_from_slice(b"GT");
        seq[3398..3400].copy_from_slice(b"AG");
        seq[925..931].copy_from_slice(b"AATAAA");
        let (_td, fa) = make_fasta_store(&seq);

        let mk_guide = |id: &str, exons: Vec<(u32, u32)>| -> GuideTranscript {
            let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
            GuideTranscript {
                chrom_id: 0,
                start: exons.first().unwrap().0,
                end: exons.last().unwrap().1,
                strand: Strand::Plus,
                reference_id: id.into(),
                ref_gene_name: id.into(),
                exons,
                introns,
            }
        };
        let guides = vec![
            mk_guide("G_DISTAL", vec![(100, 200), (400, 500), (700, 1800)]),
            mk_guide("G_JITTER_TES", vec![(3000, 3200), (3400, 4200)]),
            mk_guide("G_SE_DISTAL", vec![(6000, 7500)]),
        ];
        let mk_chain =
            |s: u32, e: u32, introns: Vec<(u32, u32)>, sup: f32, pa: f32| -> LongReadChain {
                LongReadChain {
                    start: s,
                    end: e,
                    strand: Strand::Plus,
                    introns: SmallVec::from_vec(introns),
                    support: sup,
                    polya_support: pa,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                }
            };

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 10_000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![
                    // Locus 1: G_DISTAL with proximal cluster at 1100 (20x) + distal reads at 1800 (4x)
                    mk_chain(100, 1100, vec![(200, 400), (500, 700)], 20.0, 10.0),
                    mk_chain(100, 1800, vec![(200, 400), (500, 700)], 4.0, 2.0),
                    // Locus 1: Novel withheld isoform in same locus with 5'-truncated reads + PAS at 950
                    mk_chain(100, 950, vec![(200, 400), (540, 700)], 6.0, 5.0),
                    mk_chain(145, 950, vec![(200, 400), (540, 700)], 6.0, 3.0),
                    // Locus 2: Tight empirical TES at 3900 (10x) vs jittered guide TES 4200 (0 downstream!)
                    mk_chain(3000, 3900, vec![(3200, 3400)], 10.0, 8.0),
                    // Locus 3: SE reads with proximal cluster 6600 (15x) + distal reads at 7500 (4x)
                    mk_chain(6000, 6600, vec![], 15.0, 5.0),
                    mk_chain(6000, 7500, vec![], 4.0, 2.0),
                ],
                tss_ends: vec![(100, Strand::Plus, 24.0), (3000, Strand::Plus, 10.0)],
                tes_ends: vec![
                    (949, Strand::Plus, 12.0),
                    (1099, Strand::Plus, 20.0),
                    (1799, Strand::Plus, 4.0),
                    (3899, Strand::Plus, 10.0),
                    (6599, Strand::Plus, 15.0),
                    (7499, Strand::Plus, 4.0),
                ],
                polya_tes_ends: vec![
                    (949, Strand::Plus, 8.0),
                    (1799, Strand::Plus, 2.0),
                    (3899, Strand::Plus, 8.0),
                    (7499, Strand::Plus, 2.0),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        let mut calib = CohortCalibration {
            is_pure_long_read: true,
            ..Default::default()
        };
        calib.long_reads.push(LongReadCalibration {
            read_count: 10_000,
            mean_indel_rate: 0.025, // ONT regime
            junc_jitter_frac: 0.15,
            ..Default::default()
        });

        let graphs = build_long_read_splice_graphs(&tg, &guides, &calib, Some(&fa));
        let mut all_cands = Vec::new();
        for g in &graphs {
            assert!(g.is_pure_long_read);
            all_cands.extend(solve_nmf_flow(g, &calib));
        }

        // 1) G_DISTAL keeps GC-AG & AT-AC AND exact distal TES = 1800 (not truncated to 1100)!
        let distal = all_cands
            .iter()
            .find(|c| c.reference_id.as_deref() == Some("G_DISTAL"))
            .expect("G_DISTAL must be emitted");
        assert_eq!(distal.introns, vec![(200, 400), (500, 700)]);
        assert_eq!(distal.exons.last().unwrap().1, 1800);

        // 2) Novel isoform in same locus preserves 2D-refined TSS=100, TES=950!
        let novel = all_cands
            .iter()
            .find(|c| c.reference_id.is_none() && c.introns == vec![(200, 400), (540, 700)])
            .expect("novel isoform in same locus must be emitted");
        assert_eq!(novel.exons.first().unwrap().0, 100);
        assert_eq!(novel.exons.last().unwrap().1, 950);

        // 3) Jittered guide G_JITTER_TES (zero reads past 3900) is STILL overridden to 3900!
        let jitter = all_cands
            .iter()
            .find(|c| c.reference_id.as_deref() == Some("G_JITTER_TES"))
            .expect("G_JITTER_TES must be emitted");
        assert_eq!(jitter.exons.last().unwrap().1, 3900);

        // 4) SE guide G_SE_DISTAL emitted ONCE (zero duplicates) with distal TES = 7500 preserved!
        let se_matches: Vec<_> = all_cands
            .iter()
            .filter(|c| c.reference_id.as_deref() == Some("G_SE_DISTAL"))
            .collect();
        assert_eq!(se_matches.len(), 1, "SE guide must never be duplicated");
        assert_eq!(se_matches[0].exons, vec![(6000, 7500)]);
    }

    #[test]
    fn pure_lr_fix2_multi_apa_inward_override_and_atract_veto() {
        let mk_guide = |id: &str, strand: Strand, exons: Vec<(u32, u32)>| -> GuideTranscript {
            let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
            GuideTranscript {
                chrom_id: 0,
                start: exons.first().unwrap().0,
                end: exons.last().unwrap().1,
                strand,
                reference_id: id.into(),
                ref_gene_name: id.into(),
                exons,
                introns,
            }
        };
        let mk_chain = |s: u32, e: u32, st: Strand, introns: Vec<(u32, u32)>, sup: f32, pa: f32| {
            LongReadChain {
                start: s,
                end: e,
                strand: st,
                introns: SmallVec::from_vec(introns),
                support: sup,
                polya_support: pa,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            }
        };

        // Case A (VIL1/PGP pattern): 45 prox AATAAA (1100) + 30 mid ATTAAA (1400) + 0 @ GENCODE (1800)
        // must override to dominant AATAAA (1100) on both PB and trimmed ONT!
        let mut seq_a = vec![b'C'; 2500];
        seq_a[1074..1080].copy_from_slice(b"AATAAA");
        seq_a[1374..1380].copy_from_slice(b"ATTAAA");
        let (_td_a, fa_a) = make_fasta_store(&seq_a);

        let g_plus = mk_guide("G_VIL1", Strand::Plus, vec![(100, 200), (400, 1800)]);
        let c_prox = mk_chain(100, 1100, Strand::Plus, vec![(200, 400)], 45.0, 10.0);
        let c_mid = mk_chain(100, 1400, Strand::Plus, vec![(200, 400)], 30.0, 8.0);
        let tg_a = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 75.0)],
                tes_ends: vec![(1099, Strand::Plus, 45.0), (1399, Strand::Plus, 30.0)],
                polya_tes_ends: vec![(1099, Strand::Plus, 10.0), (1399, Strand::Plus, 8.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_pb = resolve_guide_endpoints_jitter_resistant(
            &g_plus,
            &[&c_prox, &c_mid],
            &[&c_prox, &c_mid],
            Strand::Plus,
            false,
            &tg_a,
            Some(&fa_a),
            0,
        );
        assert_eq!(
            res_pb.end, 1100,
            "PB multi-APA must override to dominant AATAAA"
        );

        let c_prox_ont = mk_chain(100, 1100, Strand::Plus, vec![(200, 400)], 45.0, 0.0);
        let c_mid_ont = mk_chain(100, 1400, Strand::Plus, vec![(200, 400)], 30.0, 0.0);
        let res_ont = resolve_guide_endpoints_jitter_resistant(
            &g_plus,
            &[&c_prox_ont, &c_mid_ont],
            &[&c_prox_ont, &c_mid_ont],
            Strand::Plus,
            true,
            &tg_a,
            Some(&fa_a),
            0,
        );
        assert_eq!(
            res_ont.end, 1100,
            "trimmed ONT multi-APA must override to dominant AATAAA"
        );

        // Case B (Unconditional non-A-tract veto): identical geometry where proximal 1100 sits
        // upstream of a genomic A-tract with NO PAS (even with polya_support = 20 >= 2) MUST be
        // vetoed and fall through to the valid ATTAAA cluster at 1400!
        let mut seq_b = vec![b'C'; 2500];
        seq_b[1102..1112].copy_from_slice(b"AAAAAAAAAA");
        seq_b[1374..1380].copy_from_slice(b"ATTAAA");
        let (_td_b, fa_b) = make_fasta_store(&seq_b);
        let c_prox_atract = mk_chain(100, 1100, Strand::Plus, vec![(200, 400)], 45.0, 20.0);
        let res_veto = resolve_guide_endpoints_jitter_resistant(
            &g_plus,
            &[&c_prox_atract, &c_mid],
            &[&c_prox_atract, &c_mid],
            Strand::Plus,
            false,
            &tg_a,
            Some(&fa_b),
            0,
        );
        assert_eq!(
            res_veto.end, 1400,
            "genomic A-tract without PAS must be unconditionally vetoed even with pa>=2 and fall through to ATTAAA"
        );

        // Case C (Minus strand symmetry): prox 900 (revcomp AATAAA = TTTATT) + mid 600 (TTTAAT) + 0 @ 200.
        let mut seq_m = vec![b'C'; 2500];
        seq_m[920..926].copy_from_slice(b"TTTATT");
        seq_m[620..626].copy_from_slice(b"TTTAAT");
        let (_td_m, fa_m) = make_fasta_store(&seq_m);
        let g_minus = mk_guide("G_VIL1_M", Strand::Minus, vec![(200, 1600), (1800, 1900)]);
        let cm_prox = mk_chain(900, 1900, Strand::Minus, vec![(1600, 1800)], 45.0, 10.0);
        let cm_mid = mk_chain(600, 1900, Strand::Minus, vec![(1600, 1800)], 30.0, 8.0);
        let tg_m = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(1899, Strand::Minus, 75.0)],
                tes_ends: vec![(600, Strand::Minus, 30.0), (900, Strand::Minus, 45.0)],
                polya_tes_ends: vec![(600, Strand::Minus, 8.0), (900, Strand::Minus, 10.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_minus = resolve_guide_endpoints_jitter_resistant(
            &g_minus,
            &[&cm_prox, &cm_mid],
            &[&cm_prox, &cm_mid],
            Strand::Minus,
            false,
            &tg_m,
            Some(&fa_m),
            0,
        );
        assert_eq!(
            res_minus.start, 900,
            "Minus-strand multi-APA must override g_tes to dominant AATAAA"
        );

        // Case D (BRIX1 pattern from #16): unexpressed g_tes (0 reads @ 1800) with dominant
        // proximal AATAAA (47 reads @ 1100) + minor outward AATAAA (6 reads @ 2200, 11.3% <= 15%,
        // dominance 7.8:1 >= 5:1) must override to 1100 rather than snapping back to 0-read 1800!
        let mut seq_brix = vec![b'C'; 2600];
        seq_brix[1074..1080].copy_from_slice(b"AATAAA");
        seq_brix[2174..2180].copy_from_slice(b"AATAAA");
        let (_td_brix, fa_brix) = make_fasta_store(&seq_brix);
        let c_brix_prox = mk_chain(100, 1100, Strand::Plus, vec![(200, 400)], 47.0, 0.0);
        let c_brix_out = mk_chain(100, 2200, Strand::Plus, vec![(200, 400)], 6.0, 0.0);
        let tg_brix = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2600,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 53.0)],
                tes_ends: vec![(1099, Strand::Plus, 47.0), (2199, Strand::Plus, 6.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_brix = resolve_guide_endpoints_jitter_resistant(
            &g_plus,
            &[&c_brix_prox, &c_brix_out],
            &[&c_brix_prox, &c_brix_out],
            Strand::Plus,
            true,
            &tg_brix,
            Some(&fa_brix),
            0,
        );
        assert_eq!(
            res_brix.end, 1100,
            "BRIX1 pattern (0 @ g_tes, 47 prox AATAAA vs 6 outward AATAAA) must override to 1100"
        );
    }

    #[test]
    fn pure_lr_fix2_outward_fallback_past_proximal_cluster() {
        // Proximal PAS-less ONT 3'-truncation cluster (10 reads @ 900 -> score 10.0, ranks #1!)
        // + outward AATAAA cluster past g_tes=1200 (5 reads @ 1600 -> score 6.75, ranks #2, frac=33.3%)
        // with 0 @ 1200: must fall through to outward AATAAA (1600) instead of aborting to g_tes (1200)!
        let mut seq = vec![b'C'; 2500];
        seq[1574..1580].copy_from_slice(b"AATAAA");
        let (_td, fa) = make_fasta_store(&seq);

        let g = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1200,
            strand: Strand::Plus,
            reference_id: "G_OUT".into(),
            ref_gene_name: "G_OUT".into(),
            exons: vec![(100, 200), (400, 1200)],
            introns: vec![(200, 400)],
        };
        let c_prox = LongReadChain {
            start: 100,
            end: 900,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: 10.0,
            polya_support: 0.0,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };
        let c_out = LongReadChain {
            start: 100,
            end: 1600,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: 5.0,
            polya_support: 0.0,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };
        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 15.0)],
                tes_ends: vec![(899, Strand::Plus, 10.0), (1599, Strand::Plus, 5.0)],
                ..Default::default()
            }],
            ..Default::default()
        };

        let res_ont = resolve_guide_endpoints_jitter_resistant(
            &g,
            &[&c_prox, &c_out],
            &[&c_prox, &c_out],
            Strand::Plus,
            true,
            &tg,
            Some(&fa),
            0,
        );
        assert_eq!(
            res_ont.end, 1600,
            "ONT ranked fallback must skip blocked proximal truncation and select outward AATAAA"
        );

        let res_pb = resolve_guide_endpoints_jitter_resistant(
            &g,
            &[&c_prox, &c_out],
            &[&c_prox, &c_out],
            Strand::Plus,
            false,
            &tg,
            Some(&fa),
            0,
        );
        assert_eq!(
            res_pb.end, 1600,
            "PB ranked fallback must skip blocked proximal cluster and select outward AATAAA"
        );
    }

    #[test]
    fn pure_lr_fix2_ont_pas_calibration_and_nopas_suppression() {
        let g = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1500,
            strand: Strand::Plus,
            reference_id: "G_ONT".into(),
            ref_gene_name: "G_ONT".into(),
            exons: vec![(100, 200), (400, 1500)],
            introns: vec![(200, 400)],
        };

        // 1) Trimmed ONT (polya_support = 0) overrides to 2-read AATAAA inward shift.
        let mut seq_pas = vec![b'C'; 2500];
        seq_pas[1074..1080].copy_from_slice(b"AATAAA");
        let (_td1, fa_pas) = make_fasta_store(&seq_pas);
        let c_2read = LongReadChain {
            start: 100,
            end: 1100,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: 2.0,
            polya_support: 0.0,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };
        let tg1 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 2.0)],
                tes_ends: vec![(1099, Strand::Plus, 2.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_pas = resolve_guide_endpoints_jitter_resistant(
            &g,
            &[&c_2read],
            &[&c_2read],
            Strand::Plus,
            true,
            &tg1,
            Some(&fa_pas),
            0,
        );
        assert_eq!(
            res_pas.end, 1100,
            "trimmed ONT 2-read AATAAA shift must override g_tes"
        );

        // 2) Trimmed ONT rejects a 3-read PAS-less shift when GENCODE g_tes has AATAAA.
        let mut seq_gpas = vec![b'C'; 2500];
        seq_gpas[1474..1480].copy_from_slice(b"AATAAA");
        let (_td2, fa_gpas) = make_fasta_store(&seq_gpas);
        let c_3read_nopas = LongReadChain {
            start: 100,
            end: 1100,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: 3.0,
            polya_support: 0.0,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };
        let tg2 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 3.0)],
                tes_ends: vec![(1099, Strand::Plus, 3.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_nopas = resolve_guide_endpoints_jitter_resistant(
            &g,
            &[&c_3read_nopas],
            &[&c_3read_nopas],
            Strand::Plus,
            true,
            &tg2,
            Some(&fa_gpas),
            0,
        );
        assert_eq!(
            res_nopas.end, 1500,
            "trimmed ONT 3-read PAS-less shift must be suppressed when GENCODE has AATAAA"
        );

        // 3) Trimmed ONT 1-read outward core-PAS shift with 0 reads near g_tes overrides cleanly.
        let mut seq_out1 = vec![b'C'; 2500];
        seq_out1[1874..1880].copy_from_slice(b"AATAAA");
        let (_td3, fa_out1) = make_fasta_store(&seq_out1);
        let c_1read_out = LongReadChain {
            start: 100,
            end: 1900,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: 1.0,
            polya_support: 0.0,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };
        let tg3 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 1.0)],
                tes_ends: vec![(1899, Strand::Plus, 1.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_out1 = resolve_guide_endpoints_jitter_resistant(
            &g,
            &[&c_1read_out],
            &[&c_1read_out],
            Strand::Plus,
            true,
            &tg3,
            Some(&fa_out1),
            0,
        );
        assert_eq!(
            res_out1.end, 1900,
            "trimmed ONT 1-read outward core-PAS shift with 0 near g_tes must override"
        );
    }

    #[test]
    fn pure_lr_fix2_dominance_guide_boundary_08() {
        let mut seq = vec![b'C'; 2500];
        seq[1074..1080].copy_from_slice(b"AATAAA");
        let (_td, fa) = make_fasta_store(&seq);

        let g = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1800,
            strand: Strand::Plus,
            reference_id: "G_BOUND".into(),
            ref_gene_name: "G_BOUND".into(),
            exons: vec![(100, 200), (400, 1800)],
            introns: vec![(200, 400)],
        };
        let mk_c = |end: u32, sup: f32, pa: f32| LongReadChain {
            start: 100,
            end,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: sup,
            polya_support: pa,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };

        // 1) 4/24 (16.7% >= 8%) at GENCODE stays protected (G_DISTAL invariant).
        let c_p1 = mk_c(1100, 20.0, 10.0);
        let c_g1 = mk_c(1800, 4.0, 2.0);
        let tg1 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 24.0)],
                tes_ends: vec![(1099, Strand::Plus, 20.0), (1799, Strand::Plus, 4.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        for is_noisy in [false, true] {
            let res = resolve_guide_endpoints_jitter_resistant(
                &g,
                &[&c_p1, &c_g1],
                &[&c_p1, &c_g1],
                Strand::Plus,
                is_noisy,
                &tg1,
                Some(&fa),
                0,
            );
            assert_eq!(
                res.end, 1800,
                "4/24 (16.7%) at GENCODE must stay protected (is_noisy={is_noisy})"
            );
        }

        // 2) B1-consistent guide protection: even when 2/50 (4.0%) reads corroborate g_tes,
        //    `resolve_guide_endpoints_jitter_resistant` preserves the expressed annotated end
        //    at 1800, while `select_and_resolve_expressed_lr_guides` promotes the dominant
        //    48-read AATAAA proximal APA site (1100) alongside it as a co-existing isoform!
        let c_p2 = mk_c(1100, 48.0, 0.0);
        let c_g2 = mk_c(1800, 2.0, 0.0);
        let tg2 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 50.0)],
                tes_ends: vec![(1099, Strand::Plus, 48.0), (1799, Strand::Plus, 2.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        for is_noisy in [false, true] {
            let res = resolve_guide_endpoints_jitter_resistant(
                &g,
                &[&c_p2, &c_g2],
                &[&c_p2, &c_g2],
                Strand::Plus,
                is_noisy,
                &tg2,
                Some(&fa),
                0,
            );
            assert_eq!(
                res.end, 1800,
                "B1 guide protection must preserve expressed 2/50 g_tes (is_noisy={is_noisy})"
            );
            let multi = select_and_resolve_expressed_lr_guides(
                &[&g],
                &[c_p2.clone(), c_g2.clone()],
                &[false, false],
                Strand::Plus,
                is_noisy,
                &tg2,
                Some(&fa),
                0,
            );
            assert_eq!(
                multi.len(),
                2,
                "co-existing Fix 1 must emit both expressed g_tes (1800) and dominant proximal APA (1100) (is_noisy={is_noisy})"
            );
            assert!(multi
                .iter()
                .any(|x| x.end == 1800 && x.reference_id == "G_BOUND"));
            assert!(multi
                .iter()
                .any(|x| x.end == 1100 && x.reference_id.is_empty()));
        }
    }

    #[test]
    fn pure_lr_fix2_pb_inward_tss_dominant_cliff_and_ont_truncation_guard() {
        let g = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1200,
            strand: Strand::Plus,
            reference_id: "G_TSS".into(),
            ref_gene_name: "G_TSS".into(),
            exons: vec![(100, 600), (800, 1200)],
            introns: vec![(600, 800)],
        };
        let mk_c = |start: u32, sup: f32| LongReadChain {
            start,
            end: 1200,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(600, 800)]),
            support: sup,
            polya_support: sup,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };

        // 1) SNU13/ETFB PB pattern: 4-read upstream minor cluster (200) + 167-read tight dominant
        // inward TSS (350), 0 @ GENCODE (100) -> overrides cleanly to 350!
        let c_minor = mk_c(200, 4.0);
        let c_dom = mk_c(350, 167.0);
        let tg_pb = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 1500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(200, Strand::Plus, 4.0), (350, Strand::Plus, 165.0)],
                tes_ends: vec![(1199, Strand::Plus, 171.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_pb = resolve_guide_endpoints_jitter_resistant(
            &g,
            &[&c_minor, &c_dom],
            &[&c_minor, &c_dom],
            Strand::Plus,
            false,
            &tg_pb,
            None,
            0,
        );
        assert_eq!(
            res_pb.start, 350,
            "PB dominant-mode tight inward TSS must bypass 4-read upstream outlier trap"
        );

        // 2) ONT 5'-truncation ramp: progressive 5' degradation from 160 -> 280 -> 400..500
        // (0 @ GENCODE) must stay snapped to g_tss = 100 under ONT's strict anti-truncation guard!
        let ramp_obs: Vec<(u32, f32)> = vec![
            (160, 2.0),
            (280, 2.0),
            (400, 2.0),
            (425, 2.0),
            (450, 2.0),
            (475, 2.0),
            (500, 2.0),
        ];
        let ramp_chains: Vec<LongReadChain> = ramp_obs.iter().map(|&(p, s)| mk_c(p, s)).collect();
        let ramp_refs: Vec<&LongReadChain> = ramp_chains.iter().collect();
        let tg_ont = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 1500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: ramp_obs
                    .iter()
                    .map(|&(p, s)| (p, Strand::Plus, s))
                    .collect(),
                tes_ends: vec![(1199, Strand::Plus, 14.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_ont = resolve_guide_endpoints_jitter_resistant(
            &g,
            &ramp_refs,
            &ramp_refs,
            Strand::Plus,
            true,
            &tg_ont,
            None,
            0,
        );
        assert_eq!(
            res_ont.start, 100,
            "ONT 5'-truncation ramp must stay snapped to g_tss"
        );

        // 3) PB 1-read 5'-truncated (G_TRUNC_RESCUE pattern) stays snapped to g_tss = 100!
        let c_trunc1 = mk_c(250, 1.0);
        let tg_trunc1 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 1500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(250, Strand::Plus, 1.0)],
                tes_ends: vec![(1199, Strand::Plus, 1.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_trunc1 = resolve_guide_endpoints_jitter_resistant(
            &g,
            &[&c_trunc1],
            &[&c_trunc1],
            Strand::Plus,
            false,
            &tg_trunc1,
            None,
            0,
        );
        assert_eq!(
            res_trunc1.start, 100,
            "PB 1-read G_TRUNC_RESCUE must stay snapped to g_tss"
        );
    }

    #[test]
    fn pure_lr_fix2_unambiguous_shared_tes_suffix_pooling() {
        let mut seq = vec![b'C'; 2500];
        seq[1074..1080].copy_from_slice(b"AATAAA");
        let (_td, fa) = make_fasta_store(&seq);

        let mk_guide = |id: &str, exons: Vec<(u32, u32)>| -> GuideTranscript {
            let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
            GuideTranscript {
                chrom_id: 0,
                start: exons.first().unwrap().0,
                end: exons.last().unwrap().1,
                strand: Strand::Plus,
                reference_id: id.into(),
                ref_gene_name: "G_SHARED_3P".into(),
                exons,
                introns,
            }
        };
        let mk_chain = |s: u32, e: u32, introns: Vec<(u32, u32)>, sup: f32| LongReadChain {
            start: s,
            end: e,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(introns),
            support: sup,
            polya_support: 0.0,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };

        let chains = vec![
            mk_chain(100, 1100, vec![(200, 400), (600, 800)], 1.0),
            mk_chain(100, 1100, vec![(250, 400), (600, 800)], 1.0),
            // 5'-truncated 3'-suffix chain carrying shared last intron (600, 800)
            mk_chain(500, 1100, vec![(600, 800)], 2.0),
        ];
        let is_trunc = vec![false, false, true];
        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 2.0)],
                tes_ends: vec![(1099, Strand::Plus, 4.0)],
                ..Default::default()
            }],
            ..Default::default()
        };

        // Case A: Both Tier-1 guides share last intron (600,800) AND g_tes within ±35 bp (1500 vs 1520)
        // -> unambiguous_last_intron_tes pools the 3'-suffix chain (sup 1+2=3 >= 2) and overrides both to 1100!
        let g_a1 = mk_guide("G_A1", vec![(100, 200), (400, 600), (800, 1500)]);
        let g_b1 = mk_guide("G_B1", vec![(100, 250), (400, 600), (800, 1520)]);
        let res_same = select_and_resolve_expressed_lr_guides(
            &[&g_a1, &g_b1],
            &chains,
            &is_trunc,
            Strand::Plus,
            false,
            &tg,
            Some(&fa),
            0,
        );
        assert_eq!(res_same.len(), 2);
        assert!(
            res_same.iter().all(|g| g.end == 1100),
            "unambiguous shared-TES Tier-1 guides must pool 3'-suffix chains to override TES, got {:?}",
            res_same.iter().map(|g| (&g.reference_id, g.end)).collect::<Vec<_>>()
        );

        // Case B: Distinct annotated g_tes (>35 bp apart: 1500 vs 1800) must NOT pool 3'-suffix chains
        // -> 1-read PAS-only PB FSM (sup=1 < 2, pa=0) stays at original g_tes!
        let g_a2 = mk_guide("G_A2", vec![(100, 200), (400, 600), (800, 1500)]);
        let g_b2 = mk_guide("G_B2", vec![(100, 250), (400, 600), (800, 1800)]);
        let res_diff = select_and_resolve_expressed_lr_guides(
            &[&g_a2, &g_b2],
            &chains,
            &is_trunc,
            Strand::Plus,
            false,
            &tg,
            Some(&fa),
            0,
        );
        let ga2 = res_diff.iter().find(|g| g.reference_id == "G_A2").unwrap();
        let gb2 = res_diff.iter().find(|g| g.reference_id == "G_B2").unwrap();
        assert_eq!(
            ga2.end, 1500,
            "ambiguous shared-intron TES must not pool 3'-suffix reads"
        );
        assert_eq!(
            gb2.end, 1800,
            "ambiguous shared-intron TES must not pool 3'-suffix reads"
        );
    }

    #[test]
    fn pure_lr_coexisting_apa_pb_and_ont_split_tpm_conservation() {
        use crate::flow::kinetics::refit_post_cutoff_quantification;
        use crate::flow::solve_nmf_flow;
        use crate::types::ScoredTranscript;

        // Reference (8,000 bp):
        // - Locus 1 (Plus): intron (200, 400), guide G_APA_P (100..1800), PAS at 1100 & 1800.
        //   20 prox reads (100..1100) + 10 distal reads (100..1800).
        // - Locus 2 (Minus): intron (3600, 3800), guide G_APA_M (2200..3900), revcomp AATAAA
        //   (TTTATT) at 2900 & 2200. 20 prox reads (2900..3900) + 10 distal reads (2200..3900).
        // - Locus 3 (Plus, anchor): intron (5200, 5400), guide G_ANCHOR (5000..5800), 70 reads
        //   so APA locus total TPM is directly comparable against a single-isoform 30-read run!
        let mut seq = vec![b'C'; 8000];
        let set_gtag_p = |buf: &mut [u8], d: usize, a: usize| {
            buf[d..d + 2].copy_from_slice(b"GT");
            buf[a - 2..a].copy_from_slice(b"AG");
        };
        let set_gtag_m = |buf: &mut [u8], d: usize, a: usize| {
            buf[d..d + 2].copy_from_slice(b"CT");
            buf[a - 2..a].copy_from_slice(b"AC");
        };
        set_gtag_p(&mut seq, 200, 400);
        seq[1074..1080].copy_from_slice(b"AATAAA");
        seq[1774..1780].copy_from_slice(b"AATAAA");

        set_gtag_m(&mut seq, 3600, 3800);
        seq[2920..2926].copy_from_slice(b"TTTATT");
        seq[2220..2226].copy_from_slice(b"TTTATT");

        set_gtag_p(&mut seq, 5200, 5400);
        seq[5774..5780].copy_from_slice(b"AATAAA");
        let (_td, fa) = make_fasta_store(&seq);

        let mk_guide = |id: &str, gname: &str, st: Strand, exons: Vec<(u32, u32)>| {
            let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
            GuideTranscript {
                chrom_id: 0,
                start: exons.first().unwrap().0,
                end: exons.last().unwrap().1,
                strand: st,
                reference_id: id.into(),
                ref_gene_name: gname.into(),
                exons,
                introns,
            }
        };
        let mk_chain = |s: u32, e: u32, st: Strand, introns: Vec<(u32, u32)>, sup: f32, pa: f32| {
            LongReadChain {
                start: s,
                end: e,
                strand: st,
                introns: SmallVec::from_vec(introns),
                support: sup,
                polya_support: pa,
                five_prime_complete: 1.0,
                is_internal_priming_suspect: false,
            }
        };

        let guides = vec![
            mk_guide(
                "G_APA_P",
                "GENE_P",
                Strand::Plus,
                vec![(100, 200), (400, 1800)],
            ),
            mk_guide(
                "G_APA_M",
                "GENE_M",
                Strand::Minus,
                vec![(2200, 3600), (3800, 3900)],
            ),
            mk_guide(
                "G_ANCHOR",
                "ANCHOR",
                Strand::Plus,
                vec![(5000, 5200), (5400, 5800)],
            ),
        ];

        for (is_ont, pa_prox, pa_dist) in [(false, 12.0f32, 6.0f32), (true, 0.0f32, 0.0f32)] {
            let tg = TileGroup {
                chrom_id: 0,
                start: 0,
                end: 8000,
                tile_indices: vec![0],
                long_read_samples: vec![LongReadTileSketch {
                    chains: vec![
                        mk_chain(100, 1100, Strand::Plus, vec![(200, 400)], 20.0, pa_prox),
                        mk_chain(100, 1800, Strand::Plus, vec![(200, 400)], 10.0, pa_dist),
                        mk_chain(2900, 3900, Strand::Minus, vec![(3600, 3800)], 20.0, pa_prox),
                        mk_chain(2200, 3900, Strand::Minus, vec![(3600, 3800)], 10.0, pa_dist),
                        mk_chain(5000, 5800, Strand::Plus, vec![(5200, 5400)], 70.0, pa_prox),
                    ],
                    tss_ends: vec![
                        (100, Strand::Plus, 30.0),
                        (3899, Strand::Minus, 30.0),
                        (5000, Strand::Plus, 70.0),
                    ],
                    tes_ends: vec![
                        (1099, Strand::Plus, 20.0),
                        (1799, Strand::Plus, 10.0),
                        (2200, Strand::Minus, 10.0),
                        (2900, Strand::Minus, 20.0),
                        (5799, Strand::Plus, 70.0),
                    ],
                    polya_tes_ends: if is_ont {
                        Vec::new()
                    } else {
                        vec![
                            (1099, Strand::Plus, pa_prox),
                            (1799, Strand::Plus, pa_dist),
                            (2200, Strand::Minus, pa_dist),
                            (2900, Strand::Minus, pa_prox),
                            (5799, Strand::Plus, pa_prox),
                        ]
                    },
                    ..Default::default()
                }],
                ..Default::default()
            };

            let mut calib = CohortCalibration {
                is_pure_long_read: true,
                ..Default::default()
            };
            calib.long_reads.push(if is_ont {
                LongReadCalibration {
                    read_count: 10_000,
                    mean_indel_rate: 0.025,
                    junc_jitter_frac: 0.15,
                    ..Default::default()
                }
            } else {
                LongReadCalibration::default()
            });

            let graphs = build_long_read_splice_graphs(&tg, &guides, &calib, Some(&fa));
            let mut cands = Vec::new();
            for g in &graphs {
                cands.extend(solve_nmf_flow(g, &calib));
            }

            // Plus strand APA pair:
            let p_cands: Vec<_> = cands
                .iter()
                .filter(|c| c.introns == vec![(200, 400)] && c.strand == Strand::Plus)
                .collect();
            assert_eq!(
                p_cands.len(),
                2,
                "Plus strand must emit 2 co-existing APA isoforms (is_ont={is_ont}), got {p_cands:?}"
            );
            let p_prox = p_cands.iter().find(|c| c.end == 1100).expect("plus prox");
            let p_dist = p_cands.iter().find(|c| c.end == 1800).expect("plus dist");
            assert_eq!(p_dist.reference_id.as_deref(), Some("G_APA_P"));
            assert_eq!(
                p_prox.reference_id, None,
                "promoted sibling must not duplicate reference_id"
            );
            assert_eq!(p_dist.ref_gene_name.as_deref(), Some("GENE_P"));
            assert_eq!(p_prox.ref_gene_name.as_deref(), Some("GENE_P"));
            assert!((p_prox.long_read_support - 20.0).abs() < 1e-3);
            assert!((p_dist.long_read_support - 10.0).abs() < 1e-3);
            assert!(
                (p_prox.cov_mean - 20.0).abs() < 1.5 && (p_dist.cov_mean - 10.0).abs() < 1.5,
                "Plus split coverage expected ~20 & ~10, got prox={} dist={} (is_ont={is_ont})",
                p_prox.cov_mean,
                p_dist.cov_mean
            );
            assert!(
                !p_dist.alt_tes.iter().any(|&t| t.abs_diff(1100) <= 25)
                    && !p_prox.alt_tes.iter().any(|&t| t.abs_diff(1800) <= 25),
                "sibling-emitted TES must not appear in the other sibling's alt_tes"
            );

            // Minus strand APA pair:
            let m_cands: Vec<_> = cands
                .iter()
                .filter(|c| c.introns == vec![(3600, 3800)] && c.strand == Strand::Minus)
                .collect();
            assert_eq!(
                m_cands.len(),
                2,
                "Minus strand must emit 2 co-existing APA isoforms (is_ont={is_ont})"
            );
            let m_prox = m_cands
                .iter()
                .find(|c| c.start == 2900)
                .expect("minus prox");
            let m_dist = m_cands
                .iter()
                .find(|c| c.start == 2200)
                .expect("minus dist");
            assert_eq!(m_dist.reference_id.as_deref(), Some("G_APA_M"));
            assert_eq!(m_prox.reference_id, None);
            assert_eq!(m_dist.ref_gene_name.as_deref(), Some("GENE_M"));
            assert_eq!(m_prox.ref_gene_name.as_deref(), Some("GENE_M"));
            assert!((m_prox.long_read_support - 20.0).abs() < 1e-3);
            assert!((m_dist.long_read_support - 10.0).abs() < 1e-3);
            assert!(
                (m_prox.cov_mean - 20.0).abs() < 1.5 && (m_dist.cov_mean - 10.0).abs() < 1.5,
                "Minus split coverage expected ~20 & ~10, got prox={} dist={} (is_ont={is_ont})",
                m_prox.cov_mean,
                m_dist.cov_mean
            );

            // TPM mass conservation vs single-isoform baseline (30 + 30 + 70 = 130 reads ->
            // each 30-read APA locus must sum to 30/130 * 1e6 = 230,769 TPM!).
            let mut scored: Vec<ScoredTranscript> = cands
                .into_iter()
                .enumerate()
                .map(|(i, c)| ScoredTranscript {
                    candidate: c,
                    raw_logit: 4.0,
                    adj_logit: 4.0,
                    conf: 0.99,
                    passed_cutoff: true,
                    gene_id: format!("G{i}"),
                    transcript_id: format!("T{i}"),
                })
                .collect();
            refit_post_cutoff_quantification(&mut scored, &calib);
            let tpm_plus: f32 = scored
                .iter()
                .filter(|st| st.candidate.introns == vec![(200, 400)])
                .map(|st| st.candidate.tpm_mean)
                .sum();
            let tpm_minus: f32 = scored
                .iter()
                .filter(|st| st.candidate.introns == vec![(3600, 3800)])
                .map(|st| st.candidate.tpm_mean)
                .sum();
            let expected_tpm = 1_000_000.0 * (30.0 / 130.0);
            assert!(
                (tpm_plus - expected_tpm).abs() / expected_tpm < 0.05,
                "Plus multi-UTR TPM sum must conserve locus mass (~{expected_tpm}), got {tpm_plus}"
            );
            assert!(
                (tpm_minus - expected_tpm).abs() / expected_tpm < 0.05,
                "Minus multi-UTR TPM sum must conserve locus mass (~{expected_tpm}), got {tpm_minus}"
            );
        }
    }

    #[test]
    fn pure_lr_apa_atract_veto_and_ont_outward_guard() {
        let g = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1800,
            strand: Strand::Plus,
            reference_id: "G_VETO".into(),
            ref_gene_name: "G_VETO".into(),
            exons: vec![(100, 200), (400, 1800)],
            introns: vec![(200, 400)],
        };
        let mk_c = |end: u32, sup: f32, pa: f32| LongReadChain {
            start: 100,
            end,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: sup,
            polya_support: pa,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };

        // 1) Genomic A-tract without PAS (even with pa = 10 >= 2) MUST NEVER be promoted!
        let mut seq_atract = vec![b'C'; 2500];
        seq_atract[1102..1112].copy_from_slice(b"AAAAAAAAAA");
        seq_atract[1774..1780].copy_from_slice(b"AATAAA");
        let (_td1, fa_atract) = make_fasta_store(&seq_atract);
        let chains_atract = vec![mk_c(1100, 20.0, 10.0), mk_c(1800, 10.0, 5.0)];
        let tg1 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 30.0)],
                tes_ends: vec![(1099, Strand::Plus, 20.0), (1799, Strand::Plus, 10.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        for is_noisy in [false, true] {
            let res = select_and_resolve_expressed_lr_guides(
                &[&g],
                &chains_atract,
                &[false, false],
                Strand::Plus,
                is_noisy,
                &tg1,
                Some(&fa_atract),
                0,
            );
            assert_eq!(
                res.len(),
                1,
                "genomic A-tract without PAS must NEVER be promoted (is_noisy={is_noisy})"
            );
            assert_eq!(res[0].end, 1800);
        }

        // 2) ONT noisy outward tail without PAS (polya_support = 0) is rejected, whereas PAS-
        // backed outward APA at the exact same coordinate IS emitted!
        let g_out = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1200,
            strand: Strand::Plus,
            reference_id: "G_ONT_OUT".into(),
            ref_gene_name: "G_ONT_OUT".into(),
            exons: vec![(100, 200), (400, 1200)],
            introns: vec![(200, 400)],
        };
        let chains_out = vec![mk_c(1200, 24.0, 0.0), mk_c(1600, 16.0, 0.0)];
        let tg2 = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 40.0)],
                tes_ends: vec![(1199, Strand::Plus, 24.0), (1599, Strand::Plus, 16.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let seq_nopas = vec![b'C'; 2500];
        let (_td2, fa_nopas) = make_fasta_store(&seq_nopas);
        let res_nopas = select_and_resolve_expressed_lr_guides(
            &[&g_out],
            &chains_out,
            &[false, false],
            Strand::Plus,
            true,
            &tg2,
            Some(&fa_nopas),
            0,
        );
        assert_eq!(
            res_nopas.len(),
            1,
            "ONT noisy outward tail without PAS must be rejected"
        );
        assert_eq!(res_nopas[0].end, 1200);

        let mut seq_out_pas = vec![b'C'; 2500];
        seq_out_pas[1574..1580].copy_from_slice(b"AATAAA");
        let (_td3, fa_out_pas) = make_fasta_store(&seq_out_pas);
        let res_pas = select_and_resolve_expressed_lr_guides(
            &[&g_out],
            &chains_out,
            &[false, false],
            Strand::Plus,
            true,
            &tg2,
            Some(&fa_out_pas),
            0,
        );
        assert_eq!(
            res_pas.len(),
            2,
            "ONT PAS-backed outward APA must be emitted as co-existing isoform"
        );
        assert!(res_pas
            .iter()
            .any(|x| x.end == 1200 && x.reference_id == "G_ONT_OUT"));
        assert!(res_pas
            .iter()
            .any(|x| x.end == 1600 && x.reference_id.is_empty()));
    }

    #[test]
    fn pure_lr_alt_tss_outward_peak_and_inward_rt_truncation_guard() {
        let mk_c = |start: u32, sup: f32| LongReadChain {
            start,
            end: 1400,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(600, 800)]),
            support: sup,
            polya_support: sup,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };

        // 1) Clean PB bimodal outward sharp alt-TSS emits 2 isoforms!
        let g_out = GuideTranscript {
            chrom_id: 0,
            start: 300,
            end: 1400,
            strand: Strand::Plus,
            reference_id: "G_TSS_OUT".into(),
            ref_gene_name: "G_TSS_OUT".into(),
            exons: vec![(300, 600), (800, 1400)],
            introns: vec![(600, 800)],
        };
        let chains_out = vec![mk_c(300, 15.0), mk_c(100, 8.0)];
        let tg_out = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 8.0), (300, Strand::Plus, 15.0)],
                tes_ends: vec![(1399, Strand::Plus, 23.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_out = select_and_resolve_expressed_lr_guides(
            &[&g_out],
            &chains_out,
            &[false, false],
            Strand::Plus,
            false,
            &tg_out,
            None,
            0,
        );
        assert_eq!(
            res_out.len(),
            2,
            "clean PB outward sharp alt-TSS must emit 2 isoforms"
        );
        assert!(res_out
            .iter()
            .any(|x| x.start == 300 && x.reference_id == "G_TSS_OUT"));
        assert!(res_out
            .iter()
            .any(|x| x.start == 100 && x.reference_id.is_empty()));

        // 2) Unanchored inward novel 5' clusters are strictly rejected on both PB and ONT
        //    (preventing 5' RT/dRNA truncation siblings while preserving outward sharp Alt-TSS).
        let g_in = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1400,
            strand: Strand::Plus,
            reference_id: "G_TSS_IN".into(),
            ref_gene_name: "G_TSS_IN".into(),
            exons: vec![(100, 600), (800, 1400)],
            introns: vec![(600, 800)],
        };
        let chains_in = vec![mk_c(100, 15.0), mk_c(350, 8.0)];
        let tg_in = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 15.0), (350, Strand::Plus, 8.0)],
                tes_ends: vec![(1399, Strand::Plus, 23.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        for is_noisy in [false, true] {
            let res_in = select_and_resolve_expressed_lr_guides(
                &[&g_in],
                &chains_in,
                &[false, false],
                Strand::Plus,
                is_noisy,
                &tg_in,
                None,
                0,
            );
            assert_eq!(
                res_in.len(),
                1,
                "unanchored inward novel 5' cluster must be strictly rejected (is_noisy={is_noisy})"
            );
        }

        // 3) Clean PB continuous 5' RT-truncation ramp (valley support >= 25% of inward peak)
        //    is strictly rejected by the bimodal valley check!
        let chains_ramp = vec![
            mk_c(100, 15.0),
            mk_c(160, 2.0),
            mk_c(210, 2.0),
            mk_c(260, 2.0),
            mk_c(350, 8.0),
        ];
        let tg_ramp = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![
                    (100, Strand::Plus, 15.0),
                    (160, Strand::Plus, 2.0),
                    (210, Strand::Plus, 2.0),
                    (260, Strand::Plus, 2.0),
                    (350, Strand::Plus, 8.0),
                ],
                tes_ends: vec![(1399, Strand::Plus, 29.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let res_ramp = select_and_resolve_expressed_lr_guides(
            &[&g_in],
            &chains_ramp,
            &[false; 5],
            Strand::Plus,
            false,
            &tg_ramp,
            None,
            0,
        );
        assert_eq!(
            res_ramp.len(),
            1,
            "continuous PB 5' RT-truncation ramp must be rejected by bimodal valley check"
        );
    }

    #[test]
    fn pure_lr_denovo_and_hybrid_bit_exact_invariance() {
        use crate::flow::solve_nmf_flow;

        // Same bimodal APA locus (20 prox AATAAA @ 1100 + 10 dist AATAAA @ 1800):
        // - De novo `--long` (guides = &[]): MUST emit exactly 1 canonical transcript (multi_utr = 0)
        //   with full 30-read support!
        // - Hybrid (`is_pure_long_read = false`): never enters `select_and_resolve_expressed_lr_guides`
        //   or `split_snapped_chains_for_multi_utr_guides` (`guide_transcripts` unchanged).
        let mut seq = vec![b'C'; 2500];
        seq[200..202].copy_from_slice(b"GT");
        seq[398..400].copy_from_slice(b"AG");
        seq[1074..1080].copy_from_slice(b"AATAAA");
        seq[1774..1780].copy_from_slice(b"AATAAA");
        let (_td, fa) = make_fasta_store(&seq);

        let mk_chain = |end: u32, sup: f32, pa: f32| LongReadChain {
            start: 100,
            end,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: sup,
            polya_support: pa,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };
        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 2500,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                chains: vec![mk_chain(1100, 20.0, 12.0), mk_chain(1800, 10.0, 6.0)],
                tss_ends: vec![(100, Strand::Plus, 30.0)],
                tes_ends: vec![(1099, Strand::Plus, 20.0), (1799, Strand::Plus, 10.0)],
                polya_tes_ends: vec![(1099, Strand::Plus, 12.0), (1799, Strand::Plus, 6.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut calib = CohortCalibration {
            is_pure_long_read: true,
            ..Default::default()
        };
        calib.long_reads.push(LongReadCalibration::default());

        let graphs_dn = build_long_read_splice_graphs(&tg, &[], &calib, Some(&fa));
        let mut cands_dn = Vec::new();
        for g in &graphs_dn {
            assert!(g.guide_transcripts.is_empty());
            cands_dn.extend(solve_nmf_flow(g, &calib));
        }
        assert_eq!(
            cands_dn.len(),
            1,
            "de novo --long must stay invariant with 1 canonical transcript (multi_utr = 0)"
        );
        assert!((cands_dn[0].long_read_support - 30.0).abs() < 1e-3);

        // Hybrid invariance check: `finalize_fused_graph` with `is_pure_long_read = false`
        // skips `select_and_resolve_expressed_lr_guides` and `split_snapped_chains_for_multi_utr_guides`.
        let guide = GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 1800,
            strand: Strand::Plus,
            reference_id: "G_HYB".into(),
            ref_gene_name: "G_HYB".into(),
            exons: vec![(100, 200), (400, 1800)],
            introns: vec![(200, 400)],
        };
        let mut hyb_graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1800,
            strand: Strand::Plus,
            is_pure_long_read: false,
            guide_transcripts: vec![guide.clone()],
            ..Default::default()
        };
        let hyb_calib = CohortCalibration::default();
        let raw_chains = vec![mk_chain(1100, 20.0, 12.0), mk_chain(1800, 10.0, 6.0)];
        finalize_fused_graph(
            &mut hyb_graph,
            raw_chains.clone(),
            None,
            false,
            false,
            &[&guide],
            Some(&raw_chains),
            (0, 2500),
            &tg,
            &hyb_calib,
            Some(&fa),
            0,
        );
        assert_eq!(
            hyb_graph.guide_transcripts.len(),
            1,
            "hybrid mode must never promote extra multi-UTR guides"
        );
        assert_eq!(hyb_graph.guide_transcripts[0].reference_id, "G_HYB");
    }

    #[test]
    fn pure_lr_fix1_multiguide_no_decoy_resurrection_and_ref_id_dedup_priority() {
        let mut seq = vec![b'C'; 3000];
        seq[1174..1180].copy_from_slice(b"AATAAA");
        seq[1574..1580].copy_from_slice(b"AATAAA");
        let (_td, fa) = make_fasta_store(&seq);

        let mk_guide = |id: &str, exons: Vec<(u32, u32)>| {
            let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
            GuideTranscript {
                chrom_id: 0,
                start: exons.first().unwrap().0,
                end: exons.last().unwrap().1,
                strand: Strand::Plus,
                reference_id: id.into(),
                ref_gene_name: "GENE_MG".into(),
                exons,
                introns,
            }
        };
        let mk_c = |end: u32, sup: f32, pa: f32| LongReadChain {
            start: 100,
            end,
            strand: Strand::Plus,
            introns: SmallVec::from_vec(vec![(200, 400)]),
            support: sup,
            polya_support: pa,
            five_prime_complete: 1.0,
            is_internal_priming_suspect: false,
        };

        // Bug #1 regression: Multi-guide IC with G_A=(100,1200) and unexpressed 0-read decoy
        // G_B_DECOY=(100,2500) sharing ONLY start=100, plus a novel APA cluster at (100,1600):
        // - G_B_DECOY must NEVER be resurrected (neither at 2500 nor stealing its reference_id for 1600)!
        // - (100,1600) must be emitted cleanly via Fix 1 with `reference_id == ""`.
        let g_a = mk_guide("G_A", vec![(100, 200), (400, 1200)]);
        let g_b_decoy = mk_guide("G_B_DECOY", vec![(100, 200), (400, 2500)]);
        let chains = vec![mk_c(1200, 24.0, 16.0), mk_c(1600, 16.0, 10.0)];
        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 3000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tss_ends: vec![(100, Strand::Plus, 40.0)],
                tes_ends: vec![(1199, Strand::Plus, 24.0), (1599, Strand::Plus, 16.0)],
                polya_tes_ends: vec![(1199, Strand::Plus, 16.0), (1599, Strand::Plus, 10.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        for is_noisy in [false, true] {
            let res = select_and_resolve_expressed_lr_guides(
                &[&g_a, &g_b_decoy],
                &chains,
                &[false, false],
                Strand::Plus,
                is_noisy,
                &tg,
                Some(&fa),
                0,
            );
            assert!(
                !res.iter().any(|g| g.reference_id == "G_B_DECOY"),
                "0-read multi-guide decoy sharing only TSS must NEVER be resurrected (is_noisy={is_noisy}), got {:?}",
                res.iter().map(|g| (&g.reference_id, g.end)).collect::<Vec<_>>()
            );
            assert_eq!(res.len(), 2);
            assert!(res.iter().any(|g| g.end == 1200 && g.reference_id == "G_A"));
            assert!(res
                .iter()
                .any(|g| g.end == 1600 && g.reference_id.is_empty()));
        }

        // Genuinely matching 2nd guide G_C=(100,1620) (within ±150 bp on BOTH start and end)
        // DOES match the secondary cluster and preserves `reference_id == "G_C"`!
        let g_c = mk_guide("G_C", vec![(100, 200), (400, 1620)]);
        let res_match = select_and_resolve_expressed_lr_guides(
            &[&g_a, &g_c],
            &chains,
            &[false, false],
            Strand::Plus,
            false,
            &tg,
            Some(&fa),
            0,
        );
        assert_eq!(res_match.len(), 2);
        assert!(res_match
            .iter()
            .any(|g| g.reference_id == "G_A" && g.end == 1200));
        assert!(res_match
            .iter()
            .any(|g| g.reference_id == "G_C" && g.end == 1620));

        // Bug #2 regression: exact-exon dedup must always keep non-empty annotated `reference_id`
        // over an empty `""` promoted sibling regardless of input order!
        let mut dup_list = vec![
            mk_guide("", vec![(100, 200), (400, 1200)]),
            mk_guide("ENST_ANNOT_1", vec![(100, 200), (400, 1200)]),
        ];
        dedup_admitted_guides_by_exons(&mut dup_list);
        assert_eq!(dup_list.len(), 1);
        assert_eq!(
            dup_list[0].reference_id, "ENST_ANNOT_1",
            "annotated reference_id must win over empty promoted reference_id on exact-exon dedup"
        );
    }
}
