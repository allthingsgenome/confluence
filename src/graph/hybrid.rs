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

use crate::graph::filters::splice_dinucleotide_logodds;
use crate::io::fasta::FastaStore;
use crate::sketch::long_read::LONG_READ_END_CLUSTER_TOL_BP;
use crate::types::{
    CohortCalibration, EdgeKind, ExonNode, GraphEdge, LongReadChain, PhasedSubpath, SpliceGraph,
    Strand, TileGroup,
};

/// Maximum coordinate jitter (bp) when snapping noisy ONT/long-read splice sites to short-read
/// junctions or canonical FASTA dinucleotides.
pub const ONT_SPLICE_SNAP_TOL_BP: u32 = 12;

/// Minimum `five_prime_complete` score required for a nested long-read chain to nominate a new
/// internal TSS edge (`SourceToExon` on `+`, `ExonToSink` on `-`).
pub const FIVE_PRIME_TRUNCATED_THRESH: f32 = 0.45;

/// Minimum intron length (bp) enforced during FASTA motif-guided snapping.
const MIN_SNAP_INTRON_LEN: u32 = 20;

/// Minimum support to add a canonical (`GT-AG`/`GC-AG`) long-read intron missing from short reads
/// in hybrid mode (eliminating 1-2 read PacBio/ONT splicing artifacts while preserving real rescue).
const MIN_NOVEL_CANONICAL_LR_JUNC_SUPPORT: f32 = 3.0;

/// Minimum support to add a novel long-read junction missing from short reads when no FASTA is given.
const MIN_NOVEL_LR_JUNC_SUPPORT_NO_FASTA: f32 = 4.0;

/// Minimum support to add a novel non-canonical long-read junction when FASTA is supplied.
const MIN_NOVEL_NONCANONICAL_LR_JUNC_SUPPORT: f32 = 8.0;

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

    for (gi, raw_chains) in assigned.into_iter().enumerate() {
        if !raw_chains.is_empty() {
            fuse_chains_into_single_graph(
                &mut graphs[gi],
                raw_chains,
                &sr_juncs_per_graph[gi],
                tile_group,
                calib,
                fasta,
                chrom_id,
            );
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
                if !strands_compatible(c.strand, target_strand) {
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
        tile_group,
        calib,
        fasta,
        chrom_id,
    );
}

fn fuse_chains_into_single_graph(
    graph: &mut SpliceGraph,
    raw_chains: Vec<LongReadChain>,
    sr_junctions: &[(u32, u32, f32)],
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    let is_pure_long_read = graph.exons.is_empty();
    let target_strand = graph.strand;

    // 2. Snap each long-read chain's introns (±12 bp to short-read edges or FASTA GT-AG/GC-AG)
    //    and re-collapse jittered chains whose snapped introns become identical.
    let mut snapped_chains = snap_and_collapse_chains(raw_chains, sr_junctions, fasta, chrom_id);
    if snapped_chains.is_empty() {
        return;
    }

    // 3. Score 5' completeness (nascent TSS pause + BoundaryNet p_tss + sibling/graph nesting)
    //    and detect internal poly(A) priming (genomic A-tract + no PAS + no nascent TTZ drop).
    let sibling_nested = compute_5p_sibling_nesting(&snapped_chains, target_strand);
    let mut is_5p_truncated_flags = vec![false; snapped_chains.len()];

    for idx in 0..snapped_chains.len() {
        let eff_strand = if snapped_chains[idx].strand != Strand::Unstranded {
            snapped_chains[idx].strand
        } else {
            target_strand
        };
        let (has_sib, max_sib_supp) = sibling_nested[idx];
        let (fp_score, is_nested) = score_five_prime_completeness(
            &snapped_chains[idx],
            eff_strand,
            has_sib,
            max_sib_supp,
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
            .filter(|c2| {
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
            .map(|c2| c2.support)
            .sum();

        snapped_chains[idx].is_internal_priming_suspect = detect_internal_priming(
            &snapped_chains[idx],
            tes_group_supp,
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
    //    - In pure long-read mode, build exons, contiguous edges, splice edges, and valid TSS/TES.
    //    - In hybrid mode, add high-support canonical missing junctions/exons and valid TSS/TES.
    if is_pure_long_read {
        build_pure_long_read_graph_topology(
            graph,
            &snapped_chains,
            &is_5p_truncated_flags,
            n_samples,
            fasta,
            chrom_id,
        );
    } else {
        augment_hybrid_graph_topology(
            graph,
            &snapped_chains,
            &is_5p_truncated_flags,
            n_samples,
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

/// Builds standalone `SpliceGraph`s directly from long-read chains in a `TileGroup`
/// (pure `--long` or `--long + --nascent` mode without short-read `--rna` inputs).
pub fn build_long_read_splice_graphs(
    tile_group: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) -> Vec<SpliceGraph> {
    if tile_group.long_read_samples.is_empty() {
        return Vec::new();
    }

    let mut chains_by_strand: BTreeMap<Strand, Vec<(u32, u32)>> = BTreeMap::new();
    for lr in &tile_group.long_read_samples {
        for c in &lr.chains {
            if c.start < c.end && c.support > 0.0 && c.support.is_finite() {
                chains_by_strand
                    .entry(c.strand)
                    .or_default()
                    .push((c.start, c.end));
            }
        }
    }

    let mut graphs = Vec::new();
    for (strand, mut intervals) in chains_by_strand {
        intervals.sort_unstable();
        let mut loci: Vec<(u32, u32)> = Vec::new();
        for (s, e) in intervals {
            if let Some(last) = loci.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            loci.push((s, e));
        }

        for (ls, le) in loci {
            let mut g = SpliceGraph {
                chrom_id: tile_group.chrom_id,
                start: ls,
                end: le,
                strand,
                has_nascent_locus: !tile_group.nascent_samples.is_empty()
                    && !calib.nascent.is_empty(),
                ..Default::default()
            };
            fuse_long_reads_into_graph(&mut g, tile_group, calib, fasta, tile_group.chrom_id);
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
    if raw_score >= 2.0 {
        // Already exact GT-AG canonical splice site.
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

fn snap_and_collapse_chains(
    raw_chains: Vec<LongReadChain>,
    sr_junctions: &[(u32, u32, f32)],
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) -> Vec<LongReadChain> {
    struct RawObs {
        start: u32,
        end: u32,
        support: f32,
        polya_support: f32,
    }

    type IntronKey = (Strand, SmallVec<[(u32, u32); 6]>);
    let mut grouped: BTreeMap<IntronKey, Vec<RawObs>> = BTreeMap::new();

    for c in raw_chains {
        let mut snapped_introns: SmallVec<[(u32, u32); 6]> =
            SmallVec::with_capacity(c.introns.len());
        for &(d, a) in &c.introns {
            let (sd, sa) = snap_intron_coords(d, a, c.strand, sr_junctions, fasta, chrom_id);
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
fn score_five_prime_completeness(
    chain: &LongReadChain,
    strand: Strand,
    has_longer_5p_sibling: bool,
    max_sibling_support: f32,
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
        let supp_ratio = if max_sibling_support > 0.0 {
            chain.support / (chain.support + max_sibling_support)
        } else {
            0.3
        };
        if local_p_tss >= 0.55 {
            (0.55 * local_p_tss + 0.25 * supp_ratio + 0.10).clamp(0.0, 1.0)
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

    let eff_supp = chain.support.max(tes_group_support);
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

fn build_pure_long_read_graph_topology(
    graph: &mut SpliceGraph,
    chains: &[LongReadChain],
    is_5p_truncated: &[bool],
    n_samples: usize,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
) {
    let strand = graph.strand;

    // Collect exon blocks from all non-artifact chains (keep multi-exon chains for exons/introns;
    // skip single-exon internal-priming or 5'-truncated artifacts).
    let mut raw_blocks: Vec<(u32, u32, f32)> = Vec::new();
    let mut cuts: BTreeSet<u32> = BTreeSet::new();
    let mut intron_support: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    let mut valid_tss_coords: BTreeSet<u32> = BTreeSet::new();
    let mut valid_tes_coords: BTreeSet<u32> = BTreeSet::new();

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
            cuts.insert(d);
            cuts.insert(a);
            *intron_support.entry((d, a)).or_insert(0.0) += c.support;
        }
        if !trunc_5p {
            let tss = match strand {
                Strand::Minus => c.end,
                Strand::Plus | Strand::Unstranded => c.start,
            };
            cuts.insert(tss);
            valid_tss_coords.insert(tss);
        }
        if !prime_3p {
            let tes = match strand {
                Strand::Minus => c.start,
                Strand::Plus | Strand::Unstranded => c.end,
            };
            cuts.insert(tes);
            valid_tes_coords.insert(tes);
        }
    }

    if raw_blocks.is_empty() {
        return;
    }

    // Merge covered intervals to identify contiguous exonic islands.
    let mut cov_spans: Vec<(u32, u32)> = raw_blocks.iter().map(|&(s, e, _)| (s, e)).collect();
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

    // Contiguous edges where at least one long-read exon block spans the boundary.
    for i in 0..num_exons.saturating_sub(1) {
        if exons[i].end == exons[i + 1].start {
            let bpos = exons[i].end;
            let span_cov: f32 = raw_blocks
                .iter()
                .filter(|&&(bs, be, _)| bs < bpos && bpos < be)
                .map(|&(_, _, supp)| supp)
                .sum();
            if span_cov > 0.0 {
                edges.push(GraphEdge {
                    id: edges.len(),
                    from: i,
                    to: i + 1,
                    kind: EdgeKind::Contiguous,
                    cov_per_sample: vec![span_cov; n_samples],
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

    // Splice edges from snapped introns.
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

    // Terminal SourceToExon / ExonToSink edges respecting strand & nascent truncation/priming gates.
    for i in 0..num_exons {
        let (tss_pos, tes_pos) = match strand {
            Strand::Minus => (exons[i].end, exons[i].start),
            Strand::Plus | Strand::Unstranded => (exons[i].start, exons[i].end),
        };
        let is_left_terminal = in_deg[i] == 0;
        let is_right_terminal = out_deg[i] == 0;

        let is_tss = valid_tss_coords.contains(&tss_pos)
            || match strand {
                Strand::Minus => is_right_terminal && valid_tss_coords.is_empty(),
                Strand::Plus | Strand::Unstranded => {
                    is_left_terminal && valid_tss_coords.is_empty()
                }
            };
        let is_tes = valid_tes_coords.contains(&tes_pos)
            || match strand {
                Strand::Minus => is_left_terminal && valid_tes_coords.is_empty(),
                Strand::Plus | Strand::Unstranded => {
                    is_right_terminal && valid_tes_coords.is_empty()
                }
            };

        exons[i].is_tss_candidate = is_tss;
        exons[i].is_tes_candidate = is_tes;
        if is_tss {
            exons[i].p_tss = 0.75;
        }
        if is_tes {
            exons[i].p_tes = 0.75;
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

    graph.chrom_id = chrom_id;
    graph.start = exons.first().unwrap().start;
    graph.end = exons.last().unwrap().end;
    graph.source_node = source_node;
    graph.sink_node = sink_node;
    graph.exons = exons;
    graph.edges = edges;
}

#[allow(clippy::too_many_arguments)]
fn augment_hybrid_graph_topology(
    graph: &mut SpliceGraph,
    chains: &[LongReadChain],
    is_5p_truncated: &[bool],
    n_samples: usize,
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
    // criteria (blocking 1-2 read PacBio artifacts and low-fraction internal exon splits).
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

        let pure_graphs = build_long_read_splice_graphs(&tg_pure, &pure_calib, Some(&fa));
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
}
