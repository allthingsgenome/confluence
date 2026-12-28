use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use smallvec::SmallVec;

use crate::flow::haplotype::{extract_locus_snv_phasing, SampleLocusSnvInput};
use crate::graph::filters::{
    bins_10bp_mean, filter_junctions_with_context, filter_retained_introns_and_baselines, rle_mean,
    rle_mean_and_cv, FilteredJunction, UnretainedBaselineMap,
};
use crate::io::fasta::FastaStore;
use crate::types::{
    BoundaryOutput, BoundaryStrandPreds, CohortCalibration, EdgeKind, ExonNode, FastHashMap,
    FastHasher, GraphEdge, GuideTranscript, JunctionKey, JunctionStats, NascentCalibration,
    NascentTu, PhasedSubpath, RnaCalibration, SnvTransConflict, SpliceGraph, Strand, StrandMode,
    TileGroup, TileSnvPairLink, TileSnvSite, BOUNDARY_PEAK_THRESHOLD,
};

type FastHashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FastHasher>>;
/// Strand-compatible SNV-to-junction link `(snv_pos, donor, acceptor, ref_cnt, alt_cnt)`.
type ProjectedSnvJuncLink = (u32, u32, u32, u32, u32);

#[derive(Copy, Clone, Debug, Default)]
struct CutpointFlags {
    is_donor: bool,
    is_acceptor: bool,
    is_tss: bool,
    is_tes: bool,
    is_guide_start: bool,
    is_guide_end: bool,
    is_cov_start: bool,
    is_cov_end: bool,
}

#[derive(Copy, Clone, Debug)]
struct BoundaryPeak {
    pos: u32,
    prob: f32,
}

#[derive(Clone, Debug)]
struct IndexedPhasedSubpath {
    min_donor: u32,
    max_acceptor: u32,
    sample_idx: usize,
    chain: SmallVec<[(u32, u32); 4]>,
    count: u32,
}

/// Pre-projected per-`(TileGroup, Strand)` RNA and nascent signals, computed ONCE per strand
/// and queried in `O(log M + locus_items)` via binary search (`partition_point`).
pub struct ProjectedStrandSignals<'a> {
    pub chrom_id: usize,
    pub strand: Strand,
    pub n_rna: usize,
    pub n_nasc: usize,
    pub sense_covs: Vec<Vec<(u32, u32, f32)>>,
    pub anti_covs: Vec<Vec<(u32, u32, f32)>>,
    pub frag_spans: Vec<Vec<(u32, u32, f32)>>,
    pub polya_clips_3p: Vec<Vec<(u32, f32)>>,
    pub starts_5p: Vec<Vec<(u32, f32)>>,
    pub ends_3p: Vec<Vec<(u32, f32)>>,
    /// Sorted by `JunctionKey` (`donor`, `acceptor`, `strand`) per sample.
    pub juncs_per_sample: Vec<Vec<(JunctionKey, JunctionStats)>>,
    pub nasc_10bp: Vec<Vec<(u32, f32)>>,
    pub nasc_1bp: Vec<Cow<'a, [(u32, f32)]>>,
    pub nasc_rle: Vec<Cow<'a, [(u32, u32, f32)]>>,
    /// Phased multi-junction chains sorted by `min_donor`.
    phased_indexed: Vec<IndexedPhasedSubpath>,
    /// Per-sample verified het SNV sites sorted by `pos` (empty when `-f` omitted).
    snv_sites_per_sample: Vec<Vec<TileSnvSite>>,
    /// Per-sample strand-compatible `(snv_pos, donor, acceptor, ref_cnt, alt_cnt)` sorted by `snv_pos`.
    snv_junc_links_per_sample: Vec<Vec<ProjectedSnvJuncLink>>,
    /// Per-sample verified het SNV pair links sorted by `(pos1, pos2)`.
    snv_pair_links_per_sample: Vec<Vec<TileSnvPairLink>>,
    has_any_snv: bool,
    /// Sorted 1-bp refined peaks from `BoundaryStrandPreds` (empty if absent).
    sorted_refined_tss: Vec<(u32, f32)>,
    sorted_refined_tes: Vec<(u32, f32)>,
}

impl<'a> ProjectedStrandSignals<'a> {
    /// Projects all RNA and nascent signals for `(tile_group, strand)` ONCE.
    pub fn build(
        tile_group: &'a TileGroup,
        strand: Strand,
        calib: &CohortCalibration,
        boundary_preds: Option<&BoundaryStrandPreds>,
    ) -> Self {
        let n_rna = tile_group.rna_samples.len().max(calib.rna.len());
        let n_nasc = tile_group.nascent_samples.len().max(calib.nascent.len());

        let mut sense_covs = Vec::with_capacity(n_rna);
        let mut anti_covs = Vec::with_capacity(n_rna);
        let mut frag_spans = Vec::with_capacity(n_rna);
        let mut polya_clips_3p = Vec::with_capacity(n_rna);
        let mut starts_5p = Vec::with_capacity(n_rna);
        let mut ends_3p = Vec::with_capacity(n_rna);
        let mut juncs_per_sample = Vec::with_capacity(n_rna);
        let mut phased_indexed: Vec<IndexedPhasedSubpath> = Vec::new();
        let mut snv_sites_per_sample: Vec<Vec<TileSnvSite>> = Vec::with_capacity(n_rna);
        let mut snv_junc_links_per_sample: Vec<Vec<ProjectedSnvJuncLink>> =
            Vec::with_capacity(n_rna);
        let mut snv_pair_links_per_sample: Vec<Vec<TileSnvPairLink>> = Vec::with_capacity(n_rna);
        let mut has_any_snv = false;

        for s in 0..n_rna {
            if s < tile_group.rna_samples.len() {
                let (sc, ac) = tile_group.rna_sense_antisense_cov(s, strand, calib);
                let fs = tile_group.rna_sense_frag_span(s, strand, calib);
                let pc3 = tile_group.rna_resolved_polya_clips_3p(s, strand, calib);
                let s5 = tile_group.rna_resolved_starts_5p(s, strand, calib);
                let e3 = tile_group.rna_resolved_ends_3p(s, strand, calib);
                let juncs = tile_group.rna_resolved_junctions(s, calib);

                let sk = &tile_group.rna_samples[s];
                let mode = calib
                    .rna
                    .get(s)
                    .map(|c| c.strand_mode)
                    .unwrap_or(StrandMode::Unstranded);
                if !sk.phased_subpaths.is_empty() && !sk.junctions.is_empty() {
                    for (idx_chain, cnt) in &sk.phased_subpaths {
                        if idx_chain.len() < 2 || *cnt == 0 {
                            continue;
                        }
                        let mut chain: SmallVec<[(u32, u32); 4]> =
                            SmallVec::with_capacity(idx_chain.len());
                        let mut min_donor = u32::MAX;
                        let mut max_acceptor = 0u32;
                        let mut ok = true;
                        for &j_idx in idx_chain {
                            let Some((rk, st)) = sk.junctions.get(j_idx as usize) else {
                                ok = false;
                                break;
                            };
                            if rk.donor >= rk.acceptor {
                                ok = false;
                                break;
                            }
                            let j_strand = resolve_raw_junc_strand(rk, st, mode);
                            if !strands_compatible(j_strand, strand) {
                                ok = false;
                                break;
                            }
                            min_donor = min_donor.min(rk.donor);
                            max_acceptor = max_acceptor.max(rk.acceptor);
                            chain.push((rk.donor, rk.acceptor));
                        }
                        if ok && chain.len() >= 2 && min_donor < max_acceptor {
                            phased_indexed.push(IndexedPhasedSubpath {
                                min_donor,
                                max_acceptor,
                                sample_idx: s,
                                chain,
                                count: *cnt,
                            });
                        }
                    }
                }

                if !sk.snv_sites.is_empty() && !sk.snv_junc_links.is_empty() {
                    let mut links: Vec<(u32, u32, u32, u32, u32)> =
                        Vec::with_capacity(sk.snv_junc_links.len());
                    for l in &sk.snv_junc_links {
                        if let Some((rk, st)) = sk.junctions.get(l.junc_idx as usize) {
                            if rk.donor < rk.acceptor {
                                let j_strand = resolve_raw_junc_strand(rk, st, mode);
                                if strands_compatible(j_strand, strand) {
                                    links.push((
                                        l.snv_pos,
                                        rk.donor,
                                        rk.acceptor,
                                        l.ref_cnt,
                                        l.alt_cnt,
                                    ));
                                }
                            }
                        }
                    }
                    if !links.is_empty() {
                        has_any_snv = true;
                        snv_sites_per_sample.push(sk.snv_sites.clone());
                        snv_junc_links_per_sample.push(links);
                        snv_pair_links_per_sample.push(sk.snv_pair_links.clone());
                    } else {
                        snv_sites_per_sample.push(Vec::new());
                        snv_junc_links_per_sample.push(Vec::new());
                        snv_pair_links_per_sample.push(Vec::new());
                    }
                } else {
                    snv_sites_per_sample.push(Vec::new());
                    snv_junc_links_per_sample.push(Vec::new());
                    snv_pair_links_per_sample.push(Vec::new());
                }

                sense_covs.push(sc);
                anti_covs.push(ac);
                frag_spans.push(fs);
                polya_clips_3p.push(pc3);
                starts_5p.push(s5);
                ends_3p.push(e3);
                juncs_per_sample.push(juncs);
            } else {
                sense_covs.push(Vec::new());
                anti_covs.push(Vec::new());
                frag_spans.push(Vec::new());
                polya_clips_3p.push(Vec::new());
                starts_5p.push(Vec::new());
                ends_3p.push(Vec::new());
                juncs_per_sample.push(Vec::new());
                snv_sites_per_sample.push(Vec::new());
                snv_junc_links_per_sample.push(Vec::new());
                snv_pair_links_per_sample.push(Vec::new());
            }
        }

        phased_indexed.sort_unstable_by_key(|p| (p.min_donor, p.max_acceptor, p.sample_idx));

        let mut nasc_10bp = Vec::with_capacity(n_nasc);
        let mut nasc_1bp: Vec<Cow<'a, [(u32, f32)]>> = Vec::with_capacity(n_nasc);
        let mut nasc_rle: Vec<Cow<'a, [(u32, u32, f32)]>> = Vec::with_capacity(n_nasc);
        for m in 0..n_nasc {
            if m < tile_group.nascent_samples.len() {
                nasc_10bp.push(tile_group.nascent_active_10bp(m, strand, calib));
                if let Some(sl) = tile_group.nascent_active_1bp_slice(m, strand, calib) {
                    if !sl.is_empty() {
                        nasc_1bp.push(Cow::Borrowed(sl));
                        nasc_rle.push(Cow::Borrowed(&[]));
                    } else if let Some(rle) = tile_group.nascent_active_rle_slice(m, strand, calib)
                    {
                        nasc_1bp.push(Cow::Borrowed(&[]));
                        nasc_rle.push(Cow::Borrowed(rle));
                    } else {
                        nasc_1bp.push(Cow::Borrowed(&[]));
                        nasc_rle.push(Cow::Borrowed(&[]));
                    }
                } else {
                    nasc_1bp.push(Cow::Owned(tile_group.nascent_active_1bp(m, strand, calib)));
                    nasc_rle.push(Cow::Borrowed(&[]));
                }
            } else {
                nasc_10bp.push(Vec::new());
                nasc_1bp.push(Cow::Borrowed(&[]));
                nasc_rle.push(Cow::Borrowed(&[]));
            }
        }

        let (sorted_refined_tss, sorted_refined_tes) = if let Some(bp) = boundary_preds {
            let mut rt = bp.refined_tss.clone();
            if !rt.windows(2).all(|w| w[0].0 <= w[1].0) {
                rt.sort_by_key(|&(pos, _)| pos);
            }
            let mut re = bp.refined_tes.clone();
            if !re.windows(2).all(|w| w[0].0 <= w[1].0) {
                re.sort_by_key(|&(pos, _)| pos);
            }
            (rt, re)
        } else {
            (Vec::new(), Vec::new())
        };

        Self {
            chrom_id: tile_group.chrom_id,
            strand,
            n_rna,
            n_nasc,
            sense_covs,
            anti_covs,
            frag_spans,
            polya_clips_3p,
            starts_5p,
            ends_3p,
            juncs_per_sample,
            nasc_10bp,
            nasc_1bp,
            nasc_rle,
            phased_indexed,
            snv_sites_per_sample,
            snv_junc_links_per_sample,
            snv_pair_links_per_sample,
            has_any_snv,
            sorted_refined_tss,
            sorted_refined_tes,
        }
    }
}

/// Builds a cohort `SpliceGraph` for a single strand-specific locus `[locus_start, locus_end)`
/// inside `tile_group` (convenience wrapper projecting the `TileGroup` once).
#[allow(clippy::too_many_arguments)]
pub fn build_splice_graph(
    tile_group: &TileGroup,
    chrom_id: usize,
    locus_start: u32,
    locus_end: u32,
    strand: Strand,
    boundary_preds: Option<&BoundaryStrandPreds>,
    nascent_tus: &[NascentTu],
    guides: &[GuideTranscript],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) -> SpliceGraph {
    let proj = ProjectedStrandSignals::build(tile_group, strand, calib, boundary_preds);
    build_splice_graph_from_projected(
        &proj,
        chrom_id,
        locus_start,
        locus_end,
        boundary_preds,
        nascent_tus,
        guides,
        calib,
        fasta,
    )
}

/// Computes mean coverage over `[win_start, win_end) \ union(excluded)` from a sorted
/// non-overlapping RLE coverage slice, counting all non-excluded bases (including 0-coverage gaps)
/// in the denominator. Returns `None` iff `non_excluded_bp == 0`.
fn rle_mean_excluding(
    cov: &[(u32, u32, f32)],
    win_start: u32,
    win_end: u32,
    excluded: &[(u32, u32)],
) -> Option<f32> {
    if win_end <= win_start {
        return None;
    }
    if excluded.is_empty()
        || !excluded
            .iter()
            .any(|&(es, ee)| es < win_end && ee > win_start)
    {
        return Some(rle_mean(cov, win_start, win_end));
    }

    let mut clipped: Vec<(u32, u32)> = excluded
        .iter()
        .filter_map(|&(es, ee)| {
            let cs = es.max(win_start);
            let ce = ee.min(win_end);
            if ce > cs {
                Some((cs, ce))
            } else {
                None
            }
        })
        .collect();

    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(clipped.len());
    if !clipped.is_empty() {
        clipped.sort_unstable();
        let mut cur = clipped[0];
        for &(s, e) in &clipped[1..] {
            if s <= cur.1 {
                cur.1 = cur.1.max(e);
            } else {
                merged.push(cur);
                cur = (s, e);
            }
        }
        merged.push(cur);
    }

    let mut comp_spans: Vec<(u32, u32)> = Vec::with_capacity(merged.len() + 1);
    let mut cursor = win_start;
    for &(ex_s, ex_e) in &merged {
        if ex_s > cursor {
            comp_spans.push((cursor, ex_s));
        }
        cursor = cursor.max(ex_e);
    }
    if cursor < win_end {
        comp_spans.push((cursor, win_end));
    }

    let non_excluded_bp: u64 = comp_spans.iter().map(|&(cs, ce)| (ce - cs) as u64).sum();
    if non_excluded_bp == 0 {
        return None;
    }

    let mut total_mass = 0.0f64;
    for &(cs, ce) in &comp_spans {
        let idx = cov.partition_point(|seg| seg.1 <= cs);
        for &(s, e, d) in &cov[idx..] {
            if s >= ce {
                break;
            }
            let ov_s = s.max(cs);
            let ov_e = e.min(ce);
            if ov_e > ov_s && d > 0.0 {
                total_mass += ((ov_e - ov_s) as f64) * (d as f64);
            }
        }
    }

    Some((total_mass / (non_excluded_bp as f64)) as f32)
}

/// Builds a cohort `SpliceGraph` for `[locus_start, locus_end)` by slicing pre-projected
/// `ProjectedStrandSignals` in `O(log M + locus_items)` with zero `TileGroup` cloning.
#[allow(clippy::too_many_arguments)]
pub fn build_splice_graph_from_projected(
    proj: &ProjectedStrandSignals,
    chrom_id: usize,
    locus_start: u32,
    locus_end: u32,
    boundary_preds: Option<&BoundaryStrandPreds>,
    nascent_tus: &[NascentTu],
    guides: &[GuideTranscript],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) -> SpliceGraph {
    build_splice_graph_from_projected_with_excluded_bg(
        proj,
        chrom_id,
        locus_start,
        locus_end,
        boundary_preds,
        nascent_tus,
        guides,
        calib,
        fasta,
        &[],
    )
}

/// Builds a cohort `SpliceGraph` for `[locus_start, locus_end)` by slicing pre-projected
/// `ProjectedStrandSignals` in `O(log M + locus_items)` while excluding `excluded_spans`
/// (e.g. neighboring same-strand sub-loci) from the `±2000 bp` flanking background estimate.
#[allow(clippy::too_many_arguments)]
pub fn build_splice_graph_from_projected_with_excluded_bg(
    proj: &ProjectedStrandSignals,
    chrom_id: usize,
    locus_start: u32,
    locus_end: u32,
    boundary_preds: Option<&BoundaryStrandPreds>,
    nascent_tus: &[NascentTu],
    guides: &[GuideTranscript],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    excluded_spans: &[(u32, u32)],
) -> SpliceGraph {
    let n_rna = proj.n_rna;
    let n_nasc = proj.n_nasc;
    let strand = proj.strand;
    let default_rna_calib = RnaCalibration::default();
    let default_nasc_calib = NascentCalibration::default();

    // 1. Filter overlapping -G guide transcripts belonging to this locus
    // Allow 5'/3' UTR coverage dropoff outside [locus_start, locus_end) (up to 2000 bp)
    // when at least one guide exon overlaps [locus_start, locus_end).
    let ext_lo = locus_start.saturating_sub(2000);
    let ext_hi = locus_end.saturating_add(2000);
    let local_guides: Vec<GuideTranscript> = guides
        .iter()
        .filter(|g| {
            g.chrom_id == chrom_id
                && strands_compatible(g.strand, strand)
                && !g.exons.is_empty()
                && g.start >= ext_lo
                && g.end <= ext_hi
                && g.exons
                    .iter()
                    .any(|&(es, ee)| es < locus_end && ee > locus_start)
        })
        .cloned()
        .collect();

    let eff_start = local_guides
        .iter()
        .map(|g| g.start)
        .fold(locus_start, u32::min);
    let eff_end = local_guides.iter().map(|g| g.end).fold(locus_end, u32::max);

    // 2. Slice RNA locus coverage & junctions via O(log M) binary search
    let mut rna_locus_cov: Vec<f32> = Vec::with_capacity(n_rna);
    let mut juncs_per_sample: Vec<Vec<(JunctionKey, JunctionStats)>> = Vec::with_capacity(n_rna);

    for s in 0..n_rna {
        rna_locus_cov.push(rle_mean(&proj.sense_covs[s], eff_start, eff_end));

        let sample_j = &proj.juncs_per_sample[s];
        let start_idx = sample_j.partition_point(|(jk, _)| jk.donor < eff_start);
        let mut loc_j = Vec::new();
        for (jk, st) in &sample_j[start_idx..] {
            if jk.donor >= eff_end {
                break;
            }
            if jk.acceptor <= eff_end
                && jk.donor < jk.acceptor
                && strands_compatible(jk.strand, strand)
            {
                if jk.strand == Strand::Unstranded && strand != Strand::Unstranded {
                    if let Some(fa) = fasta {
                        let opp = match strand {
                            Strand::Plus => Strand::Minus,
                            Strand::Minus => Strand::Plus,
                            Strand::Unstranded => Strand::Unstranded,
                        };
                        let p_cur = crate::graph::filters::splice_dinucleotide_logodds(
                            Some(fa),
                            chrom_id,
                            jk.donor,
                            jk.acceptor,
                            strand,
                        );
                        let p_opp = crate::graph::filters::splice_dinucleotide_logodds(
                            Some(fa),
                            chrom_id,
                            jk.donor,
                            jk.acceptor,
                            opp,
                        );
                        if p_opp > p_cur && p_opp > 0.0 {
                            continue;
                        }
                    }
                }
                let mut resolved_jk = *jk;
                if resolved_jk.strand == Strand::Unstranded && strand != Strand::Unstranded {
                    resolved_jk.strand = strand;
                }
                loc_j.push((resolved_jk, st.clone()));
            }
        }
        juncs_per_sample.push(loc_j);
    }

    // 3. Evaluate nascent locus signal via O(log M) binary search
    let mut nasc_locus_signal: Vec<f32> = Vec::with_capacity(n_nasc);
    let mut nasc_active_per_track: Vec<bool> = Vec::with_capacity(n_nasc);

    for (m, n10) in proj.nasc_10bp.iter().enumerate().take(n_nasc) {
        let sig = bins_10bp_mean(n10, eff_start, eff_end);
        let nc = calib.nascent.get(m).unwrap_or(&default_nasc_calib);
        nasc_active_per_track.push(sig > nc.noise_floor);
        nasc_locus_signal.push(sig);
    }

    let has_nascent_locus = calib.has_nascent_locus(&rna_locus_cov, &nasc_locus_signal);
    let mut matched_nasc_mask = vec![false; n_nasc];
    let mut matched_active_nascent_tracks: Vec<usize> = Vec::new();
    if has_nascent_locus {
        for m in 0..n_nasc {
            if !nasc_active_per_track[m] {
                continue;
            }
            let is_matched = if calib.rna.is_empty() {
                true
            } else {
                (0..n_rna).any(|s| {
                    let mu = calib.rna.get(s).map_or(0.05, |r| r.mu_bg);
                    rna_locus_cov[s] > 2.0 * mu && calib.affinity.is_matched(s, m)
                })
            };
            if is_matched {
                matched_nasc_mask[m] = true;
                matched_active_nascent_tracks.push(m);
            }
        }
    }

    // 4. Filter splice junctions via exact Bayes LLR (computed before locus_bg so nested-antisense
    //    locus_bg de-contamination applies strictly to unspliced single-exon loci and never alters
    //    spliced multi-exon parent loci or intronic smear islands inside spliced genes).
    let sense_slices: Vec<&[(u32, u32, f32)]> =
        proj.sense_covs.iter().map(|v| v.as_slice()).collect();
    let locus_active_samples = (0..n_rna)
        .filter(|&s| {
            let mu = calib.rna.get(s).map_or(0.05, |r| r.mu_bg);
            rna_locus_cov[s] >= (2.0 * mu).max(0.5)
        })
        .count()
        .max(1);
    let filtered_juncs: Vec<FilteredJunction> = filter_junctions_with_context(
        &juncs_per_sample,
        calib,
        fasta,
        chrom_id,
        eff_start,
        eff_end,
        &local_guides,
        locus_active_samples,
        Some(&sense_slices),
    );

    let mut unique_introns: Vec<(u32, u32)> = filtered_juncs
        .iter()
        .map(|fj| (fj.key.donor, fj.key.acceptor))
        .collect();
    unique_introns.sort_unstable();
    unique_introns.dedup();

    // 5. Compute locus_bg_per_sample (never mistaking pre-mRNA or opposite-strand genes for decoy bg).
    //    For unspliced stranded loci (>=500 bp) nested antisense inside an expressed opposite-strand
    //    host gene (e.g. KCNQ1OT1 inside KCNQ1):
    //    (a) In stranded libraries with genuine sense expression and >=20x opposite-strand flank
    //        dominance (true ~1% library strand leakage), deduct conservative 2% leakage from flanks.
    //    (b) In mixed stranded+unstranded cohorts, prevent unstranded samples from measuring the
    //        spanning opposite-strand host gene as `locus_bg`, scaling stranded `locus_bg` by each
    //        sample's depth `norm_factor` (invariant to `mu_bg`).
    let allow_nested_antisense_bg_fix = strand != Strand::Unstranded
        && unique_introns.is_empty()
        && eff_end.saturating_sub(eff_start) >= 500;
    let mut locus_bg_per_sample = vec![0.0_f32; n_rna];
    let mut stranded_bg_norms: Vec<f32> = Vec::new();
    let mut any_stranded_nested_antisense = false;
    let win_l_s = eff_start.saturating_sub(2000);
    let win_r_e = eff_end.saturating_add(2000);

    for (s, sense_cov) in proj.sense_covs.iter().enumerate().take(n_rna) {
        let rc = calib.rna.get(s).unwrap_or(&default_rna_calib);
        let is_stranded_sample =
            strand != Strand::Unstranded && rc.strand_mode != StrandMode::Unstranded;
        if !is_stranded_sample {
            continue;
        }
        let mut left_opt = rle_mean_excluding(sense_cov, win_l_s, eff_start, excluded_spans);
        let mut right_opt = rle_mean_excluding(sense_cov, eff_end, win_r_e, excluded_spans);

        if allow_nested_antisense_bg_fix {
            let body_sense = rna_locus_cov[s];
            let body_anti = rle_mean(&proj.anti_covs[s], eff_start, eff_end);
            let genuine_sense =
                body_sense > (2.0 * rc.mu_bg).max(0.5) && body_sense > 0.10 * body_anti;
            let dominant_sense =
                body_sense >= (5.0 * rc.mu_bg).max(3.0) && body_sense > 0.50 * body_anti;
            let left_anti = rle_mean(&proj.anti_covs[s], win_l_s, eff_start);
            let right_anti = rle_mean(&proj.anti_covs[s], eff_end, win_r_e);
            let raw_l = left_opt.unwrap_or(0.0);
            let raw_r = right_opt.unwrap_or(0.0);
            let anti_floor = (2.0 * rc.mu_bg).max(1.0);
            if dominant_sense
                && body_anti >= anti_floor
                && left_anti >= anti_floor
                && right_anti >= anti_floor
                && (left_anti > 2.0 * raw_l || right_anti > 2.0 * raw_r)
            {
                any_stranded_nested_antisense = true;
            }
            if genuine_sense {
                if let Some(l) = left_opt.as_mut() {
                    if left_anti >= 20.0 * (*l) {
                        *l = (*l - 0.02 * left_anti).max(0.0);
                    }
                }
                if let Some(r) = right_opt.as_mut() {
                    if right_anti >= 20.0 * (*r) {
                        *r = (*r - 0.02 * right_anti).max(0.0);
                    }
                }
            }
        }
        let bg_opt = match (left_opt, right_opt) {
            (Some(l), Some(r)) => Some(l.min(r)),
            (Some(l), None) => Some(l),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        };
        let locus_bg = match bg_opt {
            Some(bg_est) if bg_est > 2.0 * rc.mu_bg => bg_est.max(rc.mu_bg),
            _ => rc.mu_bg,
        };
        locus_bg_per_sample[s] = locus_bg;
        stranded_bg_norms.push(locus_bg / rc.norm_factor.max(1.0));
    }

    let median_stranded_bg_norm = if stranded_bg_norms.is_empty() {
        0.0_f32
    } else {
        stranded_bg_norms.sort_by(|a, b| a.total_cmp(b));
        let m = stranded_bg_norms.len();
        if m % 2 == 1 {
            stranded_bg_norms[m / 2]
        } else {
            0.5 * (stranded_bg_norms[m / 2 - 1] + stranded_bg_norms[m / 2])
        }
    };

    for (s, sense_cov) in proj.sense_covs.iter().enumerate().take(n_rna) {
        let rc = calib.rna.get(s).unwrap_or(&default_rna_calib);
        let is_stranded_sample =
            strand != Strand::Unstranded && rc.strand_mode != StrandMode::Unstranded;
        if is_stranded_sample {
            continue;
        }
        let left_opt = rle_mean_excluding(sense_cov, win_l_s, eff_start, excluded_spans);
        let right_opt = rle_mean_excluding(sense_cov, eff_end, win_r_e, excluded_spans);
        let bg_opt = match (left_opt, right_opt) {
            (Some(l), Some(r)) => Some(l.min(r)),
            (Some(l), None) => Some(l),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        };
        let raw_bg = match bg_opt {
            Some(bg_est) if bg_est > 2.0 * rc.mu_bg => bg_est.max(rc.mu_bg),
            _ => rc.mu_bg,
        };
        let locus_bg = if allow_nested_antisense_bg_fix
            && !stranded_bg_norms.is_empty()
            && any_stranded_nested_antisense
        {
            (median_stranded_bg_norm * rc.norm_factor.max(1.0))
                .min(raw_bg)
                .max(rc.mu_bg)
        } else {
            raw_bg
        };
        locus_bg_per_sample[s] = locus_bg;
    }

    // 6. Filter retained introns via nascent-calibrated NB LLR (single pass also yields unretained baselines + intron cov cache)
    let nasc_10_slices: Vec<&[(u32, f32)]> = proj.nasc_10bp.iter().map(|v| v.as_slice()).collect();
    let est_nodes = (unique_introns.len() * 2 + 4).max(4);
    let (retained_introns, unretained_baselines, intron_cov_cache) =
        filter_retained_introns_and_baselines(
            &unique_introns,
            &sense_slices,
            &nasc_10_slices,
            has_nascent_locus,
            &nasc_active_per_track,
            calib,
            est_nodes,
        );
    let mut retained_set: FastHashSet<(u32, u32)> = FastHashSet::default();
    retained_set.reserve(retained_introns.len());
    for ri in &retained_introns {
        retained_set.insert((ri.donor, ri.acceptor));
    }

    // 7. Extract TSS & TES peaks from BoundaryStrandPreds in O(log P + P_locus)
    let (tss_peaks, tes_peaks) = extract_boundary_peaks(
        boundary_preds,
        &proj.sorted_refined_tss,
        &proj.sorted_refined_tes,
        eff_start,
        eff_end,
        &proj.starts_5p,
        &proj.ends_3p,
    );

    // 8. Build minimal non-overlapping ExonNode partition
    let mut fixed_anchors: BTreeSet<u32> = BTreeSet::new();
    let mut donor_set: BTreeSet<u32> = BTreeSet::new();
    let mut acceptor_set: BTreeSet<u32> = BTreeSet::new();
    for &(d, a) in &unique_introns {
        fixed_anchors.insert(d);
        fixed_anchors.insert(a);
        donor_set.insert(d);
        acceptor_set.insert(a);
    }

    for g in &local_guides {
        for &(es, ee) in &g.exons {
            if es < ee && es >= eff_start && ee <= eff_end {
                fixed_anchors.insert(es);
                fixed_anchors.insert(ee);
            }
        }
    }

    // R1.1: Trim outer 5'/3' total-RNA bleed/readthrough flanks strictly outside fixed_anchors
    // toward calibrated low-pre-mRNA (polyA-like) samples when 1-of-N active polyA guard passes.
    let polya_ctx = compute_cohort_polya_weights(calib, n_rna);
    let (eff_start, eff_end) = trim_outer_flanks_polya(
        eff_start,
        eff_end,
        strand,
        &fixed_anchors,
        &donor_set,
        &acceptor_set,
        &local_guides,
        &sense_slices,
        &proj.starts_5p,
        &proj.ends_3p,
        calib,
        &polya_ctx,
    );

    let mut cutpoints: BTreeMap<u32, CutpointFlags> = BTreeMap::new();
    cutpoints.entry(eff_start).or_default();
    cutpoints.entry(eff_end).or_default();

    for &(d, a) in &unique_introns {
        cutpoints.entry(d).or_default().is_donor = true;
        cutpoints.entry(a).or_default().is_acceptor = true;
    }

    for g in &local_guides {
        for &(es, ee) in &g.exons {
            if es < ee && es >= eff_start && ee <= eff_end {
                cutpoints.entry(es).or_default().is_guide_start = true;
                cutpoints.entry(ee).or_default().is_guide_end = true;
            }
        }
    }

    let frag_slices: Vec<&[(u32, u32, f32)]> =
        proj.frag_spans.iter().map(|v| v.as_slice()).collect();

    let mut junc_cov_map: FastHashMap<(u32, u32), Vec<f32>> = FastHashMap::default();
    let mut donor_max_cov: FastHashMap<u32, Vec<f32>> = FastHashMap::default();
    let mut acceptor_max_cov: FastHashMap<u32, Vec<f32>> = FastHashMap::default();
    if !unique_introns.is_empty() {
        junc_cov_map.reserve(filtered_juncs.len());
        for fj in &filtered_juncs {
            junc_cov_map
                .entry((fj.key.donor, fj.key.acceptor))
                .and_modify(|v| {
                    for (s, &c) in fj.cov_per_sample.iter().enumerate() {
                        if s < v.len() {
                            v[s] = v[s].max(c);
                        }
                    }
                })
                .or_insert_with(|| fj.cov_per_sample.clone());
            donor_max_cov
                .entry(fj.key.donor)
                .and_modify(|v| {
                    for (s, &c) in fj.cov_per_sample.iter().enumerate() {
                        if s < v.len() {
                            v[s] = v[s].max(c);
                        }
                    }
                })
                .or_insert_with(|| fj.cov_per_sample.clone());
            acceptor_max_cov
                .entry(fj.key.acceptor)
                .and_modify(|v| {
                    for (s, &c) in fj.cov_per_sample.iter().enumerate() {
                        if s < v.len() {
                            v[s] = v[s].max(c);
                        }
                    }
                })
                .or_insert_with(|| fj.cov_per_sample.clone());
        }
    }

    // Collect genuinely spliced-out introns (PSI = w / (w + ic) >= 0.50 AND w >= 0.05 * flank_max)
    // across BOTH all samples (preserving unstranded polyA reads on already strand-resolved
    // `unique_introns`!) AND stranded-only samples (preventing deep unstranded polyA coverage
    // lacking XS tags from diluting stranded-only junction support). Excludes retained introns.
    let req_str_cut = strand != Strand::Unstranded
        && calib
            .rna
            .iter()
            .any(|r| r.strand_mode != StrandMode::Unstranded);
    let real_spliced_juncs: Vec<(u32, u32, f32, f32, f32)> = {
        let mut out: Vec<(u32, u32, f32, f32, f32)> = Vec::new();
        for &(d, a) in &unique_introns {
            if a <= d || retained_set.contains(&(d, a)) {
                continue;
            }
            let mut tot_w_all = 0.0_f32;
            let mut tot_ic_all = 0.0_f32;
            let mut tot_lf_all = 0.0_f32;
            let mut tot_rf_all = 0.0_f32;
            let mut tot_w_str = 0.0_f32;
            let mut tot_ic_str = 0.0_f32;
            let mut tot_lf_str = 0.0_f32;
            let mut tot_rf_str = 0.0_f32;
            let ilen = a - d;
            let (ic_s, ic_e) = if ilen >= 40 { (d + 10, a - 10) } else { (d, a) };
            for (s, slice) in sense_slices.iter().enumerate() {
                let w = junc_cov_map
                    .get(&(d, a))
                    .and_then(|v| v.get(s))
                    .copied()
                    .unwrap_or(0.0);
                let w_pos = if w.is_finite() && w > 0.0 { w } else { 0.0 };
                let ic = rle_mean(slice, ic_s, ic_e);
                let lf = rle_mean(slice, d.saturating_sub(50), d);
                let rf = rle_mean(slice, a, a.saturating_add(50));
                tot_w_all += w_pos;
                tot_ic_all += ic;
                tot_lf_all += lf;
                tot_rf_all += rf;
                let is_str = !req_str_cut
                    || calib
                        .rna
                        .get(s)
                        .map(|r| r.strand_mode)
                        .unwrap_or(StrandMode::Unstranded)
                        != StrandMode::Unstranded;
                if is_str {
                    tot_w_str += w_pos;
                    tot_ic_str += ic;
                    tot_lf_str += lf;
                    tot_rf_str += rf;
                }
            }
            let flank_all = tot_lf_all.max(tot_rf_all);
            let psi_all = if tot_w_all > 0.0 {
                tot_w_all / (tot_w_all + tot_ic_all)
            } else {
                0.0
            };
            let ok_all = tot_w_all > 0.0
                && psi_all >= 0.50
                && (flank_all <= 0.0 || tot_w_all >= 0.05 * flank_all);

            let flank_str = tot_lf_str.max(tot_rf_str);
            let psi_str = if tot_w_str > 0.0 {
                tot_w_str / (tot_w_str + tot_ic_str)
            } else {
                0.0
            };
            let ok_str = req_str_cut
                && tot_w_str > 0.0
                && flank_str > 0.0
                && psi_str >= 0.50
                && tot_w_str >= 0.05 * flank_str;

            if ok_all || ok_str {
                let best_psi = match (ok_all, ok_str) {
                    (true, true) => psi_all.max(psi_str),
                    (true, false) => psi_all,
                    (false, true) => psi_str,
                    (false, false) => 0.0,
                };
                out.push((d, a, tot_w_all, tot_w_str, best_psi));
            }
        }
        out
    };
    let locus_len_cut = eff_end.saturating_sub(eff_start).max(1);
    let is_unspliced_locus = if real_spliced_juncs.is_empty() {
        true
    } else {
        let mut spans: Vec<(u32, u32)> = real_spliced_juncs
            .iter()
            .map(|&(d, a, _, _, _)| (d, a))
            .collect();
        let max_psi = real_spliced_juncs
            .iter()
            .map(|&(_, _, _, _, psi)| psi)
            .fold(0.0_f32, f32::max);
        coalesce_spans(&mut spans);
        let tot_bp: u32 = spans.iter().map(|&(d, a)| a.saturating_sub(d)).sum();
        spans.len() == 1
            && tot_bp < 400
            && (tot_bp as f32) < 0.05 * (locus_len_cut as f32)
            && max_psi < 0.75
    };
    let is_unspliced_domain = |lo: u32, hi: u32, all_cov: f32, str_cov: f32| -> bool {
        if is_unspliced_locus || real_spliced_juncs.is_empty() {
            return true;
        }
        let w_lo = lo.saturating_sub(12_000);
        let w_hi = hi.saturating_add(12_000);
        let min_w_all = 0.02 * all_cov;
        let min_w_str = if req_str_cut && str_cov > 0.0 {
            Some(0.02 * str_cov)
        } else {
            None
        };
        let mut local_spans: Vec<(u32, u32)> = Vec::new();
        let mut max_psi = 0.0_f32;
        for &(d, a, tot_w_all, tot_w_str, psi) in &real_spliced_juncs {
            let weight_ok = tot_w_all >= min_w_all
                || min_w_str.is_some_and(|ms| tot_w_str > 0.0 && tot_w_str >= ms);
            if d < w_hi && a > w_lo && weight_ok {
                local_spans.push((d, a));
                if psi > max_psi {
                    max_psi = psi;
                }
            }
        }
        if local_spans.is_empty() {
            return true;
        }
        coalesce_spans(&mut local_spans);
        let tot_bp: u32 = local_spans.iter().map(|&(d, a)| a.saturating_sub(d)).sum();
        local_spans.len() == 1
            && tot_bp < 400
            && (tot_bp as f32) < 0.05 * (locus_len_cut as f32)
            && max_psi < 0.75
    };

    // Pre-identify overwhelmingly unspliced minor cryptic exitrons ONLY inside predominantly
    // unspliced domains (`is_unspliced_domain(d, a, all_f, str_f)`). Spliced multi-exon genes
    // retain EXACT v1.0 `effective_retained_set == retained_set` so 2-read readthrough/cryptic
    // introns in 3' UTRs NEVER bypass `contiguous_crosses_unretained_safely` and cause fusions!
    let mut constitutive_exitrons: FastHashSet<(u32, u32)> = FastHashSet::default();
    let mut effective_retained_set = retained_set.clone();
    if !unique_introns.is_empty() {
        for &(d, a) in &unique_introns {
            let allow_cryptic_exitron = if is_unspliced_locus {
                true
            } else {
                let mut all_f = 0.0_f32;
                let mut str_f = 0.0_f32;
                for (s, sl) in sense_slices.iter().enumerate() {
                    let lf = rle_mean(sl, d.saturating_sub(50), d);
                    let rf = rle_mean(sl, a, a.saturating_add(50));
                    let fm = lf.max(rf);
                    all_f += fm;
                    if !req_str_cut
                        || calib
                            .rna
                            .get(s)
                            .map(|r| r.strand_mode)
                            .unwrap_or(StrandMode::Unstranded)
                            != StrandMode::Unstranded
                    {
                        str_f += fm;
                    }
                }
                is_unspliced_domain(d, a, all_f, str_f)
            };
            if allow_cryptic_exitron
                && is_minor_cryptic_exitron_interval(
                    d,
                    a,
                    strand,
                    &unique_introns,
                    &retained_set,
                    &junc_cov_map,
                    &sense_slices,
                    &frag_slices,
                    calib,
                )
            {
                constitutive_exitrons.insert((d, a));
                effective_retained_set.insert((d, a));
            }
        }
    }

    // Identify ultra-low-fraction (<~2.4%-PSI, >=40:1 unspliced-to-spliced) trace cryptic
    // exitrons inside deep (>=100x flank, >=50x interior) verified unspliced domains so we do
    // NOT emit spurious `EdgeKind::Splice` edges for them (e.g. secondary-only 1.3%-PSI MALAT1
    // exitrons where IRLS can otherwise dump 70x splice-weight flow onto a 2-exon parasite and
    // starve the intact full-length single-exon lncRNA). Preserves `fixed_anchors`/`cutpoints`
    // and `constitutive_exitrons` so boundary guards and contiguous traversal stay invariant;
    // never runs on spliced multi-exon genes (`constitutive_exitrons` is empty there), `-G`
    // guide introns, or real 1-of-N tissue-specific spliced isoforms (>=3.2% PSI in active sample).
    let mut trace_cryptic_exitrons: FastHashSet<(u32, u32)> = FastHashSet::default();
    if !constitutive_exitrons.is_empty() {
        let mut guide_intron_set: FastHashSet<(u32, u32)> = FastHashSet::default();
        for g in &local_guides {
            for &(gd, ga) in &g.introns {
                guide_intron_set.insert((gd, ga));
            }
        }
        for &(d, a) in &constitutive_exitrons {
            if guide_intron_set.contains(&(d, a)) {
                continue;
            }
            let junc_vec = junc_cov_map.get(&(d, a));
            let mut tot_junc = 0.0_f32;
            let mut tot_seg = 0.0_f32;
            let mut tot_flank = 0.0_f32;
            let mut tot_junc_all = 0.0_f32;
            let mut tot_seg_all = 0.0_f32;
            let mut any_deep = false;
            let mut max_norm_flank = 0.0_f32;
            let mut per_sample_stats: SmallVec<[(f32, f32, f32, f32); 16]> =
                SmallVec::with_capacity(n_rna);
            for (s, sl) in sense_slices.iter().enumerate() {
                let seg_s = rle_mean(sl, d, a);
                let lf_s = rle_mean(sl, d.saturating_sub(50), d);
                let rf_s = rle_mean(sl, a, a.saturating_add(50));
                let flank_s = lf_s.min(rf_s);
                let junc_s = junc_vec
                    .and_then(|v| v.get(s))
                    .copied()
                    .filter(|c| c.is_finite() && *c > 0.0)
                    .unwrap_or(0.0);
                let norm_f = calib
                    .rna
                    .get(s)
                    .map(|r| {
                        if r.norm_factor.is_finite() {
                            r.norm_factor.max(1.0)
                        } else {
                            1.0
                        }
                    })
                    .unwrap_or(1.0);
                let norm_flank = flank_s / norm_f;
                tot_junc_all += junc_s;
                tot_seg_all += seg_s;
                let is_elig = !req_str_cut
                    || calib
                        .rna
                        .get(s)
                        .map(|r| r.strand_mode)
                        .unwrap_or(StrandMode::Unstranded)
                        != StrandMode::Unstranded;
                if is_elig {
                    tot_junc += junc_s;
                    tot_seg += seg_s;
                    tot_flank += flank_s;
                    if seg_s >= 50.0 && flank_s >= 100.0 {
                        any_deep = true;
                    }
                    if norm_flank > max_norm_flank {
                        max_norm_flank = norm_flank;
                    }
                }
                per_sample_stats.push((seg_s, flank_s, junc_s, norm_flank));
            }
            if !any_deep
                || tot_junc_all <= 0.0
                || tot_seg < 40.0 * tot_junc
                || tot_flank < 40.0 * tot_junc
                || tot_seg_all < 40.0 * tot_junc_all
            {
                continue;
            }
            let min_active_norm = 0.05 * max_norm_flank;
            let all_active_trace =
                per_sample_stats
                    .iter()
                    .all(|&(seg_s, flank_s, junc_s, norm_flank)| {
                        if junc_s <= 0.0
                            || norm_flank < min_active_norm
                            || (flank_s < 10.0 && junc_s < 5.0)
                        {
                            true
                        } else {
                            seg_s >= 30.0 * junc_s && flank_s >= 30.0 * junc_s
                        }
                    });
            if all_active_trace {
                trace_cryptic_exitrons.insert((d, a));
            }
        }
    }

    // Coverage island start/end boundaries inside locus (where pooled coverage > 0),
    // bridging narrow (<= 50 bp), PE-bridged (<= 150 bp), and (for unspliced loci)
    // micro-gap / low-complexity repeat dips inside continuous exons.
    let mut pooled_cov = build_pooled_cov(&sense_slices, eff_start, eff_end);
    bridge_pooled_cov_mappability_dips(
        &mut pooled_cov,
        &fixed_anchors,
        &sense_slices,
        &frag_slices,
        strand,
        is_unspliced_locus,
        chrom_id,
        fasta,
        boundary_preds,
        &proj.sorted_refined_tss,
        &proj.sorted_refined_tes,
        calib,
    );
    bridge_pooled_cov_low_depth_exon_gaps(
        &mut pooled_cov,
        &donor_set,
        &acceptor_set,
        &fixed_anchors,
        &sense_slices,
        boundary_preds,
        &proj.sorted_refined_tss,
        &proj.sorted_refined_tes,
        calib,
    );
    for &(cs, ce, _) in &pooled_cov {
        if cs >= eff_start && cs <= eff_end {
            cutpoints.entry(cs).or_default().is_cov_start = true;
        }
        if ce >= eff_start && ce <= eff_end {
            cutpoints.entry(ce).or_default().is_cov_end = true;
        }
    }

    // Add BoundaryNet TSS / TES peaks (avoiding < 5 bp slivers next to splice/guide anchors,
    // and guarding continuous exons against spurious internal cuts lacking a real coverage drop-off).
    // Classify unspliced domains at each candidate internal cut using `real_spliced_juncs`
    // (PSI >= 0.50, ±12 kb, ignoring trace <2%-body 5'-tip splices and accounting for mixed
    // stranded+unstranded cohorts via min(all_cov, stranded_cov_if_pos)).
    let is_unspliced_at_cut_pos = |pos: u32, all_cov: f32, str_cov: f32| -> bool {
        is_unspliced_domain(pos, pos, all_cov, str_cov)
    };
    let local_in_covs_pair = |pos: u32, is_tss: bool| -> (f32, f32) {
        let is_left_outside = match (strand, is_tss) {
            (Strand::Minus, true) => false,
            (Strand::Minus, false) => true,
            (_, true) => true,
            (_, false) => false,
        };
        let (is_s, is_e) = if is_left_outside {
            (pos, pos.saturating_add(50).min(eff_end))
        } else {
            (pos.saturating_sub(50).max(eff_start), pos)
        };
        let mut all_c = 0.0_f32;
        let mut str_c = 0.0_f32;
        for (s, sl) in sense_slices.iter().enumerate() {
            let v = rle_mean(sl, is_s, is_e);
            all_c += v;
            if !req_str_cut
                || calib
                    .rna
                    .get(s)
                    .map(|r| r.strand_mode)
                    .unwrap_or(StrandMode::Unstranded)
                    != StrandMode::Unstranded
            {
                str_c += v;
            }
        }
        (all_c, str_c)
    };
    let mut kept_tss_cuts: BTreeSet<u32> = BTreeSet::new();
    let mut kept_tes_cuts: BTreeSet<u32> = BTreeSet::new();
    for pk in &tss_peaks {
        if pk.pos > eff_start && pk.pos < eff_end && !near_any(&fixed_anchors, pk.pos, 5) && {
            let local_nasc_pause = has_nascent_locus
                && has_strong_local_nascent_tss_pause(
                    pk.pos,
                    strand,
                    eff_start,
                    eff_end,
                    &matched_active_nascent_tracks,
                    &proj.nasc_10bp,
                    calib,
                );
            let (all_c, str_c) = local_in_covs_pair(pk.pos, true);
            let unspliced_at_cut = is_unspliced_at_cut_pos(pk.pos, all_c, str_c);
            should_keep_internal_boundary_cut(
                pk.pos,
                pk.prob,
                true,
                unspliced_at_cut,
                strand,
                chrom_id,
                fasta,
                has_nascent_locus,
                0.0,
                local_nasc_pause,
                false,
                &fixed_anchors,
                &sense_slices,
                &tss_peaks,
                None,
                &proj.starts_5p,
                calib,
                &polya_ctx,
            )
        } {
            cutpoints.entry(pk.pos).or_default().is_tss = true;
            kept_tss_cuts.insert(pk.pos);
        }
    }
    for pk in &tes_peaks {
        if pk.pos > eff_start && pk.pos < eff_end && !near_any(&fixed_anchors, pk.pos, 5) && {
            let local_ttz_drop = if has_nascent_locus {
                compute_local_nascent_ttz_drop(
                    pk.pos,
                    strand,
                    eff_start,
                    eff_end,
                    &matched_active_nascent_tracks,
                    &proj.nasc_10bp,
                    boundary_preds,
                    nascent_tus,
                    calib,
                )
            } else {
                0.0
            };
            let strong_pas = has_strong_pas_at_tes(fasta, chrom_id, pk.pos, strand);
            let (all_c, str_c) = local_in_covs_pair(pk.pos, false);
            let unspliced_at_cut = is_unspliced_at_cut_pos(pk.pos, all_c, str_c);
            should_keep_internal_boundary_cut(
                pk.pos,
                pk.prob,
                false,
                unspliced_at_cut,
                strand,
                chrom_id,
                fasta,
                has_nascent_locus,
                local_ttz_drop,
                false,
                strong_pas,
                &fixed_anchors,
                &sense_slices,
                &tss_peaks,
                Some(&kept_tss_cuts),
                &proj.starts_5p,
                calib,
                &polya_ctx,
            )
        } {
            cutpoints.entry(pk.pos).or_default().is_tes = true;
            kept_tes_cuts.insert(pk.pos);
        }
    }

    let cut_vec: Vec<(u32, CutpointFlags)> = cutpoints.into_iter().collect();

    // Identify which elementary segments [c_i, c_{i+1}) are exonic ExonNodes
    let mut exon_intervals: Vec<(u32, u32)> = Vec::new();
    for w in cut_vec.windows(2) {
        let (a, fl) = w[0];
        let (b, fr) = w[1];
        if a >= b {
            continue;
        }
        let covered_by_guide = local_guides
            .iter()
            .any(|g| g.exons.iter().any(|&(es, ee)| es <= a && b <= ee));
        if covered_by_guide {
            exon_intervals.push((a, b));
            continue;
        }

        let seg_cov = rle_mean(&pooled_cov, a, b);
        if seg_cov <= 0.0 {
            continue;
        }

        if !unique_introns.is_empty()
            && is_pure_intronic_gap(
                a,
                b,
                fl,
                fr,
                &unique_introns,
                &effective_retained_set,
                &constitutive_exitrons,
                &unretained_baselines,
                &junc_cov_map,
                &donor_max_cov,
                &acceptor_max_cov,
                &sense_slices,
                calib,
            )
        {
            continue;
        }
        exon_intervals.push((a, b));
    }

    if exon_intervals.is_empty() && eff_end > eff_start && !pooled_cov.is_empty() {
        for &(cs, ce, _) in &pooled_cov {
            let s = cs.max(eff_start);
            let e = ce.min(eff_end);
            if s < e {
                exon_intervals.push((s, e));
            }
        }
    }

    // Build ExonNode structs with per-sample coverage stats
    let num_exons = exon_intervals.len();
    let mut exons: Vec<ExonNode> = Vec::with_capacity(num_exons);
    let mut exon_upstream_5p_cov: Vec<Vec<f32>> = Vec::with_capacity(num_exons);
    let mut exon_first100_5p_cov: Vec<Vec<f32>> = Vec::with_capacity(num_exons);
    let mut exon_polya_clip_3p: Vec<Vec<f32>> = Vec::with_capacity(num_exons);
    let mut start_to_node: FastHashMap<u32, usize> = FastHashMap::default();
    start_to_node.reserve(num_exons);
    let mut end_to_node: FastHashMap<u32, usize> = FastHashMap::default();
    end_to_node.reserve(num_exons);

    for (idx, &(es, ee)) in exon_intervals.iter().enumerate() {
        start_to_node.insert(es, idx);
        end_to_node.insert(ee, idx);

        let (tss_pos, tes_pos) = match strand {
            Strand::Minus => (ee, es),
            Strand::Plus | Strand::Unstranded => (es, ee),
        };
        let in_len = ee.saturating_sub(es).min(100);
        let (up_s, up_e, in_s, in_e) = match strand {
            Strand::Minus => (ee, ee.saturating_add(100), ee.saturating_sub(in_len), ee),
            Strand::Plus | Strand::Unstranded => {
                (es.saturating_sub(100), es, es, es.saturating_add(in_len))
            }
        };

        let mut cov_per_sample = Vec::with_capacity(n_rna);
        let mut cov_cv_per_sample = Vec::with_capacity(n_rna);
        let mut up_cov_s = Vec::with_capacity(n_rna);
        let mut in_cov_s = Vec::with_capacity(n_rna);
        let mut clip_3p_s = Vec::with_capacity(n_rna);
        for (s, sense_cov) in proj.sense_covs.iter().enumerate().take(n_rna) {
            let (m, cv) = rle_mean_and_cv(sense_cov, es, ee);
            cov_per_sample.push(m);
            cov_cv_per_sample.push(cv);
            up_cov_s.push(rle_mean(sense_cov, up_s, up_e));
            in_cov_s.push(rle_mean(sense_cov, in_s, in_e));
            let clip_w = if strand == Strand::Unstranded {
                0.0
            } else {
                proj.polya_clips_3p
                    .get(s)
                    .map(|v| {
                        let lo = tes_pos.saturating_sub(15);
                        let hi = tes_pos.saturating_add(15);
                        let i0 = v.partition_point(|&(p, _)| p < lo);
                        v[i0..]
                            .iter()
                            .take_while(|&&(p, _)| p <= hi)
                            .map(|&(_, c)| c)
                            .sum()
                    })
                    .unwrap_or(0.0)
            };
            clip_3p_s.push(clip_w);
        }
        exon_upstream_5p_cov.push(up_cov_s);
        exon_first100_5p_cov.push(in_cov_s);
        exon_polya_clip_3p.push(clip_3p_s);

        let adj_intron_cov_per_sample = if unique_introns.is_empty() {
            locus_bg_per_sample.clone()
        } else {
            let mut adj_indices: SmallVec<[usize; 4]> = SmallVec::new();
            for (u_idx, &(d, a)) in unique_introns.iter().enumerate() {
                if a == es || d == ee {
                    adj_indices.push(u_idx);
                }
            }
            if adj_indices.is_empty() {
                locus_bg_per_sample.clone()
            } else {
                let denom = adj_indices.len() as f32;
                (0..n_rna)
                    .map(|s| {
                        let mut sum = 0.0f32;
                        for &u_idx in &adj_indices {
                            sum += intron_cov_cache[u_idx][s];
                        }
                        sum / denom
                    })
                    .collect()
            }
        };

        let p_tss = eval_boundary_prob(
            boundary_preds,
            &proj.sorted_refined_tss,
            &proj.sorted_refined_tes,
            true,
            tss_pos,
            0.25,
        );
        let p_tes = eval_boundary_prob(
            boundary_preds,
            &proj.sorted_refined_tss,
            &proj.sorted_refined_tes,
            false,
            tes_pos,
            0.25,
        );

        exons.push(ExonNode {
            id: idx,
            start: es,
            end: ee,
            is_tss_candidate: false,
            is_tes_candidate: false,
            p_tss,
            p_tes,
            cov_per_sample,
            cov_cv_per_sample,
            adj_intron_cov_per_sample,
        });
    }

    // 8b. Compute per-exon-node isoform-specific nascent TSS pause and downstream TTZ cleavage drop
    //     using ONLY matched active nascent tracks (B2/B3).
    let mut nascent_tss_pause_per_node = vec![0.0_f32; num_exons];
    let mut nascent_ttz_drop_per_node = vec![0.0_f32; num_exons];
    if has_nascent_locus && !matched_active_nascent_tracks.is_empty() {
        for i in 0..num_exons {
            let (tss_pos, tes_pos) = match strand {
                Strand::Minus => (exons[i].end, exons[i].start),
                Strand::Plus | Strand::Unstranded => (exons[i].start, exons[i].end),
            };
            nascent_tss_pause_per_node[i] = compute_local_nascent_tss_pause(
                tss_pos,
                strand,
                &matched_active_nascent_tracks,
                &proj.nasc_10bp,
                calib,
            );
            nascent_ttz_drop_per_node[i] = compute_local_nascent_ttz_drop(
                tes_pos,
                strand,
                eff_start,
                eff_end,
                &matched_active_nascent_tracks,
                &proj.nasc_10bp,
                boundary_preds,
                nascent_tus,
                calib,
            );
        }
    }

    // Detect deep intergenic tandem readthrough bridges between two higher-coverage exons
    // (not spanned by any guide exon or splice junction) so Contiguous edges do not fuse tandem genes.
    let broken_tandem_contig = detect_tandem_readthrough_contig_breaks(
        &exons,
        strand,
        chrom_id,
        eff_start,
        eff_end,
        has_nascent_locus,
        &matched_active_nascent_tracks,
        &proj.nasc_10bp,
        &nascent_ttz_drop_per_node,
        &unique_introns,
        &real_spliced_juncs,
        &local_guides,
        &sense_slices,
        &frag_slices,
        calib,
        fasta,
    );

    // 9. Build GraphEdges (Contiguous, Splice, RetainedIntron, SourceToExon, ExonToSink)
    let source_node = num_exons;
    let sink_node = num_exons + 1;
    let mut edges: Vec<GraphEdge> = Vec::new();
    let mut in_deg = vec![0usize; num_exons];
    let mut out_deg = vec![0usize; num_exons];
    let mut has_contig_next = vec![false; num_exons];

    for i in 0..num_exons.saturating_sub(1) {
        if exons[i].end == exons[i + 1].start {
            let bpos = exons[i].end;
            let guide_covers_boundary = local_guides
                .iter()
                .any(|g| g.exons.iter().any(|&(es, ee)| es < bpos && bpos < ee));

            if !guide_covers_boundary
                && (broken_tandem_contig[i]
                    || !contiguous_crosses_unretained_safely(
                        bpos,
                        &cut_vec,
                        &exons[i],
                        &exons[i + 1],
                        &unique_introns,
                        &effective_retained_set,
                        &unretained_baselines,
                        &sense_slices,
                        calib,
                    ))
            {
                continue;
            }

            let mut cov_per_sample = Vec::with_capacity(n_rna);
            for sense_cov in proj.sense_covs.iter().take(n_rna) {
                let b_cov = rle_mean(sense_cov, bpos.saturating_sub(2), bpos.saturating_add(2));
                cov_per_sample.push(b_cov);
            }
            edges.push(GraphEdge {
                id: edges.len(),
                from: i,
                to: i + 1,
                kind: EdgeKind::Contiguous,
                cov_per_sample,
                eff_len: 1.0,
                overhang_entropy: 0.0,
                junc_canonical_logodds: 0.0,
                junc_active_sample_frac: 0.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            });
            out_deg[i] += 1;
            in_deg[i + 1] += 1;
            has_contig_next[i] = true;
        }
    }

    let mut junc_to_edge_id: FastHashMap<(u32, u32), usize> = FastHashMap::default();
    for fj in &filtered_juncs {
        if trace_cryptic_exitrons.contains(&(fj.key.donor, fj.key.acceptor)) {
            continue;
        }
        let Some(&u) = end_to_node.get(&fj.key.donor) else {
            continue;
        };
        let Some(&v) = start_to_node.get(&fj.key.acceptor) else {
            continue;
        };
        if u >= v {
            continue;
        }
        let eid = edges.len();
        edges.push(GraphEdge {
            id: eid,
            from: u,
            to: v,
            kind: EdgeKind::Splice,
            cov_per_sample: fj.cov_per_sample.clone(),
            eff_len: 1.0,
            overhang_entropy: fj.overhang_entropy,
            junc_canonical_logodds: fj.canonical_logodds,
            junc_active_sample_frac: fj.active_sample_frac,
            junc_support: fj.total_support,
            junc_phasing_ratio: 0.0,
        });
        junc_to_edge_id.insert((fj.key.donor, fj.key.acceptor), eid);
        out_deg[u] += 1;
        in_deg[v] += 1;
    }

    for ri in &retained_introns {
        let Some(&u) = end_to_node.get(&ri.donor) else {
            continue;
        };
        let Some(&v) = start_to_node.get(&ri.acceptor) else {
            continue;
        };
        if u >= v {
            continue;
        }
        if (u..v).all(|idx| has_contig_next[idx]) {
            continue;
        }
        edges.push(GraphEdge {
            id: edges.len(),
            from: u,
            to: v,
            kind: EdgeKind::RetainedIntron,
            cov_per_sample: ri.cov_per_sample.clone(),
            eff_len: (ri.acceptor - ri.donor) as f32,
            overhang_entropy: 0.0,
            junc_canonical_logodds: 0.0,
            junc_active_sample_frac: 0.0,
            junc_support: 0.0,
            junc_phasing_ratio: 0.0,
        });
        out_deg[u] += 1;
        in_deg[v] += 1;
    }

    let guide_starts: BTreeSet<u32> = local_guides
        .iter()
        .map(|g| match strand {
            Strand::Minus => g.end,
            _ => g.start,
        })
        .collect();
    let guide_ends: BTreeSet<u32> = local_guides
        .iter()
        .map(|g| match strand {
            Strand::Minus => g.start,
            _ => g.end,
        })
        .collect();

    let mut has_contig_in = vec![false; num_exons];
    let mut has_contig_out = vec![false; num_exons];
    let mut node_in_edges: Vec<SmallVec<[usize; 4]>> = if !edges.is_empty() {
        vec![SmallVec::new(); num_exons]
    } else {
        Vec::new()
    };
    let mut node_out_edges: Vec<SmallVec<[usize; 4]>> = if !edges.is_empty() {
        vec![SmallVec::new(); num_exons]
    } else {
        Vec::new()
    };
    for (eid, e) in edges.iter().enumerate() {
        if matches!(e.kind, EdgeKind::Splice | EdgeKind::Contiguous) {
            if e.to < num_exons {
                node_in_edges[e.to].push(eid);
                if e.kind == EdgeKind::Contiguous {
                    has_contig_in[e.to] = true;
                }
            }
            if e.from < num_exons {
                node_out_edges[e.from].push(eid);
                if e.kind == EdgeKind::Contiguous {
                    has_contig_out[e.from] = true;
                }
            }
        }
    }

    let mut eff_w = vec![1.0f32; n_rna];
    let mut in_edge_cov_per_sample = if n_rna >= 2 {
        vec![0.0f32; n_rna]
    } else {
        Vec::new()
    };
    let mut out_edge_cov_per_sample = if n_rna >= 2 {
        vec![0.0f32; n_rna]
    } else {
        Vec::new()
    };

    for i in 0..num_exons {
        let es = exons[i].start;
        let ee = exons[i].end;
        let (tss_pos, tes_pos) = match strand {
            Strand::Minus => (ee, es),
            Strand::Plus | Strand::Unstranded => (es, ee),
        };
        let is_left_terminal = in_deg[i] == 0;
        let is_right_terminal = out_deg[i] == 0;

        let kept_tss_near = !kept_tss_cuts.is_empty() && near_any(&kept_tss_cuts, tss_pos, 15);
        let kept_tes_near = !kept_tes_cuts.is_empty() && near_any(&kept_tes_cuts, tes_pos, 15);

        if polya_ctx.is_mixed_cohort {
            fill_sample_eff_weights_for_covs(
                &exons[i].cov_per_sample,
                n_rna,
                calib,
                &polya_ctx,
                &mut eff_w,
            );
        }

        let end5_sum = read_end_support_sum_weighted(&proj.starts_5p, tss_pos, 10, &eff_w);
        let end3_sum = read_end_support_sum_weighted(&proj.ends_3p, tes_pos, 10, &eff_w);

        let exon_cov_sum: f32 = (0..n_rna)
            .map(|s| eff_w[s] * exons[i].cov_per_sample.get(s).copied().unwrap_or(0.0))
            .sum();

        let mut in_edge_cov_sum_w = 0.0f32;
        let mut out_edge_cov_sum_w = 0.0f32;
        if n_rna >= 2 {
            in_edge_cov_per_sample.fill(0.0);
            out_edge_cov_per_sample.fill(0.0);
        }
        if !node_in_edges.is_empty() {
            for &eid in &node_in_edges[i] {
                let e = &edges[eid];
                let esum: f32 = (0..n_rna)
                    .map(|s| eff_w[s] * e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0))
                    .sum();
                in_edge_cov_sum_w += esum;
                if n_rna >= 2 {
                    for (s, acc) in in_edge_cov_per_sample.iter_mut().enumerate() {
                        *acc += e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0);
                    }
                }
            }
            for &eid in &node_out_edges[i] {
                let e = &edges[eid];
                let esum: f32 = (0..n_rna)
                    .map(|s| eff_w[s] * e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0))
                    .sum();
                out_edge_cov_sum_w += esum;
                if n_rna >= 2 {
                    for (s, acc) in out_edge_cov_per_sample.iter_mut().enumerate() {
                        *acc += e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0);
                    }
                }
            }
        }

        let (up_cov_sum, down_cov_sum, has_contig_up, has_contig_down) = match strand {
            Strand::Minus => (
                out_edge_cov_sum_w,
                in_edge_cov_sum_w,
                has_contig_out[i],
                has_contig_in[i],
            ),
            Strand::Plus | Strand::Unstranded => (
                in_edge_cov_sum_w,
                out_edge_cov_sum_w,
                has_contig_in[i],
                has_contig_out[i],
            ),
        };
        let cohort_pre_mrna: f32 = (0..n_rna)
            .map(|s| {
                let rc = calib.rna.get(s).unwrap_or(&default_rna_calib);
                let cov_s = exons[i].cov_per_sample.get(s).copied().unwrap_or(0.0);
                let pre_r = if rc.pre_mrna_ratio.is_finite() {
                    rc.pre_mrna_ratio.clamp(1e-4, 0.95)
                } else {
                    0.02
                };
                let mu_bg = if rc.mu_bg.is_finite() {
                    rc.mu_bg.max(0.0)
                } else {
                    0.05
                };
                eff_w[s] * (pre_r * cov_s + mu_bg)
            })
            .sum();
        let surplus_floor = (2.5 * cohort_pre_mrna).max(2.0);

        let is_tss_terminal = match strand {
            Strand::Minus => is_right_terminal,
            Strand::Plus | Strand::Unstranded => is_left_terminal,
        };
        let is_tes_terminal = match strand {
            Strand::Minus => is_left_terminal,
            Strand::Plus | Strand::Unstranded => is_right_terminal,
        };
        let local_tss_pause = has_nascent_locus && nascent_tss_pause_per_node[i] >= 0.45;
        let local_ttz_cleavage = has_nascent_locus && nascent_ttz_drop_per_node[i] >= 0.55;
        // Surgical twin of `suppress_internal_tes` for unspliced continuous lncRNA bodies:
        // prevents internal splice-acceptor nodes on the rebound edge of a narrow cryptic exitron
        // dip (e.g. MALAT1:65502637 after 65502393..65502636, MALAT1:65504326 after
        // 65504206..65504325) from opening a spurious `SOURCE -> node` edge via `flow_surplus_tss`
        // when high-depth unbroken RNA (0.45x..4.0x of exon depth, >=50x raw, zero >=10-bp gaps,
        // no upstream kept TES cut in [-500..0], no >=5x promoter jump) already runs continuously
        // upstream in [-500..-100]. Never runs on spliced genes, post-TES tails, or kept TSS cuts.
        let is_tss_exitron_rebound_anchor = cut_vec
            .binary_search_by_key(&tss_pos, |&(p, _)| p)
            .ok()
            .is_some_and(|idx| {
                let fl = cut_vec[idx].1;
                match strand {
                    Strand::Minus => fl.is_donor,
                    Strand::Plus | Strand::Unstranded => fl.is_acceptor,
                }
            });
        let suppress_internal_tss = if is_tss_exitron_rebound_anchor
            && !local_tss_pause
            && !is_tss_terminal
            && has_contig_up
            && !guide_starts.contains(&tss_pos)
            && !kept_tss_near
            && exon_cov_sum > up_cov_sum
            && exon_cov_sum > 0.0
        {
            let has_upstream_kept_tes = if strand == Strand::Minus {
                kept_tes_cuts
                    .range(tss_pos..=tss_pos.saturating_add(500))
                    .next()
                    .is_some()
            } else {
                kept_tes_cuts
                    .range(tss_pos.saturating_sub(500)..=tss_pos)
                    .next()
                    .is_some()
            };
            if !has_upstream_kept_tes {
                let (all_c, str_c) = local_in_covs_pair(tss_pos, true);
                if is_unspliced_at_cut_pos(tss_pos, all_c, str_c) {
                    let (up_lo, up_hi, chk_s, chk_e, dn_s, dn_e) = if strand == Strand::Minus {
                        (
                            tss_pos.saturating_add(100).min(eff_end),
                            tss_pos.saturating_add(500).min(eff_end),
                            tss_pos,
                            tss_pos.saturating_add(300).min(eff_end),
                            tss_pos.saturating_sub(250).max(eff_start),
                            tss_pos,
                        )
                    } else {
                        (
                            tss_pos.saturating_sub(500).max(eff_start),
                            tss_pos.saturating_sub(100).max(eff_start),
                            tss_pos.saturating_sub(300).max(eff_start),
                            tss_pos,
                            tss_pos,
                            tss_pos.saturating_add(250).min(eff_end),
                        )
                    };
                    let mut up_100_cov = 0.0_f32;
                    let mut up_100_raw = 0.0_f32;
                    let mut best_ws = up_lo;
                    let mut best_we = up_lo;
                    if up_hi.saturating_sub(up_lo) >= 50 {
                        let mut ws = up_lo;
                        while ws + 50 <= up_hi {
                            let we = (ws + 100).min(up_hi);
                            let mut wc = 0.0_f32;
                            let mut rc_sum = 0.0_f32;
                            for (s, sl) in sense_slices.iter().enumerate() {
                                let m = rle_mean(sl, ws, we);
                                wc += eff_w[s] * m;
                                rc_sum += m;
                            }
                            if wc > up_100_cov {
                                up_100_cov = wc;
                                up_100_raw = rc_sum;
                                best_ws = ws;
                                best_we = we;
                            }
                            if we == up_hi {
                                break;
                            }
                            ws = ws.saturating_add(50);
                        }
                    }
                    let has_sample_step = best_we > best_ws
                        && dn_e.saturating_sub(dn_s) >= 20
                        && sense_slices.iter().enumerate().any(|(s, sl)| {
                            if eff_w[s] <= 0.0 {
                                return false;
                            }
                            let u_s = rle_mean(sl, best_ws, best_we);
                            let d_s = rle_mean(sl, dn_s, dn_e);
                            d_s >= 20.0 && d_s >= 5.0 * u_s
                        });
                    if !has_sample_step
                        && up_100_raw >= 50.0
                        && up_100_cov >= 0.45 * exon_cov_sum
                        && up_100_cov <= 4.0 * exon_cov_sum
                    {
                        let pooled_up = build_pooled_cov(&sense_slices, chk_s, chk_e);
                        !rle_has_zero_gap(&pooled_up, chk_s, chk_e, 10)
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        let local_pas_cleavage = has_strong_pas_at_tes(fasta, chrom_id, tes_pos, strand)
            && exons[i].p_tes >= 0.60
            && end3_sum >= 3.0
            && exon_cov_sum > down_cov_sum + surplus_floor
            && down_cov_sum <= 0.80 * exon_cov_sum;
        let suppress_internal_tes = if !local_ttz_cleavage
            && !local_pas_cleavage
            && !is_tes_terminal
            && has_contig_down
            && !guide_ends.contains(&tes_pos)
            && exon_cov_sum > 0.0
        {
            let prev_anchor = fixed_anchors
                .range(..tes_pos)
                .next_back()
                .copied()
                .unwrap_or(0);
            let next_anchor = fixed_anchors
                .range((tes_pos + 1)..)
                .next()
                .copied()
                .unwrap_or(u32::MAX);
            let is_left_outside = strand == Strand::Minus;
            let cont = eval_downstream_polya_continuation(
                tes_pos,
                is_left_outside,
                prev_anchor,
                next_anchor,
                exon_cov_sum,
                &sense_slices,
                &eff_w,
                &tss_peaks,
                &proj.starts_5p,
            );
            let clear_sustained_drop = exons[i].p_tes >= 0.55
                && end3_sum >= 3.0
                && exon_cov_sum > down_cov_sum + surplus_floor
                && down_cov_sum <= 0.80 * exon_cov_sum
                && cont.out_250_cov <= 0.82 * exon_cov_sum
                && cont.out_50_250_cov <= 0.82 * exon_cov_sum;
            !clear_sustained_drop
                && cont.out_250_len >= 20
                && cont.out_250_cov >= 0.45 * exon_cov_sum
                && !cont.has_downstream_promoter_or_trough
        } else {
            false
        };

        let boundary_flow_drop_tss = !suppress_internal_tss
            && ((end5_sum >= 3.0
                && exon_cov_sum > up_cov_sum + surplus_floor
                && ((exons[i].p_tss >= 0.45 && up_cov_sum <= 0.50 * exon_cov_sum)
                    || (exons[i].p_tss >= 0.55
                        && up_cov_sum <= 0.80 * exon_cov_sum
                        && (has_nascent_locus || end5_sum >= 0.02 * exon_cov_sum))))
                || (local_tss_pause
                    && exons[i].p_tss >= 0.30
                    && exon_cov_sum > up_cov_sum + surplus_floor
                    && up_cov_sum <= 0.85 * exon_cov_sum));
        let boundary_flow_drop_tes = !suppress_internal_tes
            && end3_sum >= 3.0
            && exon_cov_sum > down_cov_sum + surplus_floor
            && ((exons[i].p_tes >= 0.45 && down_cov_sum <= 0.50 * exon_cov_sum)
                || (exons[i].p_tes >= 0.55
                    && down_cov_sum <= 0.80 * exon_cov_sum
                    && (has_nascent_locus
                        || local_pas_cleavage
                        || end3_sum >= 0.02 * exon_cov_sum)));

        let (sample_surplus_tss, sample_surplus_tes) = if n_rna >= 2 {
            let max_cov_s = exons[i]
                .cov_per_sample
                .iter()
                .copied()
                .fold(0.0f32, f32::max);
            let mut s_tss = false;
            let mut s_tes = false;
            for s in 0..n_rna {
                let rc = calib.rna.get(s).unwrap_or(&default_rna_calib);
                let cov_s = exons[i].cov_per_sample.get(s).copied().unwrap_or(0.0);
                if cov_s < (10.0 * rc.mu_bg).max(8.0) || cov_s < 0.10 * max_cov_s {
                    continue;
                }
                let pre_r = if rc.pre_mrna_ratio.is_finite() {
                    rc.pre_mrna_ratio.clamp(1e-4, 0.95)
                } else {
                    0.02
                };
                let floor_s = (2.5 * (pre_r * cov_s + rc.mu_bg.max(0.0))).max(2.0);
                let (up_s, down_s) = match strand {
                    Strand::Minus => (out_edge_cov_per_sample[s], in_edge_cov_per_sample[s]),
                    Strand::Plus | Strand::Unstranded => {
                        (in_edge_cov_per_sample[s], out_edge_cov_per_sample[s])
                    }
                };
                if !s_tss
                    && !suppress_internal_tss
                    && up_s <= 0.25 * cov_s
                    && cov_s > up_s + floor_s
                    && exons[i].p_tss >= 0.65
                {
                    let end5_s =
                        read_end_support_sum_weighted(&proj.starts_5p[s..=s], tss_pos, 10, &[1.0]);
                    if end5_s >= 4.0 {
                        s_tss = true;
                    }
                }
                if !s_tes
                    && !suppress_internal_tes
                    && down_s <= 0.25 * cov_s
                    && cov_s > down_s + floor_s
                    && exons[i].p_tes >= 0.65
                {
                    let end3_s =
                        read_end_support_sum_weighted(&proj.ends_3p[s..=s], tes_pos, 10, &[1.0]);
                    if end3_s >= 4.0 {
                        s_tes = true;
                    }
                }
                if (s_tss || suppress_internal_tss) && (s_tes || suppress_internal_tes) {
                    break;
                }
            }
            (s_tss, s_tes)
        } else {
            (false, false)
        };

        let flow_surplus_tss = !suppress_internal_tss
            && ((exon_cov_sum > up_cov_sum + surplus_floor
                && up_cov_sum <= 0.15 * exon_cov_sum
                && ((!has_contig_up && end5_sum >= 2.0) || exons[i].p_tss >= 0.25))
                || boundary_flow_drop_tss
                || sample_surplus_tss);
        let flow_surplus_tes = !suppress_internal_tes
            && ((exon_cov_sum > down_cov_sum + surplus_floor
                && down_cov_sum <= 0.15 * exon_cov_sum
                && ((!has_contig_down && end3_sum >= 2.0) || exons[i].p_tes >= 0.25))
                || boundary_flow_drop_tes
                || sample_surplus_tes);

        let strong_internal_tss = !suppress_internal_tss
            && exons[i].p_tss >= 0.50
            && end5_sum >= 4.0
            && end5_sum >= 0.15 * exon_cov_sum;
        let strong_internal_tes = !suppress_internal_tes
            && exons[i].p_tes >= 0.50
            && end3_sum >= 4.0
            && end3_sum >= 0.15 * exon_cov_sum
            && (!has_contig_down
                || down_cov_sum <= 0.85 * exon_cov_sum
                || local_ttz_cleavage
                || has_strong_pas_at_tes(fasta, chrom_id, tes_pos, strand));

        let is_tss_cand = match strand {
            Strand::Minus => {
                is_right_terminal
                    || guide_starts.contains(&tss_pos)
                    || kept_tss_near
                    || strong_internal_tss
                    || flow_surplus_tss
            }
            Strand::Plus | Strand::Unstranded => {
                is_left_terminal
                    || guide_starts.contains(&tss_pos)
                    || kept_tss_near
                    || strong_internal_tss
                    || flow_surplus_tss
            }
        };

        let is_tes_cand = match strand {
            Strand::Minus => {
                is_left_terminal
                    || guide_ends.contains(&tes_pos)
                    || kept_tes_near
                    || strong_internal_tes
                    || flow_surplus_tes
            }
            Strand::Plus | Strand::Unstranded => {
                is_right_terminal
                    || guide_ends.contains(&tes_pos)
                    || kept_tes_near
                    || strong_internal_tes
                    || flow_surplus_tes
            }
        };

        exons[i].is_tss_candidate = is_tss_cand;
        exons[i].is_tes_candidate = is_tes_cand;

        if boundary_preds.is_none() {
            if is_tss_cand {
                exons[i].p_tss = exons[i].p_tss.max(0.5);
            }
            if is_tes_cand {
                exons[i].p_tes = exons[i].p_tes.max(0.5);
            }
        }

        // Filter isolated (single-exon) intronic noise islands and < 200 bp non-capped fragments
        if in_deg[i] == 0 && out_deg[i] == 0 {
            let is_guide_matched = guide_starts.contains(&tss_pos)
                || guide_ends.contains(&tes_pos)
                || local_guides
                    .iter()
                    .any(|g| g.exons.len() == 1 && g.exons[0].0 <= es && ee <= g.exons[0].1);
            if !is_guide_matched {
                let overlaps_nascent_tu = has_nascent_locus
                    && nascent_tus.iter().any(|tu| {
                        tu.chrom_id == chrom_id
                            && strands_compatible(tu.strand, strand)
                            && tu.start < ee
                            && es < tu.end
                    });
                let has_indep_signal =
                    exons[i].p_tss >= 0.40 || exons[i].p_tes >= 0.40 || overlaps_nascent_tu;
                let flank_mult = if has_indep_signal { 0.05 } else { 0.25 };
                let inside_unretained_below_thresh =
                    unretained_baselines
                        .iter()
                        .any(|(&(d, acc), (mu_pre_vec, flank_vec))| {
                            if d <= es && ee <= acc {
                                !(0..n_rna).any(|s| {
                                    let thresh =
                                        (3.0 * mu_pre_vec[s]).max(flank_mult * flank_vec[s]);
                                    exons[i].cov_per_sample[s] >= thresh
                                })
                            } else {
                                false
                            }
                        });
                if inside_unretained_below_thresh {
                    continue;
                }

                let len = ee.saturating_sub(es);
                let is_short_capped_polya =
                    len >= 100 && exons[i].p_tss >= 0.70 && exons[i].p_tes >= 0.70;
                if len < 200 && !is_short_capped_polya {
                    continue;
                }
            }
        }

        let enter_from_source = match strand {
            Strand::Minus => is_left_terminal || is_tes_cand,
            Strand::Plus | Strand::Unstranded => is_left_terminal || is_tss_cand,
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
                junc_active_sample_frac: 0.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            });
        }

        let exit_to_sink = match strand {
            Strand::Minus => is_right_terminal || is_tss_cand,
            Strand::Plus | Strand::Unstranded => is_right_terminal || is_tes_cand,
        };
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
                junc_active_sample_frac: 0.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            });
        }
    }

    // 10. Map PhasedSubpaths in O(log H + H_locus) via pre-indexed phased_indexed
    let phased_subpaths: Vec<PhasedSubpath> =
        if junc_to_edge_id.is_empty() || proj.phased_indexed.is_empty() {
            Vec::new()
        } else {
            let mut phased_agg: BTreeMap<SmallVec<[usize; 6]>, Vec<f32>> = BTreeMap::new();
            let ph_start = proj
                .phased_indexed
                .partition_point(|p| p.min_donor < eff_start);
            for p in &proj.phased_indexed[ph_start..] {
                if p.min_donor >= eff_end {
                    break;
                }
                if p.max_acceptor > eff_end {
                    continue;
                }
                let mut edge_seq: SmallVec<[usize; 6]> = SmallVec::with_capacity(p.chain.len());
                let mut ok = true;
                let mut prev_to: Option<usize> = None;
                for &(d, a) in &p.chain {
                    let Some(&eid) = junc_to_edge_id.get(&(d, a)) else {
                        ok = false;
                        break;
                    };
                    let e_from = edges[eid].from;
                    let e_to = edges[eid].to;
                    if let Some(pt) = prev_to {
                        if pt > e_from {
                            ok = false;
                            break;
                        }
                    }
                    edge_seq.push(eid);
                    prev_to = Some(e_to);
                }
                if ok && edge_seq.len() >= 2 {
                    let entry = phased_agg
                        .entry(edge_seq)
                        .or_insert_with(|| vec![0.0f32; n_rna]);
                    entry[p.sample_idx] += p.count as f32;
                }
            }

            let mut contig_next = vec![usize::MAX; exons.len()];
            for e in &edges {
                if e.kind == EdgeKind::Contiguous && e.from < exons.len() && e.to < exons.len() {
                    contig_next[e.from] = e.to;
                }
            }
            let is_edge_seq_gapped = |seq: &[usize]| -> bool {
                for pair in seq.windows(2) {
                    let mut cur = edges[pair[0]].to;
                    let dst = edges[pair[1]].from;
                    while cur < dst && cur < contig_next.len() {
                        let nxt = contig_next[cur];
                        if nxt == usize::MAX || nxt <= cur {
                            break;
                        }
                        cur = nxt;
                    }
                    if cur != dst {
                        return true;
                    }
                }
                false
            };

            let mut phased_per_edge: FastHashMap<usize, f32> = FastHashMap::default();
            let subpaths: Vec<PhasedSubpath> = phased_agg
                .into_iter()
                .map(|(edge_seq, counts_per_sample)| {
                    let total_cnt: f32 = counts_per_sample.iter().sum();
                    for &eid in &edge_seq {
                        *phased_per_edge.entry(eid).or_insert(0.0) += total_cnt;
                    }
                    let is_gapped = is_edge_seq_gapped(&edge_seq);
                    PhasedSubpath {
                        edge_seq,
                        counts_per_sample,
                        is_gapped,
                        ..Default::default()
                    }
                })
                .collect();

            for e in &mut edges {
                if e.kind == EdgeKind::Splice && e.junc_support > 0.0 {
                    let ph = phased_per_edge.get(&e.id).copied().unwrap_or(0.0);
                    e.junc_phasing_ratio = (ph / e.junc_support).clamp(0.0, 1.0);
                }
            }
            subpaths
        };

    // 10b. Per-sample heterozygous SNV diploid haplotype phasing (100% no-op when `-f` omitted).
    let (phased_subpaths, snv_trans_conflicts) = if proj.has_any_snv && !junc_to_edge_id.is_empty()
    {
        let mut snv_inputs: Vec<SampleLocusSnvInput> = Vec::with_capacity(n_rna);
        let mut any_locus_snv = false;
        for s in 0..n_rna {
            let s_sites = &proj.snv_sites_per_sample[s];
            let s_links = &proj.snv_junc_links_per_sample[s];
            if s_sites.is_empty() || s_links.is_empty() {
                snv_inputs.push(SampleLocusSnvInput::default());
                continue;
            }
            let s_lo = s_sites.partition_point(|x| x.pos < eff_start);
            let s_hi = s_sites.partition_point(|x| x.pos < eff_end);
            if s_lo >= s_hi {
                snv_inputs.push(SampleLocusSnvInput::default());
                continue;
            }
            let mut locus_sites: Vec<TileSnvSite> = Vec::new();
            for site in &s_sites[s_lo..s_hi] {
                let ex_idx = exons.partition_point(|ex| ex.end <= site.pos);
                if ex_idx < exons.len()
                    && exons[ex_idx].start <= site.pos
                    && site.pos < exons[ex_idx].end
                {
                    locus_sites.push(*site);
                }
            }
            if locus_sites.is_empty() {
                snv_inputs.push(SampleLocusSnvInput::default());
                continue;
            }
            let l_lo = s_links.partition_point(|x| x.0 < eff_start);
            let l_hi = s_links.partition_point(|x| x.0 < eff_end);
            let mut locus_links: Vec<(u32, usize, u32, u32)> = Vec::new();
            for &(snv_pos, donor, acceptor, rc, ac) in &s_links[l_lo..l_hi] {
                if let Some(&eid) = junc_to_edge_id.get(&(donor, acceptor)) {
                    if locus_sites
                        .binary_search_by_key(&snv_pos, |x| x.pos)
                        .is_ok()
                    {
                        locus_links.push((snv_pos, eid, rc, ac));
                    }
                }
            }
            if locus_links.is_empty() {
                snv_inputs.push(SampleLocusSnvInput::default());
                continue;
            }
            let s_pairs = &proj.snv_pair_links_per_sample[s];
            let p_lo = s_pairs.partition_point(|x| x.pos1 < eff_start);
            let p_hi = s_pairs.partition_point(|x| x.pos1 < eff_end);
            let mut locus_pairs: Vec<TileSnvPairLink> = Vec::new();
            for pair in &s_pairs[p_lo..p_hi] {
                if pair.pos2 < eff_end
                    && locus_sites
                        .binary_search_by_key(&pair.pos1, |x| x.pos)
                        .is_ok()
                    && locus_sites
                        .binary_search_by_key(&pair.pos2, |x| x.pos)
                        .is_ok()
                {
                    locus_pairs.push(*pair);
                }
            }
            any_locus_snv = true;
            snv_inputs.push(SampleLocusSnvInput {
                sites: locus_sites,
                junc_links: locus_links,
                pair_links: locus_pairs,
            });
        }
        if any_locus_snv {
            let (snv_cis, snv_trans) =
                extract_locus_snv_phasing(&exons, &edges, n_rna, &phased_subpaths, &snv_inputs);
            let mut merged = phased_subpaths;
            merged.extend(snv_cis);
            (merged, snv_trans)
        } else {
            (phased_subpaths, Vec::new())
        }
    } else {
        (phased_subpaths, Vec::new())
    };

    // 11. Populate per-edge matched nascent signal (for coupled two-compartment kinetics)
    //     and compute locus nascent summary fields using ONLY matched active nascent tracks.
    let nascent_intron_rate_per_edge: Vec<Vec<f32>> = if n_nasc > 0 {
        edges
            .iter()
            .map(|e| {
                let mut row = vec![0.0_f32; n_nasc];
                if !has_nascent_locus || matched_active_nascent_tracks.is_empty() {
                    return row;
                }
                let (seg_s, seg_e) = match e.kind {
                    EdgeKind::Splice | EdgeKind::RetainedIntron => {
                        if e.from < exons.len() && e.to < exons.len() {
                            let d = exons[e.from].end;
                            let a = exons[e.to].start;
                            if a > d {
                                let ilen = a - d;
                                let trim = if ilen >= 100 {
                                    25
                                } else if ilen >= 40 {
                                    10
                                } else {
                                    0
                                };
                                (d + trim, a - trim)
                            } else {
                                (0, 0)
                            }
                        } else {
                            (0, 0)
                        }
                    }
                    EdgeKind::Contiguous => {
                        if e.from < exons.len() && e.to < exons.len() {
                            let bpos = exons[e.from].end;
                            (
                                bpos.saturating_sub(50).max(exons[e.from].start),
                                bpos.saturating_add(50).min(exons[e.to].end),
                            )
                        } else {
                            (0, 0)
                        }
                    }
                    EdgeKind::SourceToExon => {
                        if e.to < exons.len() {
                            (exons[e.to].start, exons[e.to].end)
                        } else {
                            (0, 0)
                        }
                    }
                    EdgeKind::ExonToSink => {
                        if e.from < exons.len() {
                            (exons[e.from].start, exons[e.from].end)
                        } else {
                            (0, 0)
                        }
                    }
                };
                if seg_e > seg_s {
                    for &m in &matched_active_nascent_tracks {
                        if m < proj.nasc_10bp.len() && matched_nasc_mask[m] {
                            row[m] = bins_10bp_mean(&proj.nasc_10bp[m], seg_s, seg_e);
                        }
                    }
                }
                row
            })
            .collect()
    } else {
        Vec::new()
    };

    let (nascent_rate_locus, pause_index_locus, ttz_end_locus, tss_pause_dist_locus) =
        compute_locus_nascent_summary(
            has_nascent_locus,
            eff_start,
            eff_end,
            strand,
            &proj.nasc_10bp,
            &proj.nasc_1bp,
            &proj.nasc_rle,
            &matched_active_nascent_tracks,
            boundary_preds,
            nascent_tus,
            calib,
        );

    SpliceGraph {
        chrom_id,
        start: eff_start,
        end: eff_end,
        strand,
        source_node,
        sink_node,
        exons,
        edges,
        phased_subpaths,
        guide_transcripts: local_guides,
        has_nascent_locus,
        locus_bg_per_sample,
        nascent_rate_locus,
        pause_index_locus,
        ttz_end_locus,
        tss_pause_dist_locus,
        nascent_intron_rate_per_edge,
        nascent_tss_pause_per_node,
        nascent_ttz_drop_per_node,
        snv_trans_conflicts,
        exon_upstream_5p_cov,
        exon_first100_5p_cov,
        exon_polya_clip_3p,
        ..Default::default()
    }
}

/// Partitions a `TileGroup` into strand-specific connected gene loci, applies `BoundaryOutput`
/// unspliced gene-split points (`split_points_plus`, `split_points_minus`), and constructs a
/// deterministically sorted `Vec<SpliceGraph>` using a single `ProjectedStrandSignals` projection
/// per active strand.
pub fn build_tile_group_splice_graphs(
    tile_group: &TileGroup,
    boundary_out: &BoundaryOutput,
    guides: &[GuideTranscript],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) -> Vec<SpliceGraph> {
    let n_rna = tile_group.rna_samples.len();
    if n_rna == 0 {
        return Vec::new();
    }

    // Pre-filter and sort guides for this TileGroup's chromosome ONCE
    let mut chrom_guides: Vec<GuideTranscript> = guides
        .iter()
        .filter(|g| {
            g.chrom_id == tile_group.chrom_id
                && !g.exons.is_empty()
                && g.end > tile_group.start.saturating_sub(2000)
                && g.start < tile_group.end.saturating_add(2000)
        })
        .cloned()
        .collect();
    chrom_guides.sort_by_key(|g| (g.start, g.end));

    // Pre-filter NascentTu records for this chromosome ONCE
    let chrom_tus: Vec<NascentTu> = boundary_out
        .nascent_tus
        .iter()
        .filter(|tu| tu.chrom_id == tile_group.chrom_id)
        .cloned()
        .collect();

    let has_any_stranded_rna = calib
        .rna
        .iter()
        .any(|c| c.strand_mode != StrandMode::Unstranded);
    let has_any_unstranded_rna = calib.rna.is_empty()
        || (0..n_rna).any(|s| {
            calib
                .rna
                .get(s)
                .map(|c| c.strand_mode == StrandMode::Unstranded)
                .unwrap_or(true)
        });

    let mut lr_spans: Vec<(u32, u32)> = Vec::new();
    if !tile_group.long_read_samples.is_empty() {
        for lr in &tile_group.long_read_samples {
            for c in &lr.chains {
                if c.start < c.end && c.support > 0.0 && c.support.is_finite() {
                    lr_spans.push((c.start, c.end));
                }
            }
        }
        coalesce_spans(&mut lr_spans);
    }

    let mut graphs = Vec::new();

    let mut process_strand = |strand: Strand,
                              proj: &ProjectedStrandSignals<'_>,
                              mut raw_spans: Vec<(u32, u32)>,
                              split_pts: &[u32],
                              bpreds: Option<&BoundaryStrandPreds>| {
        if raw_spans.is_empty() {
            return;
        }
        if strand != Strand::Unstranded {
            bridge_mappability_dips(proj, bpreds, calib, fasta, &mut raw_spans);
            bridge_low_depth_exon_gaps(proj, bpreds, split_pts, calib, fasta, &mut raw_spans);
        }

        let strand_guides: Vec<GuideTranscript> = chrom_guides
            .iter()
            .filter(|g| strands_compatible(g.strand, strand))
            .cloned()
            .collect();

        let mut all_sub_loci: Vec<(u32, u32)> = Vec::new();
        for (ls, le) in raw_spans {
            if ls >= le {
                continue;
            }
            all_sub_loci.extend(apply_split_points_from_proj(
                proj,
                ls,
                le,
                split_pts,
                &strand_guides,
            ));
        }
        all_sub_loci.sort_unstable();

        // Exclude neighboring expressed SPLICED same-strand sub-loci within ±2 kb from `locus_bg`
        // (B2 fix) so compact genomes are not penalized by adjacent expressed genes, while keeping
        // unspliced smear flanks unmasked so intronic/smear fragments still trigger locus_bg.
        let spliced_sub_loci: Vec<(u32, u32)> = if strand != Strand::Unstranded {
            let mut j_cursors = vec![0usize; proj.juncs_per_sample.len()];
            let mut out_spliced = Vec::new();
            for &(ns, ne) in &all_sub_loci {
                if ns >= ne {
                    continue;
                }
                let mut has_splice_junc = false;
                for (s_idx, juncs) in proj.juncs_per_sample.iter().enumerate() {
                    while j_cursors[s_idx] < juncs.len() && juncs[j_cursors[s_idx]].0.donor < ns {
                        j_cursors[s_idx] += 1;
                    }
                    if !has_splice_junc {
                        for (jk, st) in &juncs[j_cursors[s_idx]..] {
                            if jk.donor >= ne {
                                break;
                            }
                            if jk.acceptor <= ne
                                && jk.donor < jk.acceptor
                                && st.read_count >= 2
                                && strands_compatible(jk.strand, strand)
                            {
                                has_splice_junc = true;
                                break;
                            }
                        }
                    }
                }
                if has_splice_junc
                    || strand_guides
                        .iter()
                        .any(|g| !g.introns.is_empty() && g.start < ne && g.end > ns)
                {
                    out_spliced.push((ns, ne));
                }
            }
            out_spliced
        } else {
            Vec::new()
        };

        // Monotone prefix max end over strand_guides enables O(log G) stateless parallel lookup.
        let mut guide_prefix_max_end: Vec<u32> = Vec::with_capacity(strand_guides.len());
        let mut run_max_end = 0u32;
        for g in &strand_guides {
            run_max_end = run_max_end.max(g.end);
            guide_prefix_max_end.push(run_max_end);
        }

        let build_sub_locus = |idx: usize, (ss, se): (u32, u32)| -> Vec<SpliceGraph> {
            if ss >= se {
                return Vec::new();
            }
            let prev_end = if idx > 0 {
                all_sub_loci[idx - 1].1
            } else {
                tile_group.start
            };
            let next_start = if idx + 1 < all_sub_loci.len() {
                all_sub_loci[idx + 1].0
            } else {
                tile_group.end
            };

            let win_lo = ss.saturating_sub(2000);
            let win_hi = se.saturating_add(2000);
            let mut excluded_bg: Vec<(u32, u32)> = Vec::new();
            if !spliced_sub_loci.is_empty() {
                let s_lo = spliced_sub_loci.partition_point(|&(_, ne)| ne <= win_lo);
                for &(ns, ne) in &spliced_sub_loci[s_lo..] {
                    if ns >= win_hi {
                        break;
                    }
                    if (ns, ne) == (ss, se) || (ns <= ss && se <= ne) {
                        continue;
                    }
                    excluded_bg.push((ns, ne));
                }
            }

            let mut scoped_guides: Vec<GuideTranscript> = Vec::new();
            if !strand_guides.is_empty() {
                let g_lo = guide_prefix_max_end.partition_point(|&me| me <= win_lo);
                for g in &strand_guides[g_lo..] {
                    if g.start >= win_hi {
                        break;
                    }
                    if g.end <= win_lo {
                        continue;
                    }
                    let ov_cur = guide_exon_overlap(g, ss, se);
                    if ov_cur == 0 {
                        continue;
                    }
                    if g.start < prev_end || g.end > next_start {
                        let ov_prev = if idx > 0 {
                            guide_exon_overlap(g, all_sub_loci[idx - 1].0, prev_end)
                        } else {
                            0
                        };
                        let ov_next = if idx + 1 < all_sub_loci.len() {
                            guide_exon_overlap(g, next_start, all_sub_loci[idx + 1].1)
                        } else {
                            0
                        };
                        if ov_prev >= ov_cur || ov_next > ov_cur {
                            continue;
                        }
                    }
                    scoped_guides.push(g.clone());
                }
            }

            let g = build_splice_graph_from_projected_with_excluded_bg(
                proj,
                tile_group.chrom_id,
                ss,
                se,
                bpreds,
                &chrom_tus,
                &scoped_guides,
                calib,
                fasta,
                &excluded_bg,
            );
            if !g.exons.is_empty()
                && (!g.guide_transcripts.is_empty()
                    || spans_overlap(&lr_spans, g.start, g.end)
                    || (g.edges.iter().any(|e| e.kind == EdgeKind::SourceToExon)
                        && g.edges.iter().any(|e| e.kind == EdgeKind::ExonToSink)))
            {
                let mut comps = split_graph_into_components(g);
                comps.retain(|cg| {
                    !cg.guide_transcripts.is_empty()
                        || spans_overlap(&lr_spans, cg.start, cg.end)
                        || (cg.edges.iter().any(|e| e.kind == EdgeKind::SourceToExon)
                            && cg.edges.iter().any(|e| e.kind == EdgeKind::ExonToSink))
                });
                comps
            } else {
                Vec::new()
            }
        };

        if all_sub_loci.len() >= 4 && rayon::current_num_threads() > 1 {
            let built: Vec<Vec<SpliceGraph>> = all_sub_loci
                .par_iter()
                .enumerate()
                .map(|(idx, &span)| build_sub_locus(idx, span))
                .collect();
            for comps in built {
                graphs.extend(comps);
            }
        } else {
            for (idx, &span) in all_sub_loci.iter().enumerate() {
                graphs.extend(build_sub_locus(idx, span));
            }
        }
    };

    if has_any_stranded_rna && !has_any_unstranded_rna {
        // Pure stranded cohort: project and drop Plus before projecting Minus to halve peak RSS.
        {
            let pp = ProjectedStrandSignals::build(
                tile_group,
                Strand::Plus,
                calib,
                boundary_out.plus.as_ref(),
            );
            let p_spans = collect_locus_spans_from_proj(
                &pp,
                tile_group.start,
                tile_group.end,
                &chrom_guides,
                calib,
                fasta,
                true,
            );
            process_strand(
                Strand::Plus,
                &pp,
                p_spans,
                boundary_out.split_points_plus.as_slice(),
                boundary_out.plus.as_ref(),
            );
        }
        {
            let pm = ProjectedStrandSignals::build(
                tile_group,
                Strand::Minus,
                calib,
                boundary_out.minus.as_ref(),
            );
            let m_spans = collect_locus_spans_from_proj(
                &pm,
                tile_group.start,
                tile_group.end,
                &chrom_guides,
                calib,
                fasta,
                true,
            );
            process_strand(
                Strand::Minus,
                &pm,
                m_spans,
                boundary_out.split_points_minus.as_slice(),
                boundary_out.minus.as_ref(),
            );
        }
    } else {
        let mut proj_plus: Option<ProjectedStrandSignals<'_>> = None;
        let mut proj_minus: Option<ProjectedStrandSignals<'_>> = None;
        let mut proj_unstr: Option<ProjectedStrandSignals<'_>> = None;

        let mut plus_spans: Vec<(u32, u32)> = Vec::new();
        let mut minus_spans: Vec<(u32, u32)> = Vec::new();
        let mut unstr_spans: Vec<(u32, u32)> = Vec::new();

        if has_any_stranded_rna {
            let pp = ProjectedStrandSignals::build(
                tile_group,
                Strand::Plus,
                calib,
                boundary_out.plus.as_ref(),
            );
            plus_spans = collect_locus_spans_from_proj(
                &pp,
                tile_group.start,
                tile_group.end,
                &chrom_guides,
                calib,
                fasta,
                true,
            );
            proj_plus = Some(pp);

            let pm = ProjectedStrandSignals::build(
                tile_group,
                Strand::Minus,
                calib,
                boundary_out.minus.as_ref(),
            );
            minus_spans = collect_locus_spans_from_proj(
                &pm,
                tile_group.start,
                tile_group.end,
                &chrom_guides,
                calib,
                fasta,
                true,
            );
            proj_minus = Some(pm);

            if has_any_unstranded_rna {
                let pu = ProjectedStrandSignals::build(tile_group, Strand::Unstranded, calib, None);
                let all_unstr = collect_locus_spans_from_proj(
                    &pu,
                    tile_group.start,
                    tile_group.end,
                    &chrom_guides,
                    calib,
                    fasta,
                    false,
                );

                let shallow_alpha = calib.low_depth_alpha();
                let mut plus_dirty = false;
                let mut minus_dirty = false;
                if let Some(fa) = fasta {
                    let mut unstr_junc_agg: BTreeMap<(u32, u32, u8), (u32, f32, u16)> =
                        BTreeMap::new();
                    for (s, sample_j) in pu.juncs_per_sample.iter().enumerate().take(pu.n_rna) {
                        let mode = calib
                            .rna
                            .get(s)
                            .map(|c| c.strand_mode)
                            .unwrap_or(StrandMode::Unstranded);
                        if mode != StrandMode::Unstranded {
                            continue;
                        }
                        for (jk, st) in sample_j {
                            if jk.donor >= jk.acceptor
                                || jk.acceptor - jk.donor > 250_000
                                || st.read_count == 0
                                || st.total_weight() <= 0.0
                            {
                                continue;
                            }
                            let resolved = match jk.strand {
                                Strand::Plus => Strand::Plus,
                                Strand::Minus => Strand::Minus,
                                Strand::Unstranded => {
                                    let p = crate::graph::filters::splice_dinucleotide_logodds(
                                        Some(fa),
                                        tile_group.chrom_id,
                                        jk.donor,
                                        jk.acceptor,
                                        Strand::Plus,
                                    );
                                    let m = crate::graph::filters::splice_dinucleotide_logodds(
                                        Some(fa),
                                        tile_group.chrom_id,
                                        jk.donor,
                                        jk.acceptor,
                                        Strand::Minus,
                                    );
                                    if p > m && p > 0.0 {
                                        Strand::Plus
                                    } else if m > p && m > 0.0 {
                                        Strand::Minus
                                    } else {
                                        Strand::Unstranded
                                    }
                                }
                            };
                            let st_code = match resolved {
                                Strand::Plus => 1u8,
                                Strand::Minus => 2u8,
                                Strand::Unstranded => continue,
                            };
                            let min_ov = st.max_left_overhang.min(st.max_right_overhang);
                            let entry = unstr_junc_agg
                                .entry((jk.donor, jk.acceptor, st_code))
                                .or_insert((0, 0.0, 0));
                            entry.0 = entry.0.saturating_add(st.read_count);
                            entry.1 += st.total_weight();
                            entry.2 = entry.2.max(min_ov);
                        }
                    }
                    for ((donor, acceptor, st_code), (tot_reads, tot_w, max_ov)) in unstr_junc_agg {
                        let ilen = acceptor.saturating_sub(donor);
                        let min_r = if ilen > 100_000 {
                            3
                        } else if shallow_alpha >= 0.10 && ilen <= 50_000 && max_ov >= 8 {
                            1
                        } else {
                            2
                        };
                        if tot_reads < min_r || tot_w < (min_r as f32) {
                            continue;
                        }
                        let ext_s = donor.saturating_sub(150).max(tile_group.start);
                        let ext_e = acceptor.saturating_add(150).min(tile_group.end);
                        match st_code {
                            1 if !span_contains_both(&plus_spans, donor, acceptor) => {
                                plus_spans.push((ext_s, ext_e));
                                plus_dirty = true;
                            }
                            2 if !span_contains_both(&minus_spans, donor, acceptor) => {
                                minus_spans.push((ext_s, ext_e));
                                minus_dirty = true;
                            }
                            _ => {}
                        }
                    }
                }
                if plus_dirty {
                    coalesce_spans(&mut plus_spans);
                    plus_dirty = false;
                }
                if minus_dirty {
                    coalesce_spans(&mut minus_spans);
                    minus_dirty = false;
                }

                for (us, ue) in all_unstr {
                    let overlaps_plus = spans_overlap(&plus_spans, us, ue);
                    let overlaps_minus = spans_overlap(&minus_spans, us, ue);
                    if !overlaps_plus && !overlaps_minus {
                        let inferred = if ue.saturating_sub(us) <= 250_000 {
                            infer_unstranded_locus_strand(&pu, us, ue, &chrom_guides, fasta)
                        } else {
                            Strand::Unstranded
                        };
                        match inferred {
                            Strand::Plus => {
                                plus_spans.push((us, ue));
                                plus_dirty = true;
                            }
                            Strand::Minus => {
                                minus_spans.push((us, ue));
                                minus_dirty = true;
                            }
                            Strand::Unstranded => unstr_spans.push((us, ue)),
                        }
                    } else if overlaps_plus && !overlaps_minus {
                        let mut hit_idx: Option<usize> = None;
                        let mut multi = false;
                        for (idx, &(ps, pe)) in plus_spans.iter().enumerate() {
                            if ps < ue && us < pe {
                                if hit_idx.is_some() {
                                    multi = true;
                                    break;
                                }
                                hit_idx = Some(idx);
                            }
                        }
                        if !multi {
                            if let Some(pi) = hit_idx {
                                let (ps, pe) = plus_spans[pi];
                                let ext_s = us.max(ps.saturating_sub(2_500));
                                let ext_e = ue.min(pe.saturating_add(2_500));
                                if (ext_s < ps || ext_e > pe)
                                    && !spans_overlap(&minus_spans, ext_s, ext_e)
                                {
                                    plus_spans[pi] = (ps.min(ext_s), pe.max(ext_e));
                                    plus_dirty = true;
                                }
                            }
                        }
                    } else if overlaps_minus && !overlaps_plus {
                        let mut hit_idx: Option<usize> = None;
                        let mut multi = false;
                        for (idx, &(ms, me)) in minus_spans.iter().enumerate() {
                            if ms < ue && us < me {
                                if hit_idx.is_some() {
                                    multi = true;
                                    break;
                                }
                                hit_idx = Some(idx);
                            }
                        }
                        if !multi {
                            if let Some(mi) = hit_idx {
                                let (ms, me) = minus_spans[mi];
                                let ext_s = us.max(ms.saturating_sub(2_500));
                                let ext_e = ue.min(me.saturating_add(2_500));
                                if (ext_s < ms || ext_e > me)
                                    && !spans_overlap(&plus_spans, ext_s, ext_e)
                                {
                                    minus_spans[mi] = (ms.min(ext_s), me.max(ext_e));
                                    minus_dirty = true;
                                }
                            }
                        }
                    }
                }
                if plus_dirty {
                    coalesce_spans(&mut plus_spans);
                }
                if minus_dirty {
                    coalesce_spans(&mut minus_spans);
                }
                // In mixed stranded+unstranded cohorts, shallow stranded libraries (e.g. polyA)
                // can dip to zero coverage briefly inside an internal exon while deeper unstranded
                // samples (e.g. total RNA) maintain continuous coverage across the gap. Bridge
                // adjacent same-strand spans when unstranded coverage connects them and no
                // opposite-strand span intervenes.
                bridge_stranded_gaps_with_unstranded(&pu, calib, &mut plus_spans, &minus_spans);
                bridge_stranded_gaps_with_unstranded(&pu, calib, &mut minus_spans, &plus_spans);
                if !unstr_spans.is_empty() {
                    proj_unstr = Some(pu);
                }
            }
        } else {
            let pu = ProjectedStrandSignals::build(tile_group, Strand::Unstranded, calib, None);
            let raw_spans = collect_locus_spans_from_proj(
                &pu,
                tile_group.start,
                tile_group.end,
                &chrom_guides,
                calib,
                fasta,
                false,
            );
            let shallow_alpha = calib.low_depth_alpha();
            let mut plus_juncs: Vec<(u32, u32)> = Vec::new();
            let mut minus_juncs: Vec<(u32, u32)> = Vec::new();
            for (ls, le) in raw_spans {
                if let Some(fa) = fasta {
                    plus_juncs.clear();
                    minus_juncs.clear();
                    let mut raw_junc_cnt: BTreeMap<(u32, u32, u8), (u32, u16)> = BTreeMap::new();
                    for juncs in pu.juncs_per_sample.iter().take(pu.n_rna) {
                        let start_idx = juncs.partition_point(|(jk, _)| jk.donor < ls);
                        for (jk, st) in &juncs[start_idx..] {
                            if jk.donor >= le {
                                break;
                            }
                            if jk.acceptor <= le && jk.donor < jk.acceptor && st.read_count > 0 {
                                let code = match jk.strand {
                                    Strand::Plus => 1u8,
                                    Strand::Minus => 2u8,
                                    Strand::Unstranded => {
                                        let p = crate::graph::filters::splice_dinucleotide_logodds(
                                            Some(fa),
                                            tile_group.chrom_id,
                                            jk.donor,
                                            jk.acceptor,
                                            Strand::Plus,
                                        );
                                        let m = crate::graph::filters::splice_dinucleotide_logodds(
                                            Some(fa),
                                            tile_group.chrom_id,
                                            jk.donor,
                                            jk.acceptor,
                                            Strand::Minus,
                                        );
                                        if p > m && p > 0.0 {
                                            1u8
                                        } else if m > p && m > 0.0 {
                                            2u8
                                        } else {
                                            0u8
                                        }
                                    }
                                };
                                if code != 0 {
                                    let min_ov = st.max_left_overhang.min(st.max_right_overhang);
                                    let entry = raw_junc_cnt
                                        .entry((jk.donor, jk.acceptor, code))
                                        .or_insert((0, 0));
                                    entry.0 = entry.0.saturating_add(st.read_count);
                                    entry.1 = entry.1.max(min_ov);
                                }
                            }
                        }
                    }
                    for ((d, a, code), (cnt, max_ov)) in raw_junc_cnt {
                        let min_c = if shallow_alpha >= 0.10
                            && a.saturating_sub(d) <= 50_000
                            && max_ov >= 8
                        {
                            1
                        } else {
                            2
                        };
                        if cnt >= min_c {
                            if code == 1 {
                                plus_juncs.push((d, a));
                            } else if code == 2 {
                                minus_juncs.push((d, a));
                            }
                        }
                    }
                    match (!plus_juncs.is_empty(), !minus_juncs.is_empty()) {
                        (true, false) => plus_spans.push((ls, le)),
                        (false, true) => minus_spans.push((ls, le)),
                        (true, true) => {
                            extend_unstranded_strand_spans(
                                &pu,
                                ls,
                                le,
                                Strand::Plus,
                                &plus_juncs,
                                &minus_juncs,
                                &mut plus_spans,
                            );
                            extend_unstranded_strand_spans(
                                &pu,
                                ls,
                                le,
                                Strand::Minus,
                                &minus_juncs,
                                &plus_juncs,
                                &mut minus_spans,
                            );
                        }
                        (false, false) => {
                            let inferred =
                                infer_unstranded_locus_strand(&pu, ls, le, &chrom_guides, fasta);
                            match inferred {
                                Strand::Plus => plus_spans.push((ls, le)),
                                Strand::Minus => minus_spans.push((ls, le)),
                                Strand::Unstranded => unstr_spans.push((ls, le)),
                            }
                        }
                    }
                } else {
                    let inferred = infer_unstranded_locus_strand(&pu, ls, le, &chrom_guides, fasta);
                    match inferred {
                        Strand::Plus => plus_spans.push((ls, le)),
                        Strand::Minus => minus_spans.push((ls, le)),
                        Strand::Unstranded => unstr_spans.push((ls, le)),
                    }
                }
            }
            coalesce_spans(&mut plus_spans);
            coalesce_spans(&mut minus_spans);
            if !plus_spans.is_empty() {
                proj_plus = Some(ProjectedStrandSignals::build(
                    tile_group,
                    Strand::Plus,
                    calib,
                    boundary_out.plus.as_ref(),
                ));
            }
            if !minus_spans.is_empty() {
                proj_minus = Some(ProjectedStrandSignals::build(
                    tile_group,
                    Strand::Minus,
                    calib,
                    boundary_out.minus.as_ref(),
                ));
            }
            if !unstr_spans.is_empty() {
                proj_unstr = Some(pu);
            }
        }

        if let Some(pp) = proj_plus.take() {
            process_strand(
                Strand::Plus,
                &pp,
                plus_spans,
                boundary_out.split_points_plus.as_slice(),
                boundary_out.plus.as_ref(),
            );
        }
        if let Some(pm) = proj_minus.take() {
            process_strand(
                Strand::Minus,
                &pm,
                minus_spans,
                boundary_out.split_points_minus.as_slice(),
                boundary_out.minus.as_ref(),
            );
        }
        if let Some(pu) = proj_unstr.take() {
            process_strand(Strand::Unstranded, &pu, unstr_spans, &[], None);
        }
    }

    // In all-unstranded cohorts, splitting opposite-strand spliced spans can leave isolated
    // single-exon disconnected fragments whose coordinates already belong to an opposite-strand
    // spliced exon (e.g. a + exon inside a - locus pad). Drop those redundant ghosts.
    if !has_any_stranded_rna {
        let mut plus_spliced_exons: Vec<(u32, u32)> = Vec::new();
        let mut minus_spliced_exons: Vec<(u32, u32)> = Vec::new();
        for g in &graphs {
            let has_splice = g.edges.iter().any(|e| e.kind == EdgeKind::Splice);
            if !has_splice {
                continue;
            }
            let target = match g.strand {
                Strand::Plus => &mut plus_spliced_exons,
                Strand::Minus => &mut minus_spliced_exons,
                Strand::Unstranded => continue,
            };
            for ex in &g.exons {
                target.push((ex.start, ex.end));
            }
        }
        coalesce_spans(&mut plus_spliced_exons);
        coalesce_spans(&mut minus_spliced_exons);
        let overlaps_exon_list = |exs: &[(u32, u32)], s: u32, e: u32| -> bool {
            let idx = exs.partition_point(|&(_, ee)| ee <= s);
            exs[idx..]
                .iter()
                .take_while(|&&(es, _)| es < e)
                .any(|&(es, ee)| es < e && ee > s)
        };
        graphs.retain(|g| {
            if g.exons.len() > 1 || !g.guide_transcripts.is_empty() {
                return true;
            }
            let has_splice = g.edges.iter().any(|e| e.kind == EdgeKind::Splice);
            if has_splice {
                return true;
            }
            let gs = g.exons[0].start;
            let ge = g.exons[0].end;
            match g.strand {
                Strand::Plus => !overlaps_exon_list(&minus_spliced_exons, gs, ge),
                Strand::Minus => !overlaps_exon_list(&plus_spliced_exons, gs, ge),
                Strand::Unstranded => true,
            }
        });
    }

    graphs.sort_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
    });
    graphs
}

/// Decomposes a `SpliceGraph` into disconnected connected components over internal edges
/// (`Contiguous`, `Splice`, `RetainedIntron`) so co-located disconnected genes inside wide
/// unstranded spans do not share a single `max_k` budget or inflate `O(V^2)` flow matrices.
fn split_graph_into_components(g: SpliceGraph) -> Vec<SpliceGraph> {
    let n = g.exons.len();
    if n <= 1 {
        return vec![g];
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in &g.edges {
        if matches!(
            e.kind,
            EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
        ) && e.from < n
            && e.to < n
            && e.from != e.to
        {
            adj[e.from].push(e.to);
            adj[e.to].push(e.from);
        }
    }

    let mut comp_id = vec![usize::MAX; n];
    let mut queue = Vec::with_capacity(n);
    let mut num_comps = 0usize;
    for start in 0..n {
        if comp_id[start] != usize::MAX {
            continue;
        }
        comp_id[start] = num_comps;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for &v in &adj[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = num_comps;
                    queue.push(v);
                }
            }
        }
        num_comps += 1;
    }

    if num_comps <= 1 {
        return vec![g];
    }

    let mut comp_nodes: Vec<Vec<usize>> = vec![Vec::new(); num_comps];
    for (idx, &cid) in comp_id.iter().enumerate() {
        comp_nodes[cid].push(idx);
    }

    let mut old_to_new = vec![usize::MAX; n];
    let mut out = Vec::with_capacity(num_comps);
    for nodes in comp_nodes {
        if nodes.is_empty() {
            continue;
        }
        let cn = nodes.len();
        let src_new = cn;
        let snk_new = cn + 1;
        let mut exons = Vec::with_capacity(cn);
        let mut nascent_tss_pause_per_node = if g.nascent_tss_pause_per_node.len() == n {
            Vec::with_capacity(cn)
        } else {
            Vec::new()
        };
        let mut nascent_ttz_drop_per_node = if g.nascent_ttz_drop_per_node.len() == n {
            Vec::with_capacity(cn)
        } else {
            Vec::new()
        };
        let mut exon_upstream_5p_cov = if g.exon_upstream_5p_cov.len() == n {
            Vec::with_capacity(cn)
        } else {
            Vec::new()
        };
        let mut exon_first100_5p_cov = if g.exon_first100_5p_cov.len() == n {
            Vec::with_capacity(cn)
        } else {
            Vec::new()
        };
        let mut exon_polya_clip_3p = if g.exon_polya_clip_3p.len() == n {
            Vec::with_capacity(cn)
        } else {
            Vec::new()
        };
        let mut c_start = u32::MAX;
        let mut c_end = 0u32;
        for (new_idx, &old_idx) in nodes.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
            let mut ex = g.exons[old_idx].clone();
            ex.id = new_idx;
            c_start = c_start.min(ex.start);
            c_end = c_end.max(ex.end);
            exons.push(ex);
            if g.nascent_tss_pause_per_node.len() == n {
                nascent_tss_pause_per_node.push(g.nascent_tss_pause_per_node[old_idx]);
            }
            if g.nascent_ttz_drop_per_node.len() == n {
                nascent_ttz_drop_per_node.push(g.nascent_ttz_drop_per_node[old_idx]);
            }
            if g.exon_upstream_5p_cov.len() == n {
                exon_upstream_5p_cov.push(g.exon_upstream_5p_cov[old_idx].clone());
            }
            if g.exon_first100_5p_cov.len() == n {
                exon_first100_5p_cov.push(g.exon_first100_5p_cov[old_idx].clone());
            }
            if g.exon_polya_clip_3p.len() == n {
                exon_polya_clip_3p.push(g.exon_polya_clip_3p[old_idx].clone());
            }
        }

        let mut old_edge_to_new: FastHashMap<usize, usize> = FastHashMap::default();
        let mut edges = Vec::new();
        let has_edge_nasc = g.nascent_intron_rate_per_edge.len() == g.edges.len();
        let mut nascent_intron_rate_per_edge: Vec<Vec<f32>> = Vec::new();
        for (orig_eidx, e) in g.edges.iter().enumerate() {
            let belongs = if e.kind == EdgeKind::SourceToExon {
                e.to < n && old_to_new[e.to] != usize::MAX
            } else if e.kind == EdgeKind::ExonToSink {
                e.from < n && old_to_new[e.from] != usize::MAX
            } else {
                e.from < n
                    && e.to < n
                    && old_to_new[e.from] != usize::MAX
                    && old_to_new[e.to] != usize::MAX
            };
            if !belongs {
                continue;
            }
            let new_from = if e.kind == EdgeKind::SourceToExon {
                src_new
            } else {
                old_to_new[e.from]
            };
            let new_to = if e.kind == EdgeKind::ExonToSink {
                snk_new
            } else {
                old_to_new[e.to]
            };
            let eid_new = edges.len();
            old_edge_to_new.insert(e.id, eid_new);
            let mut ne = e.clone();
            ne.id = eid_new;
            ne.from = new_from;
            ne.to = new_to;
            edges.push(ne);
            if has_edge_nasc {
                nascent_intron_rate_per_edge
                    .push(g.nascent_intron_rate_per_edge[orig_eidx].clone());
            }
        }

        let mut phased_subpaths = Vec::new();
        for ps in &g.phased_subpaths {
            let mut new_seq: SmallVec<[usize; 6]> = SmallVec::with_capacity(ps.edge_seq.len());
            let mut ok = true;
            for &eid in &ps.edge_seq {
                if let Some(&neid) = old_edge_to_new.get(&eid) {
                    new_seq.push(neid);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && new_seq.len() >= 2 {
                phased_subpaths.push(PhasedSubpath {
                    edge_seq: new_seq,
                    counts_per_sample: ps.counts_per_sample.clone(),
                    is_gapped: ps.is_gapped,
                    is_long_read: ps.is_long_read,
                    is_snv_phased: ps.is_snv_phased,
                    expected_span_bp: ps.expected_span_bp,
                });
            }
        }

        let mut snv_trans_conflicts = Vec::new();
        for tc in &g.snv_trans_conflicts {
            if let (Some(&na), Some(&nb)) = (
                old_edge_to_new.get(&tc.edge_a),
                old_edge_to_new.get(&tc.edge_b),
            ) {
                snv_trans_conflicts.push(SnvTransConflict {
                    edge_a: na,
                    edge_b: nb,
                    counts_per_sample: tc.counts_per_sample.clone(),
                });
            }
        }

        let guide_transcripts: Vec<GuideTranscript> = g
            .guide_transcripts
            .iter()
            .filter(|gt| gt.exons.iter().any(|&(es, ee)| es < c_end && ee > c_start))
            .cloned()
            .collect();

        for &old_idx in &nodes {
            old_to_new[old_idx] = usize::MAX;
        }

        out.push(SpliceGraph {
            chrom_id: g.chrom_id,
            start: c_start,
            end: c_end,
            strand: g.strand,
            source_node: src_new,
            sink_node: snk_new,
            exons,
            edges,
            phased_subpaths,
            guide_transcripts,
            has_nascent_locus: g.has_nascent_locus,
            locus_bg_per_sample: g.locus_bg_per_sample.clone(),
            nascent_rate_locus: g.nascent_rate_locus,
            pause_index_locus: g.pause_index_locus,
            ttz_end_locus: g.ttz_end_locus,
            tss_pause_dist_locus: g.tss_pause_dist_locus,
            nascent_intron_rate_per_edge,
            nascent_tss_pause_per_node,
            nascent_ttz_drop_per_node,
            snv_trans_conflicts,
            exon_upstream_5p_cov,
            exon_first100_5p_cov,
            exon_polya_clip_3p,
            ..Default::default()
        });
    }

    out
}

#[inline]
fn spans_overlap(sorted_spans: &[(u32, u32)], us: u32, ue: u32) -> bool {
    let idx = sorted_spans.partition_point(|&(_, e)| e <= us);
    if let Some(&(s, e)) = sorted_spans.get(idx) {
        s < ue && us < e
    } else {
        false
    }
}

#[inline]
fn span_contains_both(sorted_spans: &[(u32, u32)], d: u32, a: u32) -> bool {
    let idx = sorted_spans.partition_point(|&(_, e)| e <= d);
    if let Some(&(s, e)) = sorted_spans.get(idx) {
        s <= d && a <= e
    } else {
        false
    }
}

fn coalesce_spans(spans: &mut Vec<(u32, u32)>) {
    if spans.is_empty() {
        return;
    }
    spans.sort_unstable();
    let mut write = 0usize;
    for i in 1..spans.len() {
        if spans[i].0 <= spans[write].1 {
            spans[write].1 = spans[write].1.max(spans[i].1);
        } else {
            write += 1;
            spans[write] = spans[i];
        }
    }
    spans.truncate(write + 1);
}

fn collect_locus_spans_from_proj(
    proj: &ProjectedStrandSignals,
    tg_start: u32,
    tg_end: u32,
    chrom_guides: &[GuideTranscript],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    stranded_only: bool,
) -> Vec<(u32, u32)> {
    let mut intervals: Vec<(u32, u32)> = Vec::new();
    let mut junc_reads: BTreeMap<(u32, u32), (u32, u16)> = BTreeMap::new();
    let shallow_alpha = calib.low_depth_alpha();
    for s in 0..proj.n_rna {
        let mode = calib
            .rna
            .get(s)
            .map(|c| c.strand_mode)
            .unwrap_or(StrandMode::Unstranded);
        if stranded_only && mode == StrandMode::Unstranded {
            continue;
        }
        for &(cs, ce, d) in &proj.sense_covs[s] {
            if cs < ce && d > 0.0 {
                intervals.push((cs, ce));
            }
        }
        for (jk, st) in &proj.juncs_per_sample[s] {
            if jk.donor < jk.acceptor
                && st.read_count > 0
                && strands_compatible(jk.strand, proj.strand)
            {
                let min_ov = st.max_left_overhang.min(st.max_right_overhang);
                let e = junc_reads.entry((jk.donor, jk.acceptor)).or_insert((0, 0));
                e.0 = e.0.saturating_add(st.read_count);
                e.1 = e.1.max(min_ov);
            }
        }
    }
    for ((d, a), (rcnt, max_ov)) in junc_reads {
        let ilen = a - d;
        let min_reads = if ilen > 50_000 {
            if shallow_alpha >= 0.50 && ilen <= 100_000 && max_ov >= 12 {
                2
            } else {
                3
            }
        } else if shallow_alpha >= 0.10 && max_ov >= 8 {
            let canon_ok = match fasta {
                Some(fa) => {
                    crate::graph::filters::splice_dinucleotide_logodds(
                        Some(fa),
                        proj.chrom_id,
                        d,
                        a,
                        proj.strand,
                    ) >= 0.5
                }
                None => max_ov >= 10,
            };
            if canon_ok {
                1
            } else if proj.n_rna >= 2 || ilen > 10_000 {
                2
            } else {
                1
            }
        } else if proj.n_rna >= 2 || ilen > 10_000 {
            2
        } else {
            1
        };
        if rcnt >= min_reads {
            intervals.push((d, a));
        }
    }

    if intervals.is_empty() {
        return Vec::new();
    }

    intervals.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    // Expand active loci to include overlapping matching-strand -G guide transcripts using O(G + L)
    let mut expanded = false;
    let mut m_idx = 0usize;
    for g in chrom_guides {
        if !strands_compatible(g.strand, proj.strand) || g.start >= tg_end || g.end <= tg_start {
            continue;
        }
        while m_idx < merged.len() && merged[m_idx].1 <= g.start {
            m_idx += 1;
        }
        for seg in &mut merged[m_idx..] {
            if seg.0 >= g.end {
                break;
            }
            seg.0 = seg.0.min(g.start.max(tg_start));
            seg.1 = seg.1.max(g.end.min(tg_end));
            expanded = true;
        }
    }
    if expanded {
        merged.sort_unstable();
        let mut coalesced: Vec<(u32, u32)> = Vec::new();
        for (s, e) in merged {
            if let Some(last) = coalesced.last_mut() {
                if s < last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            coalesced.push((s, e));
        }
        return coalesced;
    }

    merged
}

fn bridge_stranded_gaps_with_unstranded(
    pu: &ProjectedStrandSignals,
    calib: &CohortCalibration,
    same_spans: &mut Vec<(u32, u32)>,
    opp_spans: &[(u32, u32)],
) {
    if same_spans.len() < 2 {
        return;
    }
    const MAX_BRIDGE_GAP_BP: u32 = 2_500;
    const MAX_UNSTR_MICRO_GAP: u32 = 40;

    let mut unstr_cov_runs: Vec<(u32, u32)> = Vec::new();
    for (s, runs) in pu.sense_covs.iter().enumerate().take(pu.n_rna) {
        let mode = calib
            .rna
            .get(s)
            .map(|c| c.strand_mode)
            .unwrap_or(StrandMode::Unstranded);
        if mode != StrandMode::Unstranded {
            continue;
        }
        for &(rs, re, v) in runs {
            if rs < re && v > 0.0 {
                unstr_cov_runs.push((rs, re));
            }
        }
    }
    if unstr_cov_runs.is_empty() {
        return;
    }
    unstr_cov_runs.sort_unstable();
    let mut merged_cov: Vec<(u32, u32)> = Vec::with_capacity(unstr_cov_runs.len());
    for (s, e) in unstr_cov_runs {
        if let Some(last) = merged_cov.last_mut() {
            if s <= last.1.saturating_add(MAX_UNSTR_MICRO_GAP) {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged_cov.push((s, e));
    }

    let is_bridged = |gap_s: u32, gap_e: u32| -> bool {
        let idx = merged_cov.partition_point(|&(_, e)| e < gap_s);
        if let Some(&(cs, ce)) = merged_cov.get(idx) {
            cs <= gap_s.saturating_add(MAX_UNSTR_MICRO_GAP)
                && ce.saturating_add(MAX_UNSTR_MICRO_GAP) >= gap_e
        } else {
            false
        }
    };

    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(same_spans.len());
    for &(s, e) in same_spans.iter() {
        if let Some(last) = merged.last_mut() {
            let gap = s.saturating_sub(last.1);
            if gap <= MAX_BRIDGE_GAP_BP
                && !spans_overlap(opp_spans, last.1, s)
                && is_bridged(last.1, s)
            {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    *same_spans = merged;
}

fn extend_unstranded_strand_spans(
    proj: &ProjectedStrandSignals,
    ls: u32,
    le: u32,
    strand: Strand,
    same_juncs: &[(u32, u32)],
    opp_juncs: &[(u32, u32)],
    out_spans: &mut Vec<(u32, u32)>,
) {
    const MAX_GAP_BP: u32 = 80;
    const MIN_FLANK_BP: u32 = 200;
    const MAX_UTR3_PAD: u32 = 15_000;
    const MAX_UTR5_PAD: u32 = 3_000;

    let mut cov_runs: Vec<(u32, u32)> = Vec::new();
    for runs in proj.sense_covs.iter().take(proj.n_rna) {
        let start_idx = runs.partition_point(|&(_, e, _)| e <= ls);
        for &(rs, re, v) in &runs[start_idx..] {
            if rs >= le {
                break;
            }
            if v > 0.0 {
                cov_runs.push((rs.max(ls), re.min(le)));
            }
        }
    }
    cov_runs.sort_unstable();
    let mut merged_cov: Vec<(u32, u32)> = Vec::with_capacity(cov_runs.len());
    for (s, e) in cov_runs {
        if let Some(last) = merged_cov.last_mut() {
            if s <= last.1.saturating_add(MAX_GAP_BP) {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged_cov.push((s, e));
    }

    let find_cov_interval = |pos: u32| -> Option<(u32, u32)> {
        let idx = merged_cov.partition_point(|&(_, e)| e.saturating_add(MAX_GAP_BP) < pos);
        merged_cov.get(idx).copied().filter(|&(cs, ce)| {
            cs <= pos.saturating_add(MAX_GAP_BP) && ce.saturating_add(MAX_GAP_BP) >= pos
        })
    };

    let (max_left_pad, max_right_pad) = match strand {
        Strand::Plus => (MAX_UTR5_PAD, MAX_UTR3_PAD),
        Strand::Minus => (MAX_UTR3_PAD, MAX_UTR5_PAD),
        Strand::Unstranded => (MAX_UTR3_PAD, MAX_UTR3_PAD),
    };

    for &(d, a) in same_juncs {
        let min_l = d.saturating_sub(MIN_FLANK_BP).max(ls);
        let min_r = a.saturating_add(MIN_FLANK_BP).min(le);

        let raw_l = find_cov_interval(d)
            .map(|(cs, _)| cs.max(d.saturating_sub(max_left_pad)))
            .unwrap_or(min_l)
            .min(d)
            .max(ls);
        let raw_r = find_cov_interval(a)
            .map(|(_, ce)| ce.min(a.saturating_add(max_right_pad)))
            .unwrap_or(min_r)
            .max(a)
            .min(le);

        let opp_left_bound = opp_juncs
            .iter()
            .filter(|&&(_, oa)| oa <= d)
            .map(|&(_, oa)| oa)
            .max();
        let opp_right_bound = opp_juncs
            .iter()
            .filter(|&&(od, _)| od >= a)
            .map(|&(od, _)| od)
            .min();

        let span_l = match opp_left_bound {
            Some(oa) if oa > raw_l => oa.min(min_l),
            _ => raw_l,
        };
        let span_r = match opp_right_bound {
            Some(od) if od < raw_r => od.max(min_r),
            _ => raw_r,
        };
        out_spans.push((span_l, span_r));
    }
}

fn infer_unstranded_locus_strand(
    proj: &ProjectedStrandSignals,
    ls: u32,
    le: u32,
    chrom_guides: &[GuideTranscript],
    fasta: Option<&FastaStore>,
) -> Strand {
    let mut plus_score = 0.0f32;
    let mut minus_score = 0.0f32;
    for s in 0..proj.n_rna {
        let juncs = &proj.juncs_per_sample[s];
        let start_idx = juncs.partition_point(|(jk, _)| jk.donor < ls);
        for (jk, st) in &juncs[start_idx..] {
            if jk.donor >= le {
                break;
            }
            if jk.acceptor <= le {
                let w = st.total_weight();
                match jk.strand {
                    Strand::Plus => plus_score += w,
                    Strand::Minus => minus_score += w,
                    Strand::Unstranded => {
                        if let Some(fa) = fasta {
                            let p = crate::graph::filters::splice_dinucleotide_logodds(
                                Some(fa),
                                proj.chrom_id,
                                jk.donor,
                                jk.acceptor,
                                Strand::Plus,
                            );
                            let m = crate::graph::filters::splice_dinucleotide_logodds(
                                Some(fa),
                                proj.chrom_id,
                                jk.donor,
                                jk.acceptor,
                                Strand::Minus,
                            );
                            if p > m {
                                plus_score += w;
                            } else if m > p {
                                minus_score += w;
                            }
                        }
                    }
                }
            }
        }
    }
    let g_idx = chrom_guides.partition_point(|g| g.end <= ls);
    for g in &chrom_guides[g_idx..] {
        if g.start >= le {
            break;
        }
        if g.end > ls {
            match g.strand {
                Strand::Plus => plus_score += 1.0,
                Strand::Minus => minus_score += 1.0,
                Strand::Unstranded => {}
            }
        }
    }
    if plus_score > minus_score && plus_score > 0.0 {
        Strand::Plus
    } else if minus_score > plus_score && minus_score > 0.0 {
        Strand::Minus
    } else {
        Strand::Unstranded
    }
}

fn apply_split_points_from_proj(
    proj: &ProjectedStrandSignals,
    ls: u32,
    le: u32,
    split_pts: &[u32],
    strand_guides: &[GuideTranscript],
) -> Vec<(u32, u32)> {
    if split_pts.is_empty() {
        return vec![(ls, le)];
    }

    // Slice candidate split_pts inside (ls+20, le-20) via O(log S) binary search
    let sp_lo = split_pts.partition_point(|&x| x <= ls + 20);
    let sp_hi = split_pts.partition_point(|&x| x + 20 < le);
    if sp_lo >= sp_hi {
        return vec![(ls, le)];
    }

    // Collect spanning introns inside [ls, le] via O(log J) binary search
    let mut spanning_introns: Vec<(u32, u32)> = Vec::new();
    for s in 0..proj.n_rna {
        let juncs = &proj.juncs_per_sample[s];
        let j_idx = juncs.partition_point(|(jk, _)| jk.donor < ls);
        for (jk, st) in &juncs[j_idx..] {
            if jk.donor >= le {
                break;
            }
            if jk.acceptor <= le
                && jk.donor < jk.acceptor
                && st.read_count >= 2
                && strands_compatible(jk.strand, proj.strand)
            {
                spanning_introns.push((jk.donor, jk.acceptor));
            }
        }
    }
    let g_idx = strand_guides.partition_point(|g| g.end <= ls);
    for g in &strand_guides[g_idx..] {
        if g.start >= le {
            break;
        }
        if g.start >= ls && g.end <= le {
            spanning_introns.extend_from_slice(&g.introns);
        }
    }

    let mut valid_splits: Vec<u32> = split_pts[sp_lo..sp_hi]
        .iter()
        .copied()
        .filter(|&x| !spanning_introns.iter().any(|&(d, a)| d < x && x < a))
        .collect();
    valid_splits.sort_unstable();
    valid_splits.dedup();

    if valid_splits.is_empty() {
        return vec![(ls, le)];
    }

    let mut out = Vec::with_capacity(valid_splits.len() + 1);
    let mut cur = ls;
    for sp in valid_splits {
        if sp > cur {
            out.push((cur, sp));
            cur = sp;
        }
    }
    if cur < le {
        out.push((cur, le));
    }
    out
}

#[inline]
fn guide_exon_overlap(g: &GuideTranscript, s: u32, e: u32) -> u32 {
    g.exons
        .iter()
        .map(|&(es, ee)| ee.min(e).saturating_sub(es.max(s)))
        .sum()
}

#[inline]
fn strands_compatible(a: Strand, b: Strand) -> bool {
    a == b || a == Strand::Unstranded || b == Strand::Unstranded
}

fn near_any(anchors: &BTreeSet<u32>, pos: u32, tol: u32) -> bool {
    let lo = pos.saturating_sub(tol);
    let hi = pos.saturating_add(tol);
    anchors.range(lo..=hi).next().is_some()
}

pub(crate) struct CohortPolyaWeights {
    pub is_mixed_cohort: bool,
    pub polya_weight: Vec<f32>,
    pub is_polya_like: Vec<bool>,
}

pub(crate) fn compute_cohort_polya_weights(
    calib: &CohortCalibration,
    n_rna: usize,
) -> CohortPolyaWeights {
    if n_rna == 0 {
        return CohortPolyaWeights {
            is_mixed_cohort: false,
            polya_weight: Vec::new(),
            is_polya_like: Vec::new(),
        };
    }
    let default_rc = RnaCalibration::default();
    let mut ratios = Vec::with_capacity(n_rna);
    let mut r_min = f32::INFINITY;
    let mut r_max = 0.0f32;
    for s in 0..n_rna {
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        let r = if rc.pre_mrna_ratio.is_finite() {
            rc.pre_mrna_ratio.clamp(1e-4, 0.95)
        } else {
            0.02
        };
        ratios.push(r);
        r_min = r_min.min(r);
        r_max = r_max.max(r);
    }
    let is_mixed_cohort = n_rna >= 2 && r_max >= 2.0 * r_min && (r_max - r_min) >= 0.03;
    if !is_mixed_cohort {
        return CohortPolyaWeights {
            is_mixed_cohort: false,
            polya_weight: vec![1.0; n_rna],
            is_polya_like: vec![false; n_rna],
        };
    }

    let mut raw_w = Vec::with_capacity(n_rna);
    let mut w_max = 0.0f32;
    let mut is_polya_like = Vec::with_capacity(n_rna);
    let polya_cut = (2.5 * r_min).max(0.05);
    for &r in &ratios {
        let rw = 1.0 / (r.max(0.005) + 0.01);
        raw_w.push(rw);
        w_max = w_max.max(rw);
        is_polya_like.push(r <= polya_cut && r < 0.08);
    }
    let denom = w_max.max(1e-6);
    let polya_weight = raw_w
        .into_iter()
        .map(|rw| (rw / denom).clamp(0.01, 1.0))
        .collect();

    CohortPolyaWeights {
        is_mixed_cohort: true,
        polya_weight,
        is_polya_like,
    }
}

#[inline]
pub(crate) fn is_polya_sample_active(cov_s: f32, rc: &RnaCalibration) -> bool {
    if !cov_s.is_finite() || cov_s <= 0.0 {
        return false;
    }
    let mu_bg = if rc.mu_bg.is_finite() {
        rc.mu_bg.max(0.0)
    } else {
        0.05
    };
    let norm = if rc.norm_factor.is_finite() {
        rc.norm_factor.max(1e-3)
    } else {
        1.0
    };
    cov_s > 2.0 * mu_bg.max(0.5) && (cov_s / norm) >= 0.15
}

/// Returns `true` iff polyA-like sample `s` is genuinely active in a mixed `polyA + total`
/// cohort — requiring BOTH individual activity (`is_polya_sample_active`) AND non-trace
/// normalized depth relative to the cohort's max non-polyA (total-RNA) sample (`>= 5%`).
/// Prevents trace oligo-dT leakage (`0.2%–2%`, e.g. `2–3x` on `1,500x` total-RNA `MALAT1` /
/// `NEAT1_2`) from down-weighting dominant total-RNA libraries or mis-trimming non-polyA lncRNAs.
#[inline]
pub(crate) fn is_polya_sample_active_in_cohort(
    covs: &[f32],
    s: usize,
    calib: &CohortCalibration,
    polya_ctx: &CohortPolyaWeights,
) -> bool {
    let default_rc = RnaCalibration::default();
    let rc = calib.rna.get(s).unwrap_or(&default_rc);
    let cov_s = covs.get(s).copied().unwrap_or(0.0);
    if !is_polya_sample_active(cov_s, rc) {
        return false;
    }
    let norm_s = if rc.norm_factor.is_finite() {
        rc.norm_factor.max(1e-3)
    } else {
        1.0
    };
    let n_rna = covs.len().min(polya_ctx.is_polya_like.len());
    let mut max_total_norm = 0.0_f32;
    for t in 0..n_rna {
        if !polya_ctx.is_polya_like[t] {
            let rc_t = calib.rna.get(t).unwrap_or(&default_rc);
            let norm_t = if rc_t.norm_factor.is_finite() {
                rc_t.norm_factor.max(1e-3)
            } else {
                1.0
            };
            let ct = covs[t];
            if ct.is_finite() && ct > 0.0 {
                max_total_norm = max_total_norm.max(ct / norm_t);
            }
        }
    }
    max_total_norm <= 0.0 || (cov_s / norm_s) >= 0.05 * max_total_norm
}

fn fill_sample_eff_weights_for_covs(
    covs: &[f32],
    n_rna: usize,
    calib: &CohortCalibration,
    polya_ctx: &CohortPolyaWeights,
    out: &mut Vec<f32>,
) {
    out.resize(n_rna, 1.0);
    if n_rna == 0 {
        return;
    }
    if !polya_ctx.is_mixed_cohort {
        out.fill(1.0);
        return;
    }
    let default_rc = RnaCalibration::default();
    let mut active_polya_norm_sum = 0.0f32;
    let mut active_polya_cnt = 0usize;
    for (s, &is_pa) in polya_ctx.is_polya_like.iter().enumerate().take(n_rna) {
        if is_pa && is_polya_sample_active_in_cohort(covs, s, calib, polya_ctx) {
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            let norm = if rc.norm_factor.is_finite() {
                rc.norm_factor.max(1e-3)
            } else {
                1.0
            };
            active_polya_norm_sum += norm;
            active_polya_cnt += 1;
        }
    }
    if active_polya_cnt == 0 {
        out.fill(1.0);
        return;
    }
    let ref_norm = active_polya_norm_sum / (active_polya_cnt as f32);
    for (s, slot) in out.iter_mut().enumerate().take(n_rna) {
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        let norm = if rc.norm_factor.is_finite() {
            rc.norm_factor.max(1e-3)
        } else {
            1.0
        };
        *slot = polya_ctx.polya_weight[s] * (ref_norm / norm);
    }
}

/// Line-sweep piecewise-constant `(weighted_cov, polya_only_cov)` over `[seg_s, seg_e)`.
fn sweep_weighted_polya_profile(
    sense_slices: &[&[(u32, u32, f32)]],
    seg_s: u32,
    seg_e: u32,
    w_weighted: &[f32],
    w_polya: &[f32],
) -> Vec<(u32, u32, f32, f32)> {
    if seg_e <= seg_s || sense_slices.is_empty() {
        return Vec::new();
    }
    let mut coords: Vec<u32> = Vec::with_capacity(32);
    coords.push(seg_s);
    coords.push(seg_e);
    let mut spans: Vec<(u32, u32, f64, f64)> = Vec::new();
    for (s, slice) in sense_slices.iter().enumerate() {
        let ww = w_weighted.get(s).copied().unwrap_or(0.0) as f64;
        let wp = w_polya.get(s).copied().unwrap_or(0.0) as f64;
        if ww <= 0.0 && wp <= 0.0 {
            continue;
        }
        let idx = slice.partition_point(|seg| seg.1 <= seg_s);
        for &(a, b, d) in &slice[idx..] {
            if a >= seg_e {
                break;
            }
            let ca = a.max(seg_s);
            let cb = b.min(seg_e);
            if ca < cb && d > 0.0 {
                let df = d as f64;
                coords.push(ca);
                coords.push(cb);
                spans.push((ca, cb, df * ww, df * wp));
            }
        }
    }
    coords.sort_unstable();
    coords.dedup();
    if coords.len() < 2 {
        return Vec::new();
    }
    let mut diff_w = vec![0.0f64; coords.len()];
    let mut diff_p = vec![0.0f64; coords.len()];
    for (ca, cb, dw, dp) in spans {
        let i0 = coords.binary_search(&ca).unwrap();
        let i1 = coords.binary_search(&cb).unwrap();
        diff_w[i0] += dw;
        diff_w[i1] -= dw;
        diff_p[i0] += dp;
        diff_p[i1] -= dp;
    }
    let mut out = Vec::with_capacity(coords.len() - 1);
    let mut cur_w = 0.0f64;
    let mut cur_p = 0.0f64;
    for k in 0..(coords.len() - 1) {
        cur_w += diff_w[k];
        cur_p += diff_p[k];
        out.push((
            coords[k],
            coords[k + 1],
            cur_w.max(0.0) as f32,
            cur_p.max(0.0) as f32,
        ));
    }
    out
}

fn find_polya_read_end_cluster(
    read_ends: &[Vec<(u32, f32)>],
    active_polya_samples: &[usize],
    start: u32,
    end: u32,
) -> Option<u32> {
    if end <= start || active_polya_samples.is_empty() {
        return None;
    }
    let mut agg: BTreeMap<u32, f32> = BTreeMap::new();
    let mut total = 0.0f32;
    for &s in active_polya_samples {
        let Some(ends) = read_ends.get(s) else {
            continue;
        };
        let idx = ends.partition_point(|&(p, _)| p < start);
        for &(p, cnt) in &ends[idx..] {
            if p >= end {
                break;
            }
            if cnt > 0.0 {
                *agg.entry(p).or_insert(0.0) += cnt;
                total += cnt;
            }
        }
    }
    let mut best: Option<(u32, f32)> = None;
    for (p, cnt) in agg {
        match best {
            Some((_, bc)) if cnt <= bc => {}
            _ => best = Some((p, cnt)),
        }
    }
    match best {
        Some((p, cnt)) if cnt >= 3.0 && cnt >= 0.25 * total => Some(p),
        _ => None,
    }
}

fn has_continuous_total_rna_tail(
    tail_s: u32,
    tail_e: u32,
    anchor_covs: &[f32],
    sense_slices: &[&[(u32, u32, f32)]],
    calib: &CohortCalibration,
) -> bool {
    if tail_e.saturating_sub(tail_s) < 500 {
        return false;
    }
    let default_rc = RnaCalibration::default();
    for (s, slice) in sense_slices.iter().enumerate() {
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        if !rc.pre_mrna_ratio.is_finite() || rc.pre_mrna_ratio < 0.08 {
            continue;
        }
        let mu_bg = if rc.mu_bg.is_finite() {
            rc.mu_bg.max(0.0)
        } else {
            0.05
        };
        let anchor_cov = anchor_covs.get(s).copied().unwrap_or(0.0).max(0.0);
        let mean_thresh = (10.0 * mu_bg).max(0.25 * anchor_cov);
        if rle_mean(slice, tail_s, tail_e) < mean_thresh {
            continue;
        }
        let win_thresh = (5.0 * mu_bg).max(0.10 * anchor_cov);
        let mut win_s = tail_s;
        let mut continuous = true;
        while win_s + 250 <= tail_e {
            if rle_mean(slice, win_s, win_s + 250) < win_thresh {
                continuous = false;
                break;
            }
            win_s += 125;
        }
        if continuous && rle_mean(slice, tail_e - 250, tail_e) < win_thresh {
            continuous = false;
        }
        if continuous {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn trim_one_outer_flank(
    flank_s: u32,
    flank_e: u32,
    is_left_flank: bool,
    is_3p_flank: bool,
    sense_slices: &[&[(u32, u32, f32)]],
    read_ends_flank: Option<&[Vec<(u32, f32)>]>,
    anchor_covs: &[f32],
    calib: &CohortCalibration,
    polya_ctx: &CohortPolyaWeights,
    allow_touch_anchor: bool,
) -> Option<u32> {
    if flank_e.saturating_sub(flank_s) < 25 {
        return None;
    }
    let n_rna = sense_slices.len();
    let default_rc = RnaCalibration::default();

    let mut active_polya_samples = Vec::new();
    let mut w_weighted = vec![0.0f32; n_rna];
    let mut w_polya = vec![0.0f32; n_rna];
    let mut weighted_anchor_cov = 0.0f32;
    let mut polya_anchor_cov = 0.0f32;

    for s in 0..n_rna {
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        let norm = if rc.norm_factor.is_finite() {
            rc.norm_factor.max(1e-3)
        } else {
            1.0
        };
        let ac = anchor_covs.get(s).copied().unwrap_or(0.0);
        let ww = polya_ctx.polya_weight[s] / norm;
        w_weighted[s] = ww;
        weighted_anchor_cov += ww * ac;
        if polya_ctx.is_polya_like[s] {
            let wp = 1.0 / norm;
            w_polya[s] = wp;
            polya_anchor_cov += wp * ac;
            if is_polya_sample_active_in_cohort(anchor_covs, s, calib, polya_ctx) {
                active_polya_samples.push(s);
            }
        }
    }

    if active_polya_samples.is_empty() || weighted_anchor_cov <= 0.0 || polya_anchor_cov <= 0.0 {
        return None;
    }

    let profile =
        sweep_weighted_polya_profile(sense_slices, flank_s, flank_e, &w_weighted, &w_polya);
    if profile.is_empty() {
        return None;
    }

    let w_thresh = 0.10 * weighted_anchor_cov;
    let w_total_only_thresh = 0.30 * weighted_anchor_cov;
    let p_thresh = 0.05 * polya_anchor_cov;
    let keep_seg = |wc: f32, pc: f32| -> bool {
        pc >= p_thresh || (pc > 0.0 && wc >= w_thresh) || wc >= w_total_only_thresh
    };

    let trim_raw = if is_left_flank {
        let mut best_left = flank_e;
        for &(a, b, wc, pc) in profile.iter().rev() {
            if keep_seg(wc, pc) {
                if best_left.saturating_sub(b) < 50 {
                    best_left = a;
                } else {
                    break;
                }
            }
        }
        if best_left.saturating_sub(flank_s) < 25 {
            return None;
        }
        // Confirm mean coverage across the trimmed outer tail [flank_s, best_left) is below threshold
        let mut tail_w = 0.0f64;
        let mut tail_p = 0.0f64;
        let tail_len = (best_left - flank_s) as f64;
        for &(a, b, wc, pc) in &profile {
            if a >= best_left {
                break;
            }
            let cb = b.min(best_left);
            if cb > a {
                let len = (cb - a) as f64;
                tail_w += len * (wc as f64);
                tail_p += len * (pc as f64);
            }
        }
        let mean_w = (tail_w / tail_len) as f32;
        let mean_p = (tail_p / tail_len) as f32;
        if keep_seg(mean_w, mean_p) {
            return None;
        }
        best_left
    } else {
        let mut best_right = flank_s;
        for &(a, b, wc, pc) in &profile {
            if keep_seg(wc, pc) {
                if a.saturating_sub(best_right) < 50 {
                    best_right = b;
                } else {
                    break;
                }
            }
        }
        if flank_e.saturating_sub(best_right) < 25 {
            return None;
        }
        let mut tail_w = 0.0f64;
        let mut tail_p = 0.0f64;
        let tail_len = (flank_e - best_right) as f64;
        for &(a, b, wc, pc) in &profile {
            if b <= best_right {
                continue;
            }
            let ca = a.max(best_right);
            if b > ca {
                let len = (b - ca) as f64;
                tail_w += len * (wc as f64);
                tail_p += len * (pc as f64);
            }
        }
        let mean_w = (tail_w / tail_len) as f32;
        let mean_p = (tail_p / tail_len) as f32;
        if keep_seg(mean_w, mean_p) {
            return None;
        }
        best_right
    };

    let mut snapped = trim_raw;
    if let Some(ends) = read_ends_flank {
        let win_s = trim_raw.saturating_sub(40).max(flank_s);
        let win_e = trim_raw.saturating_add(40).min(flank_e);
        if let Some(cluster_pos) =
            find_polya_read_end_cluster(ends, &active_polya_samples, win_s, win_e)
        {
            let tail_ok = if is_left_flank {
                cluster_pos.saturating_sub(flank_s) >= 25
            } else {
                flank_e.saturating_sub(cluster_pos) >= 25
            };
            if tail_ok {
                snapped = cluster_pos;
            }
        }
    }

    let result = if is_left_flank {
        let min_allowed = flank_s.saturating_add(25);
        let max_allowed = if allow_touch_anchor {
            flank_e
        } else {
            flank_e.saturating_sub(1)
        };
        if min_allowed > max_allowed {
            return None;
        }
        let clamped = snapped.clamp(min_allowed, max_allowed);
        if clamped > flank_s && (allow_touch_anchor || clamped < flank_e) {
            Some(clamped)
        } else {
            None
        }
    } else {
        let min_allowed = if allow_touch_anchor {
            flank_s
        } else {
            flank_s.saturating_add(1)
        };
        let max_allowed = flank_e.saturating_sub(25);
        if min_allowed > max_allowed {
            return None;
        }
        let clamped = snapped.clamp(min_allowed, max_allowed);
        if clamped < flank_e && (allow_touch_anchor || clamped > flank_s) {
            Some(clamped)
        } else {
            None
        }
    };

    if let Some(trim_pos) = result {
        if is_3p_flank {
            let (tail_s, tail_e) = if is_left_flank {
                (flank_s, trim_pos)
            } else {
                (trim_pos, flank_e)
            };
            if tail_e.saturating_sub(tail_s) >= 500
                && has_continuous_total_rna_tail(tail_s, tail_e, anchor_covs, sense_slices, calib)
            {
                return None;
            }
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn trim_outer_flanks_polya(
    eff_start: u32,
    eff_end: u32,
    strand: Strand,
    fixed_anchors: &BTreeSet<u32>,
    donor_set: &BTreeSet<u32>,
    acceptor_set: &BTreeSet<u32>,
    local_guides: &[GuideTranscript],
    sense_slices: &[&[(u32, u32, f32)]],
    starts_5p: &[Vec<(u32, f32)>],
    ends_3p: &[Vec<(u32, f32)>],
    calib: &CohortCalibration,
    polya_ctx: &CohortPolyaWeights,
) -> (u32, u32) {
    if eff_end <= eff_start
        || sense_slices.is_empty()
        || !polya_ctx.is_mixed_cohort
        || !polya_ctx.is_polya_like.iter().any(|&x| x)
    {
        return (eff_start, eff_end);
    }

    let n_rna = sense_slices.len();
    let default_rc = RnaCalibration::default();

    let (left_ends, right_ends) = match strand {
        Strand::Minus => (Some(ends_3p), Some(starts_5p)),
        Strand::Plus => (Some(starts_5p), Some(ends_3p)),
        Strand::Unstranded => (None, None),
    };

    if fixed_anchors.is_empty() {
        // Single-exon ab-initio locus: locate active polyA-supported core (>= 0.25 * polya_peak_cov)
        let mut w_polya = vec![0.0f32; n_rna];
        for s in 0..n_rna {
            if polya_ctx.is_polya_like[s] {
                let rc = calib.rna.get(s).unwrap_or(&default_rc);
                let norm = if rc.norm_factor.is_finite() {
                    rc.norm_factor.max(1e-3)
                } else {
                    1.0
                };
                w_polya[s] = 1.0 / norm;
            }
        }
        let w_zero = vec![0.0f32; n_rna];
        let polya_profile =
            sweep_weighted_polya_profile(sense_slices, eff_start, eff_end, &w_zero, &w_polya);
        let mut polya_peak_cov = 0.0f32;
        for &(a, b, _, pc) in &polya_profile {
            if b.saturating_sub(a) >= 20 {
                polya_peak_cov = polya_peak_cov.max(pc);
            }
        }
        if polya_peak_cov <= 0.0 {
            return (eff_start, eff_end);
        }
        let core_thresh = 0.25 * polya_peak_cov;
        let mut core_start = u32::MAX;
        let mut core_end = 0u32;
        for &(a, b, _, pc) in &polya_profile {
            if b.saturating_sub(a) >= 20 && pc >= core_thresh {
                core_start = core_start.min(a);
                core_end = core_end.max(b);
            }
        }
        if core_start >= core_end || core_start < eff_start || core_end > eff_end {
            return (eff_start, eff_end);
        }
        let core_covs: Vec<f32> = (0..n_rna)
            .map(|s| rle_mean(sense_slices[s], core_start, core_end))
            .collect();
        let has_active_core = (0..n_rna).any(|s| {
            polya_ctx.is_polya_like[s]
                && is_polya_sample_active_in_cohort(&core_covs, s, calib, polya_ctx)
        });
        if !has_active_core {
            return (eff_start, eff_end);
        }
        let new_s = trim_one_outer_flank(
            eff_start,
            core_start,
            true,
            strand == Strand::Minus,
            sense_slices,
            left_ends,
            &core_covs,
            calib,
            polya_ctx,
            true,
        )
        .unwrap_or(eff_start);
        let new_e = trim_one_outer_flank(
            core_end,
            eff_end,
            false,
            strand == Strand::Plus,
            sense_slices,
            right_ends,
            &core_covs,
            calib,
            polya_ctx,
            true,
        )
        .unwrap_or(eff_end);
        return if new_s < new_e {
            (new_s, new_e)
        } else {
            (eff_start, eff_end)
        };
    }

    // Multi-anchor locus: trim strictly outside [anchor_min, anchor_max]
    let anchor_min = *fixed_anchors.first().unwrap();
    let anchor_max = *fixed_anchors.last().unwrap();
    let mut new_start = eff_start;
    let mut new_end = eff_end;

    if eff_start < anchor_min {
        let anchor_min_is_donor = donor_set.contains(&anchor_min);
        let left_adj_s = anchor_min.saturating_sub(150).max(eff_start);
        let guide_right_e = if !anchor_min_is_donor {
            local_guides
                .iter()
                .flat_map(|g| g.exons.iter())
                .filter(|&&(es, ee)| es == anchor_min && ee > es)
                .map(|&(_, ee)| ee.min(anchor_min.saturating_add(150)).min(eff_end))
                .max()
        } else {
            None
        };
        let left_anchor_covs: Vec<f32> = (0..n_rna)
            .map(|s| {
                let lc = rle_mean(sense_slices[s], left_adj_s, anchor_min);
                match guide_right_e {
                    Some(re) if re > anchor_min => {
                        lc.max(rle_mean(sense_slices[s], anchor_min, re))
                    }
                    _ => lc,
                }
            })
            .collect();
        if let Some(trimmed) = trim_one_outer_flank(
            eff_start,
            anchor_min,
            true,
            strand == Strand::Minus,
            sense_slices,
            left_ends,
            &left_anchor_covs,
            calib,
            polya_ctx,
            !anchor_min_is_donor,
        ) {
            new_start = trimmed;
        }
    }

    if eff_end > anchor_max {
        let anchor_max_is_acceptor = acceptor_set.contains(&anchor_max);
        let right_adj_e = anchor_max.saturating_add(150).min(eff_end);
        let guide_left_s = if !anchor_max_is_acceptor {
            local_guides
                .iter()
                .flat_map(|g| g.exons.iter())
                .filter(|&&(es, ee)| ee == anchor_max && ee > es)
                .map(|&(es, _)| es.max(anchor_max.saturating_sub(150)).max(eff_start))
                .min()
        } else {
            None
        };
        let right_anchor_covs: Vec<f32> = (0..n_rna)
            .map(|s| {
                let rc_cov = rle_mean(sense_slices[s], anchor_max, right_adj_e);
                match guide_left_s {
                    Some(ls) if ls < anchor_max => {
                        rc_cov.max(rle_mean(sense_slices[s], ls, anchor_max))
                    }
                    _ => rc_cov,
                }
            })
            .collect();
        if let Some(trimmed) = trim_one_outer_flank(
            anchor_max,
            eff_end,
            false,
            strand == Strand::Plus,
            sense_slices,
            right_ends,
            &right_anchor_covs,
            calib,
            polya_ctx,
            !anchor_max_is_acceptor,
        ) {
            new_end = trimmed;
        }
    }

    if new_start < new_end {
        (new_start, new_end)
    } else {
        (eff_start, eff_end)
    }
}

struct DownstreamContinuation {
    out_50_len: u32,
    out_50_cov: f32,
    out_50_250_len: u32,
    out_50_250_cov: f32,
    out_250_len: u32,
    out_250_cov: f32,
    has_downstream_promoter_or_trough: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_downstream_polya_continuation(
    pos: u32,
    is_left_outside: bool,
    prev_anchor: u32,
    next_anchor: u32,
    ref_in_cov: f32,
    sense_slices: &[&[(u32, u32, f32)]],
    eff_w: &[f32],
    tss_peaks: &[BoundaryPeak],
    starts_5p: &[Vec<(u32, f32)>],
) -> DownstreamContinuation {
    let (o50_s, o50_e, o50_250_s, o50_250_e, o250_s, o250_e, o300_s, o300_e) = if !is_left_outside {
        let lim50 = pos.saturating_add(50).min(next_anchor);
        let lim250 = pos.saturating_add(250).min(next_anchor);
        let lim300 = pos.saturating_add(300).min(next_anchor);
        (pos, lim50, lim50, lim250, pos, lim250, pos, lim300)
    } else {
        let lim50 = pos.saturating_sub(50).max(prev_anchor);
        let lim250 = pos.saturating_sub(250).max(prev_anchor);
        let lim300 = pos.saturating_sub(300).max(prev_anchor);
        (lim50, pos, lim250, lim50, lim250, pos, lim300, pos)
    };

    let weighted_mean = |a: u32, b: u32| -> f32 {
        if b <= a {
            return 0.0;
        }
        sense_slices
            .iter()
            .enumerate()
            .map(|(s, slice)| eff_w.get(s).copied().unwrap_or(1.0) * rle_mean(slice, a, b))
            .sum()
    };

    let out_50_len = o50_e.saturating_sub(o50_s);
    let out_50_250_len = o50_250_e.saturating_sub(o50_250_s);
    let out_250_len = o250_e.saturating_sub(o250_s);

    let out_50_cov = weighted_mean(o50_s, o50_e);
    let out_50_250_cov = weighted_mean(o50_250_s, o50_250_e);
    let out_250_cov = weighted_mean(o250_s, o250_e);

    let (min_20bp_cov, mw_s, mw_e) = if out_250_len < 20 {
        (out_250_cov, o250_s, o250_e)
    } else {
        let mut best = (f32::INFINITY, o250_s, o250_s + 20);
        if !is_left_outside {
            let mut ws = o250_s;
            while ws + 20 <= o250_e {
                let c = weighted_mean(ws, ws + 20);
                if c < best.0 {
                    best = (c, ws, ws + 20);
                }
                if ws + 20 == o250_e {
                    break;
                }
                ws = (ws + 10).min(o250_e - 20);
            }
        } else {
            let mut we = o250_e;
            while we >= o250_s + 20 {
                let ws = we - 20;
                let c = weighted_mean(ws, we);
                if c < best.0 {
                    best = (c, ws, we);
                }
                if ws == o250_s {
                    break;
                }
                we = we.saturating_sub(10).max(o250_s + 20);
            }
        }
        best
    };

    let sustained_drop = (out_250_len > 0 && out_250_cov <= 0.25 * ref_in_cov)
        || (out_50_250_len >= 20 && out_50_250_cov <= 0.25 * ref_in_cov);

    let has_downstream_promoter_or_trough = if sustained_drop {
        true
    } else {
        let has_valley = (out_50_len > 0 && out_50_cov <= 0.20 * ref_in_cov)
            || (out_250_len >= 20 && min_20bp_cov <= 0.15 * ref_in_cov);
        if !has_valley {
            false
        } else {
            let (pt_s, pt_e, peak_s, peak_e) = if !is_left_outside {
                let trough_edge = if min_20bp_cov <= 0.15 * ref_in_cov {
                    mw_e
                } else {
                    o50_e.min(pos.saturating_add(20))
                };
                let p_s = if min_20bp_cov <= 0.15 * ref_in_cov {
                    mw_s
                } else {
                    pos
                };
                (trough_edge.min(o300_e), o300_e, p_s.min(o300_e), o300_e)
            } else {
                let trough_edge = if min_20bp_cov <= 0.15 * ref_in_cov {
                    mw_s
                } else {
                    o50_s.max(pos.saturating_sub(20))
                };
                let p_e = if min_20bp_cov <= 0.15 * ref_in_cov {
                    mw_e
                } else {
                    pos
                };
                (o300_s, trough_edge.max(o300_s), o300_s, p_e.max(o300_s))
            };

            let mut post_trough_cov = 0.0f32;
            if pt_e.saturating_sub(pt_s) >= 20 {
                let mut ws = pt_s;
                while ws + 20 <= pt_e {
                    let we = (ws + 50).min(pt_e);
                    post_trough_cov = post_trough_cov.max(weighted_mean(ws, we));
                    if we == pt_e {
                        break;
                    }
                    ws = ws.saturating_add(25);
                }
            }

            let has_tss_peak = tss_peaks
                .iter()
                .any(|pk| pk.pos >= peak_s && pk.pos <= peak_e && pk.prob >= 0.40);

            let has_5p_cluster = if peak_e > peak_s && post_trough_cov > 0.0 {
                let mut pts: Vec<(u32, f32)> = Vec::new();
                for ends in starts_5p {
                    let idx = ends.partition_point(|&(p, _)| p < peak_s);
                    for &(p, c) in &ends[idx..] {
                        if p > peak_e {
                            break;
                        }
                        if c > 0.0 {
                            pts.push((p, c));
                        }
                    }
                }
                pts.sort_unstable_by_key(|&(p, _)| p);
                let mut max_win_5p = 0.0f32;
                let mut cur_sum = 0.0f32;
                let mut l = 0usize;
                for r in 0..pts.len() {
                    cur_sum += pts[r].1;
                    while pts[r].0.saturating_sub(pts[l].0) > 20 {
                        cur_sum -= pts[l].1;
                        l += 1;
                    }
                    max_win_5p = max_win_5p.max(cur_sum);
                }
                max_win_5p >= 3.0 && max_win_5p >= 0.15 * post_trough_cov
            } else {
                false
            };

            let has_step_up = post_trough_cov >= 3.0 * min_20bp_cov.max(0.05)
                && post_trough_cov >= 0.40 * ref_in_cov;

            has_tss_peak || has_5p_cluster || has_step_up
        }
    };

    DownstreamContinuation {
        out_50_len,
        out_50_cov,
        out_50_250_len,
        out_50_250_cov,
        out_250_len,
        out_250_cov,
        has_downstream_promoter_or_trough,
    }
}

/// Guards continuous covered exons against spurious internal TSS/TES cuts caused by
/// read-overhang bumps or weak BoundaryNet peaks (`prob < 0.55`) without a real coverage
/// drop-off / step-up.
///
/// In Joint mode (`has_nascent_locus == true`), keeps the downstream RNA continuation guard
/// active UNLESS local downstream nascent TTZ cleavage drop (`local_ttz_drop >= 0.55`) or
/// strong canonical PAS cleavage supports cleavage at `pos` (B2 fix).
#[allow(clippy::too_many_arguments)]
fn should_keep_internal_boundary_cut(
    pos: u32,
    prob: f32,
    is_tss: bool,
    is_unspliced_at_cut: bool,
    strand: Strand,
    chrom_id: usize,
    fasta: Option<&FastaStore>,
    has_nascent_locus: bool,
    local_ttz_drop: f32,
    has_local_nascent_tss_pause: bool,
    has_strong_pas: bool,
    fixed_anchors: &BTreeSet<u32>,
    sense_slices: &[&[(u32, u32, f32)]],
    tss_peaks: &[BoundaryPeak],
    kept_tss_cuts: Option<&BTreeSet<u32>>,
    starts_5p: &[Vec<(u32, f32)>],
    calib: &CohortCalibration,
    polya_ctx: &CohortPolyaWeights,
) -> bool {
    if sense_slices.is_empty() {
        return prob >= 0.55;
    }

    // Clamp 50-bp left/right windows to adjacent fixed anchors (splice sites / guide exons)
    // so intronic gaps do not dilute exonic coverage estimates.
    let prev_anchor = fixed_anchors.range(..pos).next_back().copied().unwrap_or(0);
    let next_anchor = fixed_anchors
        .range((pos + 1)..)
        .next()
        .copied()
        .unwrap_or(u32::MAX);

    let left_s = pos.saturating_sub(50).max(prev_anchor);
    let left_e = pos;
    let right_s = pos;
    let right_e = pos.saturating_add(50).min(next_anchor);

    let is_left_outside = match (strand, is_tss) {
        (Strand::Minus, true) => false, // Minus TSS: inside is left, outside is right
        (Strand::Minus, false) => true, // Minus TES: outside is left, inside is right
        (_, true) => true,              // Plus TSS: outside is left, inside is right
        (_, false) => false,            // Plus TES: inside is left, outside is right
    };

    let (out_s, out_e, in_s, in_e, inside_anchor_dist) = if is_left_outside {
        (
            left_s,
            left_e,
            right_s,
            right_e,
            next_anchor.saturating_sub(pos),
        )
    } else {
        (
            right_s,
            right_e,
            left_s,
            left_e,
            pos.saturating_sub(prev_anchor),
        )
    };
    // Cuts very close (<= 60 bp) to a splice site on the inside are commonly overhang-length
    // step-downs; require a near-complete cleavage drop (<= 0.15) instead of 0.45.
    let allow_soft_drop = prob >= 0.55 && inside_anchor_dist > 60;
    let nascent_tss_pause_step_ok =
        is_tss && has_local_nascent_tss_pause && prob >= 0.25 && inside_anchor_dist > 60;

    let n_rna = sense_slices.len();
    let default_rc = RnaCalibration::default();
    let mut in_covs = Vec::with_capacity(n_rna);
    let mut out_covs = Vec::with_capacity(n_rna);
    for slice in sense_slices {
        in_covs.push(rle_mean(slice, in_s, in_e));
        out_covs.push(rle_mean(slice, out_s, out_e));
    }

    let mut eff_w = Vec::new();
    fill_sample_eff_weights_for_covs(&in_covs, n_rna, calib, polya_ctx, &mut eff_w);
    let use_polya = polya_ctx.is_mixed_cohort
        && (0..n_rna).any(|s| {
            polya_ctx.is_polya_like[s]
                && is_polya_sample_active_in_cohort(&in_covs, s, calib, polya_ctx)
        });

    let mut pooled_in = 0.0f32;
    let mut pooled_out = 0.0f32;
    for s in 0..n_rna {
        pooled_in += eff_w[s] * in_covs[s];
        pooled_out += eff_w[s] * out_covs[s];
    }

    // Protect continuous high-depth unspliced lncRNA bodies from spurious internal TSS cuts:
    //  (A) continuous >=25x upstream RNA relative to full downstream plateau max([0..+50],
    //      [+50..+250]) without any >=5x per-sample promoter step (suppresses internal cuts like
    //      MALAT1:65500961/65501851 while preserving real major promoter steps like
    //      MALAT1:65499128 following an 8-33x 5' leader!);
    //  (B1-TSS) rebound edge immediately downstream of a strict FASTA microsatellite/homopolymer
    //           mappability shadow (e.g. NEAT1_2:65437235..65437255 right after `(TA)_35`) where
    //           upstream [-500..-100] coverage matches >=70% of downstream (>=10x raw).
    let raw_out_50: f32 = out_covs.iter().copied().sum();
    let mut major_unspliced_promoter_step = false;
    if is_tss && is_unspliced_at_cut && !has_local_nascent_tss_pause && pooled_in > 0.0 {
        let (up_s, up_e, dn_s, dn_e) = if is_left_outside {
            (
                pos.saturating_sub(250).max(prev_anchor),
                pos.saturating_sub(50).max(prev_anchor),
                pos.saturating_add(50).min(next_anchor),
                pos.saturating_add(250).min(next_anchor),
            )
        } else {
            (
                pos.saturating_add(50).min(next_anchor),
                pos.saturating_add(250).min(next_anchor),
                pos.saturating_sub(250).max(prev_anchor),
                pos.saturating_sub(50).max(prev_anchor),
            )
        };
        let up_50_250 = if up_e.saturating_sub(up_s) >= 20 {
            sense_slices
                .iter()
                .enumerate()
                .map(|(s, sl)| eff_w[s] * rle_mean(sl, up_s, up_e))
                .sum::<f32>()
        } else {
            0.0
        };
        let dn_50_250 = if dn_e.saturating_sub(dn_s) >= 20 {
            sense_slices
                .iter()
                .enumerate()
                .map(|(s, sl)| eff_w[s] * rle_mean(sl, dn_s, dn_e))
                .sum::<f32>()
        } else {
            0.0
        };
        let dn_ref = pooled_in.max(dn_50_250);
        let has_sample_promoter_step = up_e.saturating_sub(up_s) >= 20
            && sense_slices.iter().enumerate().any(|(s, sl)| {
                if eff_w[s] <= 0.0 {
                    return false;
                }
                let u_s = rle_mean(sl, up_s, up_e);
                let d_s = in_covs[s].max(if dn_e.saturating_sub(dn_s) >= 20 {
                    rle_mean(sl, dn_s, dn_e)
                } else {
                    0.0
                });
                d_s >= 20.0 && d_s >= 5.0 * u_s
            });
        if prob >= 0.70
            && dn_50_250 >= 50.0
            && up_50_250 <= 0.10 * dn_50_250
            && pooled_out <= 0.25 * dn_50_250
            && pooled_in >= 2.0 * pooled_out
        {
            major_unspliced_promoter_step = true;
        }
        if !has_sample_promoter_step
            && raw_out_50 >= 25.0
            && dn_ref > 0.0
            && ((pooled_out >= 0.45 * dn_ref && up_50_250 >= 0.45 * dn_ref)
                || (up_50_250 >= 0.50 * dn_ref && pooled_out >= 0.20 * dn_ref))
        {
            return false;
        }
        // Rule B1-TSS: strict FASTA repeat shadow immediately upstream of rebound TSS
        if pooled_out < 0.35 * pooled_in {
            let (rep_s, rep_e) = if is_left_outside {
                (pos.saturating_sub(90).max(prev_anchor), pos)
            } else {
                (pos, pos.saturating_add(90).min(next_anchor))
            };
            if has_strict_repeat_shadow(fasta, chrom_id, rep_s, rep_e) {
                let (reb_lo, reb_hi) = if is_left_outside {
                    (
                        pos.saturating_sub(500).max(prev_anchor),
                        pos.saturating_sub(100).max(prev_anchor),
                    )
                } else {
                    (
                        pos.saturating_add(100).min(next_anchor),
                        pos.saturating_add(500).min(next_anchor),
                    )
                };
                let mut up_100_cov = 0.0_f32;
                let mut up_100_raw = 0.0_f32;
                if reb_hi.saturating_sub(reb_lo) >= 50 {
                    let mut ws = reb_lo;
                    while ws + 50 <= reb_hi {
                        let we = (ws + 100).min(reb_hi);
                        let mut wc = 0.0_f32;
                        let mut rc_sum = 0.0_f32;
                        for (s, sl) in sense_slices.iter().enumerate() {
                            let m = rle_mean(sl, ws, we);
                            wc += eff_w[s] * m;
                            rc_sum += m;
                        }
                        if wc > up_100_cov {
                            up_100_cov = wc;
                            up_100_raw = rc_sum;
                        }
                        if we == reb_hi {
                            break;
                        }
                        ws = ws.saturating_add(50);
                    }
                }
                if up_100_raw >= 10.0 && up_100_cov >= 0.70 * pooled_in {
                    return false;
                }
            }
        }
    }

    // Protect continuous unspliced lncRNA bodies from internal TES cuts at:
    //  (B1) strict FASTA microsatellite/homopolymer/N mappability shadows within 90 bp downstream
    //       (e.g. NEAT1_2 `(TA)_35` repeat at chr11:65437184..65437253) with deep drop (<35%),
    //       no strong canonical PAS, no nascent TTZ, and >=70% rebound within +100..+500 bp;
    //  (B2) narrow continuous non-zero dips (<35% local 50-bp notch, >=15x raw, zero >=10-bp gaps)
    //       where coverage surges >=105% of upstream (>=50x raw) within +100..+500 bp without a
    //       kept downstream TSS promoter (e.g. MALAT1:65502393 1,582x -> 22x -> 2,738x).
    if !is_tss
        && is_unspliced_at_cut
        && !(has_nascent_locus && local_ttz_drop >= 0.55)
        && pooled_in > 0.0
        && pooled_out < 0.35 * pooled_in
    {
        let (reb_lo, reb_hi) = if !is_left_outside {
            (
                pos.saturating_add(100).min(next_anchor),
                pos.saturating_add(500).min(next_anchor),
            )
        } else {
            (
                pos.saturating_sub(500).max(prev_anchor),
                pos.saturating_sub(100).max(prev_anchor),
            )
        };
        let mut reb_100_cov = 0.0_f32;
        let mut reb_100_raw = 0.0_f32;
        if reb_hi.saturating_sub(reb_lo) >= 50 {
            let mut ws = reb_lo;
            while ws + 50 <= reb_hi {
                let we = (ws + 100).min(reb_hi);
                let mut wc = 0.0_f32;
                let mut rc_sum = 0.0_f32;
                for (s, sl) in sense_slices.iter().enumerate() {
                    let m = rle_mean(sl, ws, we);
                    wc += eff_w[s] * m;
                    rc_sum += m;
                }
                if wc > reb_100_cov {
                    reb_100_cov = wc;
                    reb_100_raw = rc_sum;
                }
                if we == reb_hi {
                    break;
                }
                ws = ws.saturating_add(50);
            }
        }
        // Sub-case B1: strict FASTA repeat shadow + no strong PAS + >=70% rebound.
        // Intentionally not blocked by a paired fake BoundaryNet TSS on the rebound edge of the
        // same repeat (which Rule B1-TSS also suppresses).
        if !has_strong_pas && reb_100_raw >= 10.0 && reb_100_cov >= 0.70 * pooled_in {
            let (dip_s, dip_e) = if !is_left_outside {
                (pos, pos.saturating_add(90).min(next_anchor))
            } else {
                (pos.saturating_sub(90).max(prev_anchor), pos)
            };
            if has_strict_repeat_shadow(fasta, chrom_id, dip_s, dip_e) {
                return false;
            }
        }
        // Sub-case B2: narrow unbroken continuous dip (<35% notch, >=15x raw) + >=105% surge
        // without a surviving downstream TSS cut.
        if raw_out_50 >= 15.0 && reb_100_raw >= 50.0 && reb_100_cov >= 1.05 * pooled_in {
            let (tss_lo, tss_hi) = if !is_left_outside {
                (pos, pos.saturating_add(350).min(next_anchor))
            } else {
                (pos.saturating_sub(350).max(prev_anchor), pos)
            };
            let has_strong_dn_tss = match kept_tss_cuts {
                Some(kept) => kept.range(tss_lo..=tss_hi).next().is_some(),
                None => tss_peaks
                    .iter()
                    .any(|pk| pk.pos >= tss_lo && pk.pos <= tss_hi && pk.prob >= 0.55),
            };
            if !has_strong_dn_tss {
                let (chk_s, chk_e) = if !is_left_outside {
                    (pos, pos.saturating_add(250).min(next_anchor))
                } else {
                    (pos.saturating_sub(250).max(prev_anchor), pos)
                };
                let pooled_dip = build_pooled_cov(sense_slices, chk_s, chk_e);
                if !rle_has_zero_gap(&pooled_dip, chk_s, chk_e, 10) {
                    return false;
                }
            }
        }
    }

    let mut effective_allow_soft_drop = allow_soft_drop;
    let mut allow_gentle_step = (is_tss
        && allow_soft_drop
        && ((has_nascent_locus
            && prob >= 0.65
            && (has_local_nascent_tss_pause
                || read_end_support_sum_weighted(starts_5p, pos, 10, &eff_w) >= 3.0))
            || (prob >= 0.70
                && read_end_support_sum_weighted(starts_5p, pos, 10, &eff_w)
                    >= 4.0_f32.max(0.03 * pooled_in))))
        || major_unspliced_promoter_step;

    // 1-of-N per-sample sharp internal cleavage / initiation in heterogeneous multi-sample cohorts:
    // when one expressed sample (not a trace sample) shows a <= 15% drop/step at a high-confidence
    // BoundaryNet peak, allow the split even if other cohort tissues run straight through.
    if n_rna >= 6 && prob >= 0.65 && inside_anchor_dist > 60 {
        let max_in_cov = in_covs.iter().copied().fold(0.0f32, f32::max);
        let one_of_n_hit = (0..n_rna).any(|s| {
            if use_polya && polya_ctx.polya_weight[s] < 0.5 {
                return false;
            }
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            let in_c = in_covs[s];
            let out_c = out_covs[s];
            if in_c < (10.0 * rc.mu_bg).max(8.0) || in_c < 0.15 * max_in_cov || out_c > 0.15 * in_c
            {
                return false;
            }
            if is_tss {
                read_end_support_sum_weighted(&starts_5p[s..=s], pos, 10, &[1.0]) >= 4.0
            } else {
                let (d_s, d_e) = if is_left_outside {
                    (pos.saturating_sub(250).max(prev_anchor), pos)
                } else {
                    (pos, pos.saturating_add(250).min(next_anchor))
                };
                d_e.saturating_sub(d_s) < 20 || rle_mean(sense_slices[s], d_s, d_e) <= 0.25 * in_c
            }
        });
        if one_of_n_hit {
            return true;
        }
    }
    // Protect continuous high-depth unspliced lncRNA bodies (e.g. MALAT1 1,551x -> 1,002x = 65%
    // across its internal ATTAAA motif at chr11:65501850) from gentle <= 0.78 cleavage overrides
    // (`local_cleavage_override` and `sustained_apa_step`) when downstream coverage stays
    // continuous at >= 55% of upstream (50 bp) and >= 50% (50-250 bp) with >= 50x raw depth and
    // no nascent TTZ cleavage. Steeper (> 45%) drops and all spliced 3'-UTR APA remain untouched.
    let suppress_gentle_unspliced_override = if !is_tss
        && is_unspliced_at_cut
        && !(has_nascent_locus && local_ttz_drop >= 0.55)
        && pooled_in > 0.0
        && raw_out_50 >= 50.0
        && pooled_out >= 0.55 * pooled_in
    {
        let cont = eval_downstream_polya_continuation(
            pos,
            is_left_outside,
            prev_anchor,
            next_anchor,
            pooled_in,
            sense_slices,
            &eff_w,
            tss_peaks,
            starts_5p,
        );
        !cont.has_downstream_promoter_or_trough
            && (cont.out_50_250_len < 20 || cont.out_50_250_cov >= 0.50 * pooled_in)
    } else {
        false
    };
    let local_cleavage_override = !is_tss
        && ((has_nascent_locus && local_ttz_drop >= 0.55)
            || (!suppress_gentle_unspliced_override
                && has_strong_pas
                && prob >= 0.60
                && pooled_out <= 0.78 * pooled_in));
    if !is_tss && !local_cleavage_override && pooled_in > 0.0 {
        let cont = eval_downstream_polya_continuation(
            pos,
            is_left_outside,
            prev_anchor,
            next_anchor,
            pooled_in,
            sense_slices,
            &eff_w,
            tss_peaks,
            starts_5p,
        );
        let sharp_apa_override = prob >= 0.75
            && cont.out_50_len > 0
            && cont.out_50_cov <= 0.30 * pooled_in
            && (cont.out_50_250_len < 20 || cont.out_50_250_cov <= 0.45 * pooled_in);
        let sustained_apa_step = !suppress_gentle_unspliced_override
            && (has_nascent_locus || has_strong_pas)
            && prob >= 0.68
            && inside_anchor_dist > 60
            && cont.out_50_len >= 20
            && cont.out_50_cov <= 0.78 * pooled_in
            && (cont.out_50_250_len < 20 || cont.out_50_250_cov <= 0.78 * pooled_in)
            && (cont.out_250_len < 20 || cont.out_250_cov <= 0.78 * pooled_in);

        if !cont.has_downstream_promoter_or_trough {
            let micro_notch_recovers = (cont.out_50_250_len >= 20
                && cont.out_50_250_cov >= 0.50 * pooled_in)
                || (cont.out_250_len >= 20 && cont.out_250_cov >= 0.45 * pooled_in);
            if micro_notch_recovers && !sharp_apa_override && !sustained_apa_step {
                return false;
            }
            effective_allow_soft_drop = allow_soft_drop
                && ((cont.out_250_len > 0 && cont.out_250_cov <= 0.40 * pooled_in)
                    || sharp_apa_override
                    || sustained_apa_step);
            if sustained_apa_step {
                allow_gentle_step = true;
            }
        }
    } else if local_cleavage_override && prob >= 0.60 && inside_anchor_dist > 60 {
        allow_gentle_step = true;
    }

    let mut active_weight = 0.0f32;
    let mut drop_weight = 0.0f32;
    let mut active_samples = 0usize;

    for s in 0..n_rna {
        if is_unspliced_at_cut
            && polya_ctx.is_mixed_cohort
            && !use_polya
            && polya_ctx.is_polya_like[s]
        {
            continue;
        }
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        let in_cov = in_covs[s];
        let out_cov = out_covs[s];
        let active_floor = 2.0 * rc.mu_bg.max(0.5);
        if in_cov > active_floor {
            active_samples += 1;
            let trust = if use_polya {
                polya_ctx.polya_weight[s]
            } else {
                1.0
            };
            active_weight += trust;
            if out_cov <= 0.10 * in_cov
                || (effective_allow_soft_drop && out_cov <= 0.45 * in_cov)
                || (allow_gentle_step && out_cov <= 0.78 * in_cov)
                || (nascent_tss_pause_step_ok && out_cov <= 0.25 * in_cov)
            {
                drop_weight += trust;
            }
        }
    }

    if active_samples == 0 {
        return pooled_in <= 0.05 || pooled_out <= 0.10 * pooled_in;
    }

    let pooled_steep = pooled_out <= 0.10 * pooled_in
        || (effective_allow_soft_drop && pooled_out <= 0.45 * pooled_in)
        || (allow_gentle_step && pooled_out <= 0.78 * pooled_in)
        || (nascent_tss_pause_step_ok && pooled_out <= 0.25 * pooled_in);
    let majority_drop = drop_weight * 2.0 > active_weight;

    pooled_steep && majority_drop
}

fn build_pooled_cov(
    sense_slices: &[&[(u32, u32, f32)]],
    locus_start: u32,
    locus_end: u32,
) -> Vec<(u32, u32, f32)> {
    let mut raw: Vec<(u32, u32, f32)> = Vec::new();
    for slice in sense_slices {
        let idx = slice.partition_point(|seg| seg.1 <= locus_start);
        for &(s, e, d) in &slice[idx..] {
            if s >= locus_end {
                break;
            }
            let cs = s.max(locus_start);
            let ce = e.min(locus_end);
            if cs < ce && d > 0.0 {
                raw.push((cs, ce, d));
            }
        }
    }
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable_by_key(|&(s, e, _)| (s, e));
    let mut merged: Vec<(u32, u32, f32)> = Vec::with_capacity(raw.len());
    for (s, e, d) in raw {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                last.2 = last.2.max(d);
                continue;
            }
        }
        merged.push((s, e, d));
    }
    merged
}

const MAX_MAPPABILITY_DIP_BP: u32 = 50;
const MAX_PE_BRIDGED_DIP_BP: u32 = 150;
const MAX_REPEAT_DIP_BP: u32 = 120;
const MAPPABILITY_DIP_MIN_FLANK_COV: f32 = 5.0;
const MAPPABILITY_DIP_MIN_BALANCE: f32 = 0.25;
const MAPPABILITY_DIP_PEAK_VETO: f32 = 0.35;

/// Returns `true` iff `[s, e)` contains a strict mappability-breaking low-complexity repeat
/// (`>= 24 bp` window with `>= 50%` N, `>= 85%` single-base homopolymer, `>= 85%` 2-bp periodic
/// dinucleotide microsatellite e.g. `(TA)_n`/`(CA)_n`, or `>= 90%` 3-bp/4-bp simple tandem repeat).
/// Intentionally stricter than `is_low_complexity_repeat_gap` (excludes generic 2-base G+T /
/// purine-pyrimidine stretches so normal non-repeat exon sequence never triggers cut suppression).
fn has_strict_repeat_shadow(fasta: Option<&FastaStore>, chrom_id: usize, s: u32, e: u32) -> bool {
    let Some(fa) = fasta else {
        return false;
    };
    let len = e.saturating_sub(s) as usize;
    if !(20..=(MAX_REPEAT_DIP_BP as usize)).contains(&len) {
        return false;
    }
    let Some(seq) = fa.get_seq(chrom_id, s, e) else {
        return false;
    };
    if seq.len() < 20 {
        return false;
    }
    let check_strict = |w: &[u8]| -> bool {
        let n = w.len();
        if n < 20 {
            return false;
        }
        let mut counts = [0usize; 5];
        for &b in w {
            match b.to_ascii_uppercase() {
                b'A' => counts[0] += 1,
                b'C' => counts[1] += 1,
                b'G' => counts[2] += 1,
                b'T' => counts[3] += 1,
                _ => counts[4] += 1,
            }
        }
        if counts[4] * 2 >= n {
            return true;
        }
        let max1 = counts[0].max(counts[1]).max(counts[2]).max(counts[3]);
        if max1 * 20 >= n * 17 {
            return true;
        }
        let p2 = (2..n)
            .filter(|&i| w[i].eq_ignore_ascii_case(&w[i - 2]))
            .count();
        if p2 * 20 >= (n - 2) * 17 {
            return true;
        }
        for period in [3usize, 4usize] {
            if n >= period * 5 {
                let matches = (period..n)
                    .filter(|&i| w[i].eq_ignore_ascii_case(&w[i - period]))
                    .count();
                if matches * 10 >= (n - period) * 9 {
                    return true;
                }
            }
        }
        false
    };
    let win = 24usize.min(seq.len());
    let mut off = 0usize;
    while off + win <= seq.len() {
        if check_strict(&seq[off..off + win]) {
            return true;
        }
        off += 4;
    }
    seq.len() >= win && check_strict(&seq[seq.len() - win..])
}

/// Returns `true` iff `[gap_l, gap_r)` in the reference FASTA is (or contains within its
/// read-length unmappability shadow) a low-complexity homopolymer, dinucleotide/short tandem
/// microsatellite (e.g. `(AT)_n`, poly-C/pyrimidine run), or N-masked tract that short reads
/// cannot uniquely map across.
fn is_low_complexity_repeat_gap(
    fasta: Option<&FastaStore>,
    chrom_id: usize,
    gap_l: u32,
    gap_r: u32,
) -> bool {
    let Some(fa) = fasta else {
        return false;
    };
    let len = gap_r.saturating_sub(gap_l) as usize;
    if !(12..=(MAX_REPEAT_DIP_BP as usize)).contains(&len) {
        return false;
    }
    // Include up to 12 bp into gap edges to capture repeats starting right at the coverage dropoff.
    let fetch_l = gap_l.saturating_sub(12);
    let fetch_r = gap_r.saturating_add(12);
    let Some(seq) = fa.get_seq(chrom_id, fetch_l, fetch_r) else {
        return false;
    };
    if seq.len() < 12 {
        return false;
    }

    let check_window = |w: &[u8]| -> bool {
        let n = w.len();
        if n < 12 {
            return false;
        }
        let mut counts = [0usize; 5]; // A, C, G, T, N/other
        for &b in w {
            match b.to_ascii_uppercase() {
                b'A' => counts[0] += 1,
                b'C' => counts[1] += 1,
                b'G' => counts[2] += 1,
                b'T' => counts[3] += 1,
                _ => counts[4] += 1,
            }
        }
        // >= 50% N-masked
        if counts[4] * 2 >= n {
            return true;
        }
        // >= 75% single-base homopolymer / C-run / A-run
        let mut sorted = [counts[0], counts[1], counts[2], counts[3]];
        sorted.sort_unstable();
        if sorted[3] * 4 >= n * 3 {
            return true;
        }
        // >= 90% 2-base low-complexity tract on >= 28 bp window (e.g. (AT)_n or polypyrimidine C/T)
        if n >= 28 && (sorted[3] + sorted[2]) * 10 >= n * 9 {
            return true;
        }
        // >= 80% 2-bp periodic microsatellite (e.g. (AT)_n, (CA)_n, (GT)_n)
        if n >= 16 {
            let p2 = (2..n)
                .filter(|&i| w[i].eq_ignore_ascii_case(&w[i - 2]))
                .count();
            if p2 * 5 >= (n - 2) * 4 {
                return true;
            }
        }
        // >= 85% 3-bp or 4-bp simple tandem repeat
        for period in [3usize, 4usize] {
            if n >= period * 4 {
                let matches = (period..n)
                    .filter(|&i| w[i].eq_ignore_ascii_case(&w[i - period]))
                    .count();
                if matches * 20 >= (n - period) * 17 {
                    return true;
                }
            }
        }
        false
    };

    // Check core gap slice directly first
    let core_off = (gap_l - fetch_l) as usize;
    let core_end = (core_off + len).min(seq.len());
    if check_window(&seq[core_off..core_end]) {
        return true;
    }

    // Slide 24-bp (homopolymer/period-2/3/4) and 30-bp (2-base composition) windows across the
    // gap + edge shadow so a 30-60 bp microsatellite surrounded by 30-40 bp of read-length shadow
    // is still accurately identified.
    for win_len in [24usize, 30usize] {
        if seq.len() >= win_len {
            let mut pos = 0usize;
            while pos + win_len <= seq.len() {
                if check_window(&seq[pos..pos + win_len]) {
                    return true;
                }
                pos += 4;
            }
            if check_window(&seq[seq.len() - win_len..]) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` iff any coarse or refined peak `>= thresh` in `refined`/`coarse` lies in `[win_start, win_end]`.
fn has_specific_peak_in_window(
    bpreds: Option<&BoundaryStrandPreds>,
    sorted_refined: &[(u32, f32)],
    is_tss: bool,
    win_start: u32,
    win_end: u32,
    thresh: f32,
) -> bool {
    if win_start > win_end {
        return false;
    }
    let lo = sorted_refined.partition_point(|&(p, _)| p < win_start);
    if sorted_refined[lo..]
        .iter()
        .take_while(|&&(p, _)| p <= win_end)
        .any(|&(_, prob)| prob >= thresh)
    {
        return true;
    }
    let Some(bp) = bpreds else {
        return false;
    };
    let coarse = if is_tss {
        &bp.p_tss_coarse
    } else {
        &bp.p_tes_coarse
    };
    let bin_sz = bp.bin_size.max(1);
    if coarse.is_empty() || win_end < bp.start {
        return false;
    }
    let b_lo = (win_start.saturating_sub(bp.start) / bin_sz) as usize;
    let b_hi = (win_end.saturating_sub(bp.start) / bin_sz) as usize;
    if b_lo >= coarse.len() {
        return false;
    }
    let hi = b_hi.min(coarse.len() - 1);
    coarse[b_lo..=hi].iter().any(|&p| p >= thresh)
}

/// Returns `true` iff strand-ordered opposing cleavage + initiation peaks (`>= min_prob`)
/// straddle `[gap_l, gap_r)` within `pad` bp (upstream TES + downstream TSS on Plus;
/// upstream TSS + downstream TES on Minus).
#[allow(clippy::too_many_arguments)]
fn has_opposing_boundary_pair_across_gap(
    bpreds: Option<&BoundaryStrandPreds>,
    sorted_refined_tss: &[(u32, f32)],
    sorted_refined_tes: &[(u32, f32)],
    strand: Strand,
    gap_l: u32,
    gap_r: u32,
    pad: u32,
    min_prob: f32,
) -> bool {
    let l_lo = gap_l.saturating_sub(pad);
    let l_hi = gap_l.saturating_add(10).min(gap_r);
    let r_lo = gap_r.saturating_sub(10).max(gap_l);
    let r_hi = gap_r.saturating_add(pad);
    match strand {
        Strand::Minus => {
            has_specific_peak_in_window(bpreds, sorted_refined_tss, true, l_lo, l_hi, min_prob)
                && has_specific_peak_in_window(
                    bpreds,
                    sorted_refined_tes,
                    false,
                    r_lo,
                    r_hi,
                    min_prob,
                )
        }
        Strand::Plus | Strand::Unstranded => {
            has_specific_peak_in_window(bpreds, sorted_refined_tes, false, l_lo, l_hi, min_prob)
                && has_specific_peak_in_window(
                    bpreds,
                    sorted_refined_tss,
                    true,
                    r_lo,
                    r_hi,
                    min_prob,
                )
        }
    }
}

/// Returns `true` iff non-cliff biological cleavage evidence (canonical upstream `AATAAA`/`ATTAAA`
/// PAS at the upstream gap wall OR nascent TTZ cleavage `p_ttz_coarse >= 0.50` across the gap)
/// indicates a genuine transcript termination site rather than a short-read mappability/repeat dip.
fn has_biological_cleavage_at_gap(
    fasta: Option<&FastaStore>,
    chrom_id: usize,
    bpreds: Option<&BoundaryStrandPreds>,
    strand: Strand,
    gap_l: u32,
    gap_r: u32,
) -> bool {
    let tes_pos = match strand {
        Strand::Minus => gap_r,
        Strand::Plus | Strand::Unstranded => gap_l,
    };
    if has_strong_pas_at_tes(fasta, chrom_id, tes_pos, strand) {
        return true;
    }
    if let Some(bp) = bpreds {
        let bin_sz = bp.bin_size.max(1);
        if !bp.p_ttz_coarse.is_empty() && gap_r >= bp.start {
            let b_lo = (gap_l.saturating_sub(150).saturating_sub(bp.start) / bin_sz) as usize;
            let b_hi = ((gap_r.saturating_add(150).saturating_sub(bp.start) / bin_sz) as usize)
                .min(bp.p_ttz_coarse.len().saturating_sub(1));
            if b_lo <= b_hi && bp.p_ttz_coarse[b_lo..=b_hi].iter().any(|&p| p >= 0.50) {
                return true;
            }
        }
    }
    false
}

/// Sums proper-pair unspliced fragment coverage bridging `[gap_l, gap_r)` across stranded samples
/// (or all samples when `require_stranded == false`).
fn sum_frag_bridge_across_gap(
    frag_slices: &[&[(u32, u32, f32)]],
    gap_l: u32,
    gap_r: u32,
    calib: &CohortCalibration,
    require_stranded: bool,
) -> f32 {
    if gap_r <= gap_l || frag_slices.is_empty() {
        return 0.0;
    }
    let default_rc = RnaCalibration::default();
    let mut sum = 0.0_f32;
    for (si, slice) in frag_slices.iter().enumerate() {
        if slice.is_empty() {
            continue;
        }
        if require_stranded {
            let rc = calib.rna.get(si).unwrap_or(&default_rc);
            if rc.strand_mode == StrandMode::Unstranded {
                continue;
            }
        }
        sum += rle_mean(slice, gap_l, gap_r);
    }
    sum
}

/// Returns `true` iff any coarse or refined `BoundaryNet` TSS, TES, or split peak `>= thresh`
/// lies within `[win_start, win_end]`.
fn has_boundary_peak_in_window(
    bpreds: Option<&BoundaryStrandPreds>,
    sorted_refined_tss: &[(u32, f32)],
    sorted_refined_tes: &[(u32, f32)],
    win_start: u32,
    win_end: u32,
    thresh: f32,
) -> bool {
    let slice_has_peak = |pts: &[(u32, f32)]| -> bool {
        let lo = pts.partition_point(|&(p, _)| p < win_start);
        pts[lo..]
            .iter()
            .take_while(|&&(p, _)| p <= win_end)
            .any(|&(_, prob)| prob >= thresh)
    };
    if slice_has_peak(sorted_refined_tss) || slice_has_peak(sorted_refined_tes) {
        return true;
    }
    let Some(bp) = bpreds else {
        return false;
    };
    if bp
        .refined_split
        .iter()
        .any(|&(p, prob)| p >= win_start && p <= win_end && prob >= thresh)
    {
        return true;
    }
    let bin_sz = bp.bin_size.max(1);
    if win_end < bp.start {
        return false;
    }
    let b_lo = (win_start.saturating_sub(bp.start) / bin_sz) as usize;
    let b_hi = (win_end.saturating_sub(bp.start) / bin_sz) as usize;
    let check_coarse = |arr: &[f32]| -> bool {
        if b_lo >= arr.len() {
            return false;
        }
        let hi = b_hi.min(arr.len() - 1);
        arr[b_lo..=hi].iter().any(|&p| p >= thresh)
    };
    check_coarse(&bp.p_tss_coarse)
        || check_coarse(&bp.p_tes_coarse)
        || check_coarse(&bp.p_split_coarse)
}

/// Bridges mappability dips between adjacent substantial stranded coverage islands (`>= 200 bp`
/// each) when:
/// 1. Proper PE fragments bridge a `<= 150 bp` gap (`>= 2` fragments, balanced flanks, no opposing
///    TES+TSS pair); OR
/// 2. An ultra-narrow `1..=15 bp` gap sits between balanced flanks without a `±25 bp` peak (or
///    deep `>= 20x` balanced flanks without opposing TES+TSS); OR
/// 3. A `16..=50 bp` gap sits between `>= 5x` balanced flanks without a `±100 bp` peak; OR
/// 4. A `12..=120 bp` FASTA low-complexity / microsatellite repeat gap sits between balanced
///    flanks without opposing TES+TSS peaks.
fn bridge_mappability_dips(
    proj: &ProjectedStrandSignals,
    bpreds: Option<&BoundaryStrandPreds>,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    spans: &mut Vec<(u32, u32)>,
) {
    if spans.len() < 2 {
        return;
    }
    let default_rc = RnaCalibration::default();
    let frag_slices: Vec<&[(u32, u32, f32)]> =
        proj.frag_spans.iter().map(|v| v.as_slice()).collect();
    // Collect real spliced-out same-strand introns (cnt >= 2 and PSI = w / (w + ic) >= 0.50,
    // including exact strand-resolved XS-tagged junctions from unstranded samples while never
    // mistaking opposite-strand host introns for sense junctions) so aggressive PE / micro-gap /
    // repeat-dip bridging ONLY bridges predominantly unspliced spans and NEVER merges adjacent
    // spliced multi-exon genes across an intergenic gap.
    let has_any_stranded_rna = calib
        .rna
        .iter()
        .any(|r| r.strand_mode != StrandMode::Unstranded);
    let mut junc_agg: BTreeMap<(u32, u32), (u32, f32, f32)> = BTreeMap::new();
    for s in 0..proj.n_rna {
        let is_str = !has_any_stranded_rna
            || calib
                .rna
                .get(s)
                .map(|r| r.strand_mode)
                .unwrap_or(StrandMode::Unstranded)
                != StrandMode::Unstranded;
        for (jk, st) in &proj.juncs_per_sample[s] {
            if jk.donor < jk.acceptor && st.read_count > 0 && jk.strand == proj.strand {
                let e = junc_agg
                    .entry((jk.donor, jk.acceptor))
                    .or_insert((0, 0.0, 0.0));
                e.0 = e.0.saturating_add(st.read_count);
                e.1 += st.total_weight();
                if is_str {
                    e.2 += st.total_weight();
                }
            }
        }
    }
    let real_spliced_juncs: Vec<(u32, u32, f32)> = junc_agg
        .into_iter()
        .filter_map(|((d, a), (cnt, tot_w_all, tot_w_str))| {
            if cnt < 2 || tot_w_all <= 0.0 {
                return None;
            }
            let ilen = a - d;
            let (ic_s, ic_e) = if ilen >= 40 { (d + 10, a - 10) } else { (d, a) };
            let mut tot_ic_all = 0.0_f32;
            let mut tot_lf_all = 0.0_f32;
            let mut tot_rf_all = 0.0_f32;
            let mut tot_ic_str = 0.0_f32;
            let mut tot_lf_str = 0.0_f32;
            let mut tot_rf_str = 0.0_f32;
            for (s, scov) in proj.sense_covs.iter().enumerate().take(proj.n_rna) {
                let ic = rle_mean(scov, ic_s, ic_e);
                let lf = rle_mean(scov, d.saturating_sub(50), d);
                let rf = rle_mean(scov, a, a.saturating_add(50));
                tot_ic_all += ic;
                tot_lf_all += lf;
                tot_rf_all += rf;
                if !has_any_stranded_rna
                    || calib
                        .rna
                        .get(s)
                        .map(|r| r.strand_mode)
                        .unwrap_or(StrandMode::Unstranded)
                        != StrandMode::Unstranded
                {
                    tot_ic_str += ic;
                    tot_lf_str += lf;
                    tot_rf_str += rf;
                }
            }
            let flank_all = tot_lf_all.max(tot_rf_all);
            let psi_all = tot_w_all / (tot_w_all + tot_ic_all);
            let ok_all = psi_all >= 0.50 && (flank_all <= 0.0 || tot_w_all >= 0.05 * flank_all);

            let flank_str = tot_lf_str.max(tot_rf_str);
            let psi_str = if tot_w_str > 0.0 {
                tot_w_str / (tot_w_str + tot_ic_str)
            } else {
                0.0
            };
            let ok_str = has_any_stranded_rna
                && tot_w_str > 0.0
                && flank_str > 0.0
                && psi_str >= 0.50
                && tot_w_str >= 0.05 * flank_str;

            if ok_all || ok_str {
                let best_psi = match (ok_all, ok_str) {
                    (true, true) => psi_all.max(psi_str),
                    (true, false) => psi_all,
                    (false, true) => psi_str,
                    (false, false) => 0.0,
                };
                Some((d, a, best_psi))
            } else {
                None
            }
        })
        .collect();
    let mut prefix_max_a: Vec<u32> = Vec::with_capacity(real_spliced_juncs.len());
    let mut run_max_a = 0u32;
    for &(_, a, _) in &real_spliced_juncs {
        run_max_a = run_max_a.max(a);
        prefix_max_a.push(run_max_a);
    }
    // Check splice-boundary adjacency (within ±250 bp of [span_s, span_e]) with exact
    // prefix_max_a pruning (no truncation!) so terminal 3'-UTR exons whose incoming splice
    // intron terminates right at `a == span_s` (on +) or `d == span_e` (on -) are NEVER
    // mistaken for unspliced spans and extended into downstream genes!
    let span_is_predominantly_unspliced = |span_s: u32, span_e: u32| -> bool {
        if real_spliced_juncs.is_empty() {
            return true;
        }
        let lo = span_s.saturating_sub(250);
        let hi = span_e.saturating_add(250);
        let end_idx = real_spliced_juncs.partition_point(|&(d, _, _)| d <= hi);
        let mut ov_spans: Vec<(u32, u32)> = Vec::new();
        let mut max_psi = 0.0_f32;
        let mut i = end_idx;
        while i > 0 {
            i -= 1;
            if prefix_max_a[i] < lo {
                break;
            }
            let (d, a, psi) = real_spliced_juncs[i];
            if a >= lo && d <= hi {
                ov_spans.push((d, a));
                if psi > max_psi {
                    max_psi = psi;
                }
            }
        }
        if ov_spans.is_empty() {
            return true;
        }
        coalesce_spans(&mut ov_spans);
        let tot_bp: u32 = ov_spans.iter().map(|&(d, a)| a.saturating_sub(d)).sum();
        let span_len = span_e.saturating_sub(span_s).max(1);
        ov_spans.len() == 1
            && tot_bp < 400
            && (tot_bp as f32) < 0.05 * (span_len as f32)
            && max_psi < 0.75
    };
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
    for &(s, e) in spans.iter() {
        if let Some(last) = merged.last_mut() {
            let gap = s.saturating_sub(last.1);
            let left_len = last.1.saturating_sub(last.0);
            let right_len = e.saturating_sub(s);
            if (1..=MAX_PE_BRIDGED_DIP_BP).contains(&gap) && left_len >= 200 && right_len >= 200 {
                let gap_l = last.1;
                let gap_r = s;
                let both_unspliced = span_is_predominantly_unspliced(last.0, last.1)
                    && span_is_predominantly_unspliced(s, e);
                let has_balanced = |min_floor: f32, mu_mult: f32, min_bal: f32| -> bool {
                    (0..proj.n_rna).any(|si| {
                        let rc = calib.rna.get(si).unwrap_or(&default_rc);
                        if rc.strand_mode == StrandMode::Unstranded {
                            return false;
                        }
                        let min_cov = (mu_mult * rc.mu_bg).max(min_floor);
                        let lc = rle_mean(
                            &proj.sense_covs[si],
                            gap_l.saturating_sub(200).max(last.0),
                            gap_l,
                        );
                        let rc_cov = rle_mean(
                            &proj.sense_covs[si],
                            gap_r,
                            gap_r.saturating_add(200).min(e),
                        );
                        lc >= min_cov
                            && rc_cov >= min_cov
                            && lc.min(rc_cov) >= min_bal * lc.max(rc_cov)
                    })
                };

                let has_pooled_balanced = |min_floor: f32, mu_mult: f32, min_bal: f32| -> bool {
                    let mut sum_lc = 0.0_f32;
                    let mut sum_rc = 0.0_f32;
                    let mut sum_mu = 0.0_f32;
                    for (si, scov) in proj.sense_covs.iter().enumerate().take(proj.n_rna) {
                        let rc = calib.rna.get(si).unwrap_or(&default_rc);
                        if rc.strand_mode == StrandMode::Unstranded {
                            continue;
                        }
                        sum_mu += rc.mu_bg;
                        sum_lc += rle_mean(scov, gap_l.saturating_sub(200).max(last.0), gap_l);
                        sum_rc += rle_mean(scov, gap_r, gap_r.saturating_add(200).min(e));
                    }
                    let min_cov = (mu_mult * sum_mu).max(min_floor);
                    sum_lc >= min_cov
                        && sum_rc >= min_cov
                        && sum_lc.min(sum_rc) >= min_bal * sum_lc.max(sum_rc)
                };

                let frag_br = if both_unspliced {
                    sum_frag_bridge_across_gap(&frag_slices, gap_l, gap_r, calib, true)
                } else {
                    0.0
                };
                let bio_cleavage = if both_unspliced {
                    has_biological_cleavage_at_gap(
                        fasta,
                        proj.chrom_id,
                        bpreds,
                        proj.strand,
                        gap_l,
                        gap_r,
                    )
                } else {
                    false
                };
                let pe_bridged = both_unspliced
                    && frag_br >= 2.0
                    && !bio_cleavage
                    && !has_opposing_boundary_pair_across_gap(
                        bpreds,
                        &proj.sorted_refined_tss,
                        &proj.sorted_refined_tes,
                        proj.strand,
                        gap_l,
                        gap_r,
                        100,
                        0.65,
                    )
                    && has_balanced(2.0, 5.0, 0.20);

                let micro_gap_bridged = both_unspliced
                    && !pe_bridged
                    && gap <= 15
                    && ((!has_boundary_peak_in_window(
                        bpreds,
                        &proj.sorted_refined_tss,
                        &proj.sorted_refined_tes,
                        gap_l.saturating_sub(25),
                        gap_r.saturating_add(25),
                        MAPPABILITY_DIP_PEAK_VETO,
                    ) && (has_balanced(3.0, 10.0, MAPPABILITY_DIP_MIN_BALANCE)
                        || has_pooled_balanced(5.0, 10.0, 0.35)))
                        || (!bio_cleavage
                            && !has_opposing_boundary_pair_across_gap(
                                bpreds,
                                &proj.sorted_refined_tss,
                                &proj.sorted_refined_tes,
                                proj.strand,
                                gap_l,
                                gap_r,
                                35,
                                0.65,
                            )
                            && (has_balanced(5.0, 15.0, 0.30)
                                || has_pooled_balanced(8.0, 15.0, 0.40))));

                let std_dip_bridged = !pe_bridged
                    && !micro_gap_bridged
                    && gap <= MAX_MAPPABILITY_DIP_BP
                    && !has_boundary_peak_in_window(
                        bpreds,
                        &proj.sorted_refined_tss,
                        &proj.sorted_refined_tes,
                        gap_l.saturating_sub(100),
                        gap_r.saturating_add(100),
                        MAPPABILITY_DIP_PEAK_VETO,
                    )
                    && has_balanced(
                        MAPPABILITY_DIP_MIN_FLANK_COV,
                        10.0,
                        MAPPABILITY_DIP_MIN_BALANCE,
                    );

                let repeat_dip_bridged = both_unspliced
                    && !pe_bridged
                    && !micro_gap_bridged
                    && !std_dip_bridged
                    && gap <= MAX_REPEAT_DIP_BP
                    && !bio_cleavage
                    && is_low_complexity_repeat_gap(fasta, proj.chrom_id, gap_l, gap_r)
                    && (has_balanced(4.0, 10.0, MAPPABILITY_DIP_MIN_BALANCE)
                        || (frag_br >= 0.5 && has_balanced(2.5, 5.0, 0.20))
                        || (has_strict_repeat_shadow(fasta, proj.chrom_id, gap_l, gap_r)
                            && has_pooled_balanced(5.0, 10.0, 0.30)));

                if pe_bridged || micro_gap_bridged || std_dip_bridged || repeat_dip_bridged {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
        }
        merged.push((s, e));
    }
    *spans = merged;
}

/// Bridges internal zero-coverage mappability/repeat dips in `pooled_cov` (away from splice/guide
/// anchors) so continuous exon bodies are not shattered into disconnected graph islands.
#[allow(clippy::too_many_arguments)]
fn bridge_pooled_cov_mappability_dips(
    pooled_cov: &mut Vec<(u32, u32, f32)>,
    fixed_anchors: &BTreeSet<u32>,
    sense_slices: &[&[(u32, u32, f32)]],
    frag_slices: &[&[(u32, u32, f32)]],
    strand: Strand,
    is_unspliced_locus: bool,
    chrom_id: usize,
    fasta: Option<&FastaStore>,
    bpreds: Option<&BoundaryStrandPreds>,
    sorted_refined_tss: &[(u32, f32)],
    sorted_refined_tes: &[(u32, f32)],
    calib: &CohortCalibration,
) {
    if pooled_cov.len() < 2 {
        return;
    }
    let default_rc = RnaCalibration::default();
    let mut merged: Vec<(u32, u32, f32)> = Vec::with_capacity(pooled_cov.len());
    for &(s, e, d) in pooled_cov.iter() {
        if let Some(last) = merged.last_mut() {
            let gap = s.saturating_sub(last.1);
            if (1..=MAX_PE_BRIDGED_DIP_BP).contains(&gap)
                && !fixed_anchors.contains(&last.1)
                && !fixed_anchors.contains(&s)
            {
                let gap_l = last.1;
                let gap_r = s;
                let req_stranded = strand != Strand::Unstranded
                    && calib
                        .rna
                        .iter()
                        .any(|r| r.strand_mode != StrandMode::Unstranded);
                let has_balanced_stranded = |min_floor: f32, mu_mult: f32, min_bal: f32| -> bool {
                    sense_slices.iter().enumerate().any(|(si, slice)| {
                        let rc = calib.rna.get(si).unwrap_or(&default_rc);
                        if req_stranded && rc.strand_mode == StrandMode::Unstranded {
                            return false;
                        }
                        let min_cov = (mu_mult * rc.mu_bg).max(min_floor);
                        let lc = rle_mean(slice, gap_l.saturating_sub(100).max(last.0), gap_l);
                        let rc_cov = rle_mean(slice, gap_r, gap_r.saturating_add(100).min(e));
                        lc >= min_cov
                            && rc_cov >= min_cov
                            && lc.min(rc_cov) >= min_bal * lc.max(rc_cov)
                    })
                };
                // Preserve v1 standard <=50 bp mappability-dip bridging across all active samples
                // (including deep polyA unstranded libraries in mixed cohorts) when no boundary peak
                // is within ±50 bp, while keeping aggressive new bridges strictly stranded.
                let has_balanced_any = |min_floor: f32, mu_mult: f32, min_bal: f32| -> bool {
                    sense_slices.iter().enumerate().any(|(si, slice)| {
                        let rc = calib.rna.get(si).unwrap_or(&default_rc);
                        let min_cov = (mu_mult * rc.mu_bg).max(min_floor);
                        let lc = rle_mean(slice, gap_l.saturating_sub(100).max(last.0), gap_l);
                        let rc_cov = rle_mean(slice, gap_r, gap_r.saturating_add(100).min(e));
                        lc >= min_cov
                            && rc_cov >= min_cov
                            && lc.min(rc_cov) >= min_bal * lc.max(rc_cov)
                    })
                };

                let has_pooled_balanced_stranded =
                    |min_floor: f32, mu_mult: f32, min_bal: f32| -> bool {
                        let mut sum_lc = 0.0_f32;
                        let mut sum_rc = 0.0_f32;
                        let mut sum_mu = 0.0_f32;
                        for (si, slice) in sense_slices.iter().enumerate() {
                            let rc = calib.rna.get(si).unwrap_or(&default_rc);
                            if req_stranded && rc.strand_mode == StrandMode::Unstranded {
                                continue;
                            }
                            sum_mu += rc.mu_bg;
                            sum_lc += rle_mean(slice, gap_l.saturating_sub(200).max(last.0), gap_l);
                            sum_rc += rle_mean(slice, gap_r, gap_r.saturating_add(200).min(e));
                        }
                        let min_cov = (mu_mult * sum_mu).max(min_floor);
                        sum_lc >= min_cov
                            && sum_rc >= min_cov
                            && sum_lc.min(sum_rc) >= min_bal * sum_lc.max(sum_rc)
                    };

                let frag_br = if is_unspliced_locus {
                    sum_frag_bridge_across_gap(frag_slices, gap_l, gap_r, calib, req_stranded)
                } else {
                    0.0
                };
                let bio_cleavage = if is_unspliced_locus {
                    has_biological_cleavage_at_gap(fasta, chrom_id, bpreds, strand, gap_l, gap_r)
                } else {
                    false
                };
                let pe_bridged = is_unspliced_locus
                    && frag_br >= 2.0
                    && !bio_cleavage
                    && !has_opposing_boundary_pair_across_gap(
                        bpreds,
                        sorted_refined_tss,
                        sorted_refined_tes,
                        strand,
                        gap_l,
                        gap_r,
                        100,
                        0.65,
                    )
                    && has_balanced_stranded(2.0, 5.0, 0.20);

                let micro_gap_bridged = is_unspliced_locus
                    && !pe_bridged
                    && gap <= 15
                    && ((!has_boundary_peak_in_window(
                        bpreds,
                        sorted_refined_tss,
                        sorted_refined_tes,
                        gap_l.saturating_sub(25),
                        gap_r.saturating_add(25),
                        MAPPABILITY_DIP_PEAK_VETO,
                    ) && (has_balanced_stranded(3.0, 10.0, MAPPABILITY_DIP_MIN_BALANCE)
                        || has_pooled_balanced_stranded(5.0, 10.0, 0.35)))
                        || (!bio_cleavage
                            && !has_opposing_boundary_pair_across_gap(
                                bpreds,
                                sorted_refined_tss,
                                sorted_refined_tes,
                                strand,
                                gap_l,
                                gap_r,
                                35,
                                0.65,
                            )
                            && (has_balanced_stranded(5.0, 15.0, 0.30)
                                || has_pooled_balanced_stranded(8.0, 15.0, 0.40))));

                let std_dip_bridged = !pe_bridged
                    && !micro_gap_bridged
                    && gap <= MAX_MAPPABILITY_DIP_BP
                    && !has_boundary_peak_in_window(
                        bpreds,
                        sorted_refined_tss,
                        sorted_refined_tes,
                        gap_l.saturating_sub(50),
                        gap_r.saturating_add(50),
                        MAPPABILITY_DIP_PEAK_VETO,
                    )
                    && has_balanced_any(
                        MAPPABILITY_DIP_MIN_FLANK_COV,
                        10.0,
                        MAPPABILITY_DIP_MIN_BALANCE,
                    );

                let repeat_dip_bridged = is_unspliced_locus
                    && !pe_bridged
                    && !micro_gap_bridged
                    && !std_dip_bridged
                    && gap <= MAX_REPEAT_DIP_BP
                    && !bio_cleavage
                    && is_low_complexity_repeat_gap(fasta, chrom_id, gap_l, gap_r)
                    && (has_balanced_stranded(4.0, 10.0, MAPPABILITY_DIP_MIN_BALANCE)
                        || (frag_br >= 0.5 && has_balanced_stranded(2.5, 5.0, 0.20))
                        || (has_strict_repeat_shadow(fasta, chrom_id, gap_l, gap_r)
                            && has_pooled_balanced_stranded(5.0, 10.0, 0.30)));

                if pe_bridged || micro_gap_bridged || std_dip_bridged || repeat_dip_bridged {
                    last.1 = last.1.max(e);
                    last.2 = last.2.max(d);
                    continue;
                }
            }
        }
        merged.push((s, e, d));
    }
    *pooled_cov = merged;
}

/// At shallow sequencing depth (`low_depth_alpha >= 0.15`), bridges small zero-coverage
/// dropout holes (`1..=max_gap bp`, up to 250 bp) STRICTLY between an acceptor-started
/// low-coverage stub and a donor-ended low-coverage stub belonging to the same internal exon
/// (`<= 600 bp`), with no boundary/split peak in between. Zero-op at standard/deep depth.
fn bridge_low_depth_exon_gaps(
    proj: &ProjectedStrandSignals,
    bpreds: Option<&BoundaryStrandPreds>,
    split_pts: &[u32],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    spans: &mut Vec<(u32, u32)>,
) {
    let shallow_alpha = calib.low_depth_alpha();
    if shallow_alpha < 0.15 || spans.len() < 2 {
        return;
    }
    let max_gap = (250.0 * shallow_alpha).round() as u32;
    if max_gap == 0 {
        return;
    }

    // Collect validated canonical (or high-overhang) splice donors and acceptors in sorted order.
    let mut donors: Vec<u32> = Vec::new();
    let mut acceptors: Vec<u32> = Vec::new();
    for s in 0..proj.n_rna {
        for (jk, st) in &proj.juncs_per_sample[s] {
            if jk.donor >= jk.acceptor
                || st.read_count == 0
                || !strands_compatible(jk.strand, proj.strand)
            {
                continue;
            }
            let min_ov = st.max_left_overhang.min(st.max_right_overhang);
            if st.read_count == 1 && min_ov < 8 {
                continue;
            }
            let canon_ok = match fasta {
                Some(fa) => {
                    crate::graph::filters::splice_dinucleotide_logodds(
                        Some(fa),
                        proj.chrom_id,
                        jk.donor,
                        jk.acceptor,
                        proj.strand,
                    ) >= 0.5
                }
                None => true,
            };
            if canon_ok {
                donors.push(jk.donor);
                acceptors.push(jk.acceptor);
            }
        }
    }
    if donors.is_empty() || acceptors.is_empty() {
        return;
    }
    donors.sort_unstable();
    donors.dedup();
    acceptors.sort_unstable();
    acceptors.dedup();

    let has_in_range = |sorted: &[u32], lo: u32, hi: u32| -> bool {
        if lo >= hi {
            return false;
        }
        let idx = sorted.partition_point(|&x| x < lo);
        idx < sorted.len() && sorted[idx] < hi
    };
    let max_le = |sorted: &[u32], pos: u32| -> Option<u32> {
        let idx = sorted.partition_point(|&x| x <= pos);
        if idx > 0 {
            Some(sorted[idx - 1])
        } else {
            None
        }
    };
    let min_ge = |sorted: &[u32], pos: u32| -> Option<u32> {
        let idx = sorted.partition_point(|&x| x < pos);
        sorted.get(idx).copied()
    };

    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
    for &(s, e) in spans.iter() {
        if let Some(last) = merged.last_mut() {
            let gap_l = last.1;
            let gap_r = s;
            let gap = gap_r.saturating_sub(gap_l);
            if (1..=max_gap).contains(&gap) {
                let has_split = {
                    let idx = split_pts.partition_point(|&p| p < gap_l);
                    idx < split_pts.len() && split_pts[idx] <= gap_r
                };
                if !has_split
                    && !has_in_range(&donors, gap_l.saturating_sub(10), gap_r)
                    && !has_in_range(
                        &acceptors,
                        gap_l.saturating_add(1),
                        gap_r.saturating_add(10),
                    )
                {
                    if let (Some(acc_l), Some(don_r)) =
                        (max_le(&acceptors, gap_l), min_ge(&donors, gap_r))
                    {
                        // Both endpoints must belong to the same bounded internal exon (<= 600 bp)
                        // with acc_l inside left span and don_r inside right span.
                        if acc_l >= last.0
                            && don_r <= e
                            && don_r.saturating_sub(acc_l) <= 600
                            && !has_boundary_peak_in_window(
                                bpreds,
                                &proj.sorted_refined_tss,
                                &proj.sorted_refined_tes,
                                gap_l.saturating_sub(30),
                                gap_r.saturating_add(30),
                                0.40,
                            )
                        {
                            // Confirm low-depth coverage dropout (<= 4x flanking stubs)
                            let mut max_flank = 0.0_f32;
                            for cov_s in proj.sense_covs.iter().take(proj.n_rna) {
                                let lc =
                                    rle_mean(cov_s, gap_l.saturating_sub(100).max(last.0), gap_l);
                                let rc_cov =
                                    rle_mean(cov_s, gap_r, gap_r.saturating_add(100).min(e));
                                max_flank = max_flank.max(lc).max(rc_cov);
                            }
                            if max_flank > 0.0 && max_flank <= 4.0 {
                                last.1 = last.1.max(e);
                                continue;
                            }
                        }
                    }
                }
            }
        }
        merged.push((s, e));
    }
    *spans = merged;
}

/// Bridges low-depth internal-exon zero-coverage holes inside `pooled_cov` strictly between
/// a validated splice acceptor stub and a validated splice donor stub (`<= 600 bp` exon, `<= 4x`
/// flanking coverage, zero boundary peaks). Zero-op at standard/deep depth (`low_depth_alpha < 0.15`).
#[allow(clippy::too_many_arguments)]
fn bridge_pooled_cov_low_depth_exon_gaps(
    pooled_cov: &mut Vec<(u32, u32, f32)>,
    donor_set: &BTreeSet<u32>,
    acceptor_set: &BTreeSet<u32>,
    fixed_anchors: &BTreeSet<u32>,
    sense_slices: &[&[(u32, u32, f32)]],
    bpreds: Option<&BoundaryStrandPreds>,
    sorted_refined_tss: &[(u32, f32)],
    sorted_refined_tes: &[(u32, f32)],
    calib: &CohortCalibration,
) {
    let shallow_alpha = calib.low_depth_alpha();
    if shallow_alpha < 0.15
        || pooled_cov.len() < 2
        || donor_set.is_empty()
        || acceptor_set.is_empty()
    {
        return;
    }
    let max_gap = (250.0 * shallow_alpha).round() as u32;
    if max_gap == 0 {
        return;
    }

    let mut merged: Vec<(u32, u32, f32)> = Vec::with_capacity(pooled_cov.len());
    for &(s, e, d) in pooled_cov.iter() {
        if let Some(last) = merged.last_mut() {
            let gap_l = last.1;
            let gap_r = s;
            let gap = gap_r.saturating_sub(gap_l);
            if (1..=max_gap).contains(&gap)
                && !fixed_anchors.contains(&gap_l)
                && !fixed_anchors.contains(&gap_r)
                && fixed_anchors.range((gap_l + 1)..gap_r).next().is_none()
            {
                let acc_l_opt = acceptor_set.range(..=gap_l).next_back().copied();
                let don_r_opt = donor_set.range(gap_r..).next().copied();
                if let (Some(acc_l), Some(don_r)) = (acc_l_opt, don_r_opt) {
                    let no_donor_between = donor_set
                        .range(acc_l.saturating_add(1)..=gap_l)
                        .next()
                        .is_none();
                    let no_acc_between = acceptor_set.range(gap_r..don_r).next().is_none();
                    if acc_l >= last.0
                        && don_r <= e
                        && no_donor_between
                        && no_acc_between
                        && don_r.saturating_sub(acc_l) <= 600
                        && !has_boundary_peak_in_window(
                            bpreds,
                            sorted_refined_tss,
                            sorted_refined_tes,
                            gap_l.saturating_sub(30),
                            gap_r.saturating_add(30),
                            0.40,
                        )
                    {
                        let mut max_flank = 0.0_f32;
                        for slice in sense_slices {
                            let lc = rle_mean(slice, gap_l.saturating_sub(100).max(last.0), gap_l);
                            let rc_cov = rle_mean(slice, gap_r, gap_r.saturating_add(100).min(e));
                            max_flank = max_flank.max(lc).max(rc_cov);
                        }
                        if max_flank > 0.0 && max_flank <= 4.0 {
                            last.1 = last.1.max(e);
                            last.2 = last.2.max(d);
                            continue;
                        }
                    }
                }
            }
        }
        merged.push((s, e, d));
    }
    *pooled_cov = merged;
}

/// Returns `true` iff `[start, end)` contains a contiguous zero-coverage gap `>= min_gap_bp`.
fn rle_has_zero_gap(rle: &[(u32, u32, f32)], start: u32, end: u32, min_gap_bp: u32) -> bool {
    if end.saturating_sub(start) < min_gap_bp {
        return false;
    }
    let mut cur = start;
    let idx = rle.partition_point(|&(_, e, _)| e <= start);
    for &(s, e, d) in &rle[idx..] {
        if s >= end {
            break;
        }
        if d <= 0.0 {
            continue;
        }
        if s > cur && s - cur >= min_gap_bp {
            return true;
        }
        cur = cur.max(e);
        if cur >= end {
            return false;
        }
    }
    end.saturating_sub(cur) >= min_gap_bp
}

/// Returns `true` iff splice-bounded interval `[a, b)` is an overwhelmingly unspliced minor
/// cryptic exitron inside a deep (`>= 20x`) continuous exon body (`cohort_seg_mean >= 5-10x`
/// of BOTH this junction AND the maximum overlapping splice junction in `[a, b)`, zero gaps
/// `>= 10 bp`, and `>= 25%` flank ratio or strong PE bridging).
/// Never triggers on low-coverage normal multi-exon introns, opposite-strand exons in unstranded
/// samples of a mixed cohort, or minor exon-skipping junctions spanning dominant spliced introns.
#[allow(clippy::too_many_arguments)]
fn is_minor_cryptic_exitron_interval(
    a: u32,
    b: u32,
    strand: Strand,
    unique_introns: &[(u32, u32)],
    retained_set: &FastHashSet<(u32, u32)>,
    junc_cov_map: &FastHashMap<(u32, u32), Vec<f32>>,
    sense_slices: &[&[(u32, u32, f32)]],
    frag_slices: &[&[(u32, u32, f32)]],
    calib: &CohortCalibration,
) -> bool {
    let intron_len = b.saturating_sub(a);
    if intron_len == 0 || intron_len > 10_000 {
        return false;
    }
    let default_rc = RnaCalibration::default();
    let req_stranded = strand != Strand::Unstranded
        && calib
            .rna
            .iter()
            .any(|r| r.strand_mode != StrandMode::Unstranded);
    let sample_eligible = |s: usize| -> bool {
        !req_stranded
            || calib
                .rna
                .get(s)
                .map(|r| r.strand_mode)
                .unwrap_or(StrandMode::Unstranded)
                != StrandMode::Unstranded
    };
    let junc_vec = junc_cov_map.get(&(a, b));
    let mut total_junc_all = 0.0_f32;
    let mut total_junc_elig = 0.0_f32;
    if let Some(v) = junc_vec {
        for (s, &c) in v.iter().enumerate() {
            if c.is_finite() && c > 0.0 {
                total_junc_all += c;
                if sample_eligible(s) {
                    total_junc_elig += c;
                }
            }
        }
    }
    if total_junc_all <= 0.0 {
        return false;
    }
    let n_rna = sense_slices.len();
    let mut max_blocking_junc_elig = total_junc_elig;
    let mut max_blocking_junc_per_sample = vec![0.0_f32; n_rna];
    if let Some(v) = junc_vec {
        for (s, &c) in v.iter().enumerate() {
            if s < n_rna && c.is_finite() && c > 0.0 {
                max_blocking_junc_per_sample[s] = c;
            }
        }
    }
    // Check overlapping spliced-out constitutive introns (NOT already retained / predominantly
    // unspliced exitrons): if a minor exon-skipping junction spans a genuinely spliced-out intron
    // (intron_cov < 2 * junc), [a, b) is a multi-exon skipping event rather than an exitron body.
    for &(d2, a2) in unique_introns {
        if d2 >= b {
            break;
        }
        if a2 <= a || (d2 == a && a2 == b) || retained_set.contains(&(d2, a2)) {
            continue;
        }
        if let Some(v) = junc_cov_map.get(&(d2, a2)) {
            let mut tot_elig = 0.0_f32;
            for (s, &c) in v.iter().enumerate() {
                if c.is_finite() && c > 0.0 && sample_eligible(s) {
                    tot_elig += c;
                }
            }
            if tot_elig <= 0.0 {
                continue;
            }
            let cov2_elig: f32 = sense_slices
                .iter()
                .enumerate()
                .filter(|&(s, _)| sample_eligible(s))
                .map(|(_, sl)| rle_mean(sl, d2, a2))
                .sum();
            if cov2_elig < 2.0 * tot_elig {
                max_blocking_junc_elig = max_blocking_junc_elig.max(tot_elig);
                for (s, &c) in v.iter().enumerate() {
                    if s < n_rna && c.is_finite() && c > 0.0 {
                        max_blocking_junc_per_sample[s] = max_blocking_junc_per_sample[s].max(c);
                    }
                }
            }
        }
    }
    let min_junc_mult = if intron_len <= 3_000 { 5.0 } else { 10.0 };
    let cohort_seg_mean: f32 = sense_slices
        .iter()
        .enumerate()
        .filter(|&(s, _)| sample_eligible(s))
        .map(|(_, sl)| rle_mean(sl, a, b))
        .sum();
    if cohort_seg_mean < min_junc_mult * max_blocking_junc_elig {
        return false;
    }
    sense_slices.iter().enumerate().any(|(s, slice)| {
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        if req_stranded && rc.strand_mode == StrandMode::Unstranded {
            return false;
        }
        let seg_mean = rle_mean(slice, a, b);
        let lf = rle_mean(slice, a.saturating_sub(40), a);
        let rf = rle_mean(slice, b, b.saturating_add(40));
        let flank_min = lf.min(rf);
        let junc_s = max_blocking_junc_per_sample.get(s).copied().unwrap_or(0.0);
        if flank_min <= (2.0 * rc.mu_bg).max(1.0)
            || seg_mean < (10.0 * rc.mu_bg).max(20.0)
            || seg_mean < 0.15 * flank_min
            || seg_mean < min_junc_mult * junc_s
            || rle_has_zero_gap(slice, a, b, 10)
        {
            return false;
        }
        if seg_mean >= 0.25 * flank_min {
            return true;
        }
        if intron_len <= 3_000 {
            if let Some(fslice) = frag_slices.get(s) {
                if !fslice.is_empty() {
                    let fa = rle_mean(fslice, a.saturating_sub(10), a.saturating_add(10));
                    let fb = rle_mean(fslice, b.saturating_sub(10), b.saturating_add(10));
                    let fmin = 5.0 * junc_s.max(1.0);
                    if fa >= fmin && fb >= fmin {
                        return true;
                    }
                }
            }
        }
        false
    })
}

/// Returns `true` iff splice-bounded interval `[a, b)` is actually a constitutive exon body
/// traversed by a minor exitron (either already verified in `constitutive_exitrons` for an
/// unspliced domain, or v1.0 high uniform coverage `>= 55%` of flanks with `CV <= 0.60`).
#[allow(clippy::too_many_arguments)]
fn is_constitutive_exitron_interval(
    a: u32,
    b: u32,
    constitutive_exitrons: &FastHashSet<(u32, u32)>,
    junc_cov_map: &FastHashMap<(u32, u32), Vec<f32>>,
    sense_slices: &[&[(u32, u32, f32)]],
    calib: &CohortCalibration,
) -> bool {
    if constitutive_exitrons.contains(&(a, b)) {
        return true;
    }
    let default_rc = RnaCalibration::default();
    let total_junc: f32 = junc_cov_map
        .get(&(a, b))
        .map(|v| {
            v.iter()
                .copied()
                .filter(|x| x.is_finite() && *x > 0.0)
                .sum()
        })
        .unwrap_or(0.0);
    let intron_len = b.saturating_sub(a);
    sense_slices.iter().enumerate().any(|(s, slice)| {
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        let (seg_mean, seg_cv) = rle_mean_and_cv(slice, a, b);
        let lf = rle_mean(slice, a.saturating_sub(40), a);
        let rf = rle_mean(slice, b, b.saturating_add(40));
        let flank_min = lf.min(rf);
        if flank_min <= (2.0 * rc.mu_bg).max(1.0) {
            return false;
        }
        if seg_mean >= 0.55 * flank_min && seg_cv <= 0.60 {
            return true;
        }
        intron_len <= 2_500
            && seg_mean >= 0.50 * flank_min
            && seg_cv <= 1.0
            && seg_mean >= 50.0
            && seg_mean >= 20.0 * total_junc
    })
}

#[allow(clippy::too_many_arguments)]
type IntronBaselineMap = UnretainedBaselineMap;

#[allow(clippy::too_many_arguments)]
fn is_pure_intronic_gap(
    a: u32,
    b: u32,
    fl: CutpointFlags,
    fr: CutpointFlags,
    unique_introns: &[(u32, u32)],
    retained_set: &FastHashSet<(u32, u32)>,
    constitutive_exitrons: &FastHashSet<(u32, u32)>,
    unretained_baselines: &IntronBaselineMap,
    junc_cov_map: &FastHashMap<(u32, u32), Vec<f32>>,
    donor_max_cov: &FastHashMap<u32, Vec<f32>>,
    acceptor_max_cov: &FastHashMap<u32, Vec<f32>>,
    sense_slices: &[&[(u32, u32, f32)]],
    calib: &CohortCalibration,
) -> bool {
    let fl_is_splice = fl.is_acceptor || fl.is_donor;
    let fr_is_splice = fr.is_donor || fr.is_acceptor;
    let default_rc = RnaCalibration::default();
    let n_rna = sense_slices.len();

    let intron_hi = unique_introns.partition_point(|&(d, _)| d <= a);
    let mut containing_unretained: SmallVec<[(u32, u32); 4]> = SmallVec::new();
    let mut inside_any_intron = false;
    let mut inside_constitutive_exitron = false;
    for &(d, acc) in &unique_introns[..intron_hi] {
        if b <= acc {
            inside_any_intron = true;
            if constitutive_exitrons.contains(&(d, acc)) {
                inside_constitutive_exitron = true;
            }
            if !retained_set.contains(&(d, acc)) {
                containing_unretained.push((d, acc));
            }
        }
    }

    // Any covered sub-interval inside a verified constitutive exitron body (even bounded by an
    // internal TES/TSS cutpoint and the exitron's donor/acceptor) is constitutive exonic sequence,
    // never an intronic gap to delete.
    if inside_constitutive_exitron && containing_unretained.is_empty() {
        return false;
    }

    if containing_unretained.is_empty() {
        if !inside_any_intron {
            return false;
        }
        // 1. Always preserve internal cassette/constitutive exons [acceptor, donor)
        if fl.is_acceptor && fr.is_donor {
            return false;
        }
        // 2. Preserve alt-donor 5' tips (donor -> donor) & alt-acceptor 3' tips (acceptor -> acceptor)
        let tip_floor = (0.5 * (1.0 - 0.8 * calib.low_depth_alpha())).max(0.1);
        if (fl.is_donor && fr.is_donor) || (fl.is_acceptor && fr.is_acceptor) {
            let max_cov = (0..n_rna)
                .map(|s| rle_mean(sense_slices[s], a, b))
                .fold(0.0f32, f32::max);
            return max_cov <= tip_floor;
        }

        let left_is_end = fl.is_donor || fl.is_tes || fl.is_guide_end;
        let right_is_start = fr.is_acceptor || fr.is_tss || fr.is_guide_start;
        if (left_is_end && right_is_start)
            || (fl.is_cov_start && (fr.is_acceptor || fr.is_tss))
            || ((fl.is_donor || fl.is_tes) && fr.is_cov_end)
        {
            if fl.is_donor
                && fr.is_acceptor
                && b > a
                && is_constitutive_exitron_interval(
                    a,
                    b,
                    constitutive_exitrons,
                    junc_cov_map,
                    sense_slices,
                    calib,
                )
            {
                return false;
            }
            return true;
        }
        return false;
    }

    // Exact un-retained intron interval (d, acc) itself: pure intronic gap (unless constitutive exitron)
    if fl.is_donor
        && fr.is_acceptor
        && b > a
        && unique_introns.binary_search(&(a, b)).is_ok()
        && !retained_set.contains(&(a, b))
    {
        return !is_constitutive_exitron_interval(
            a,
            b,
            constitutive_exitrons,
            junc_cov_map,
            sense_slices,
            calib,
        );
    }

    // Both endpoints are splice anchors (exempt from cov_start/cov_end & distant-flank deletion):
    // - (acceptor -> donor) cassette/internal exon: NEVER a pure intronic gap
    // - (donor -> donor) alt-donor 5' tip / (acceptor -> acceptor) alt-acceptor 3' tip / (donor -> acceptor) non-intron:
    //   keep whenever expressed above local pre-mRNA/bg or outer spanning intron weight.
    let mut seg_covs: SmallVec<[f32; 16]> = SmallVec::with_capacity(n_rna);
    for slice in sense_slices {
        seg_covs.push(rle_mean(slice, a, b));
    }

    if fl_is_splice && fr_is_splice {
        if fl.is_acceptor && fr.is_donor {
            return false;
        }
        // Both endpoints already passed `filter_junctions`: preserve expressed alt-donor tips,
        // alt-acceptor tips, and cassette intervals without letting distant high-depth flanks kill them.
        let tip_floor = (0.5 * (1.0 - 0.8 * calib.low_depth_alpha())).max(0.1);
        let any_real = (0..n_rna).any(|s| {
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            seg_covs[s] > (2.0 * rc.mu_bg).max(tip_floor)
        });
        return !any_real;
    }

    // At least one endpoint is a splice anchor (e.g., cassette exon with cov_start/cov_end or BoundaryNet split):
    // never discard unconditionally on cov_start/cov_end or on distant downstream exon flanks.
    if fl_is_splice || fr_is_splice {
        let is_exonic_anchor = fl.is_acceptor || fr.is_donor;
        let cohort_seg_cov: f32 = seg_covs.iter().sum();
        let mut attached_exon_junc_total = 0.0f32;
        if fl.is_acceptor {
            if let Some(v) = acceptor_max_cov.get(&a) {
                attached_exon_junc_total = attached_exon_junc_total.max(v.iter().sum::<f32>());
            }
        }
        if fr.is_donor {
            if let Some(v) = donor_max_cov.get(&b) {
                attached_exon_junc_total = attached_exon_junc_total.max(v.iter().sum::<f32>());
            }
        }
        for &(d, acc) in &containing_unretained {
            let Some((mu_pre_vec, _flank_vec)) = unretained_baselines.get(&(d, acc)) else {
                continue;
            };
            let span_w = junc_cov_map.get(&(d, acc));
            let sw_total: f32 = span_w.map(|v| v.iter().sum()).unwrap_or(0.0);
            let cohort_strong_anchor_ok = is_exonic_anchor
                && attached_exon_junc_total >= 2.5
                && cohort_seg_cov > 1.5
                && (cohort_seg_cov > 0.05 * sw_total
                    || attached_exon_junc_total >= 0.25 * sw_total);
            let any_real = cohort_strong_anchor_ok
                || (0..n_rna).any(|s| {
                    let rc = calib.rna.get(s).unwrap_or(&default_rc);
                    let sw_s = span_w.and_then(|v| v.get(s).copied()).unwrap_or(0.0);
                    let mut attached_exon_junc_s = 0.0f32;
                    if fl.is_acceptor {
                        if let Some(v) = acceptor_max_cov.get(&a) {
                            attached_exon_junc_s =
                                attached_exon_junc_s.max(v.get(s).copied().unwrap_or(0.0));
                        }
                    }
                    if fr.is_donor {
                        if let Some(v) = donor_max_cov.get(&b) {
                            attached_exon_junc_s =
                                attached_exon_junc_s.max(v.get(s).copied().unwrap_or(0.0));
                        }
                    }

                    let std_ok = seg_covs[s] > (2.5 * mu_pre_vec[s]).max(0.5)
                        && seg_covs[s] > 2.0 * rc.mu_bg;
                    let weak_outer_ok = is_exonic_anchor
                        && sw_s <= 5.0
                        && seg_covs[s]
                            > (2.0 * rc.mu_bg)
                                .max(2.0 * (rc.pre_mrna_ratio * seg_covs[s].max(sw_s) + rc.mu_bg))
                                .max(0.5)
                        && seg_covs[s] > 2.0 * rc.mu_bg;
                    let strong_anchor_ok = is_exonic_anchor
                        && attached_exon_junc_s >= 2.0
                        && seg_covs[s] > (2.0 * rc.mu_bg).max(1.5)
                        && (seg_covs[s] > 0.05 * sw_s
                            || attached_exon_junc_s >= sw_s.max(2.0)
                            || (attached_exon_junc_s >= 5.0
                                && seg_covs[s] >= 0.65 * attached_exon_junc_s
                                && seg_covs[s] > 1.5 * mu_pre_vec[s]));
                    std_ok || weak_outer_ok || strong_anchor_ok
                });
            if !any_real {
                return true;
            }
        }
        return false;
    }

    // Neither endpoint is a splice anchor (cov_start..cov_end or BoundaryNet cuts inside an un-retained intron):
    // always evaluate coverage rather than discarding unconditionally.
    for &(d, acc) in &containing_unretained {
        let Some((mu_pre_vec, flank_vec)) = unretained_baselines.get(&(d, acc)) else {
            continue;
        };
        let span_w = junc_cov_map.get(&(d, acc));
        let mut any_exceeds = false;
        for s in 0..n_rna {
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            let sw_s = span_w.and_then(|v| v.get(s).copied()).unwrap_or(0.0);
            let thresh = (2.5 * mu_pre_vec[s]).max(0.5);
            let rel_ok = seg_covs[s] >= 0.05 * flank_vec[s] || seg_covs[s] >= 0.25 * sw_s;
            if seg_covs[s] > thresh && seg_covs[s] > 2.0 * rc.mu_bg && rel_ok {
                any_exceeds = true;
                break;
            }
        }
        if !any_exceeds {
            return true;
        }
    }

    false
}

#[allow(clippy::too_many_arguments)]
fn contiguous_crosses_unretained_safely(
    bpos: u32,
    cut_vec: &[(u32, CutpointFlags)],
    left_exon: &ExonNode,
    right_exon: &ExonNode,
    unique_introns: &[(u32, u32)],
    retained_set: &FastHashSet<(u32, u32)>,
    unretained_baselines: &IntronBaselineMap,
    sense_slices: &[&[(u32, u32, f32)]],
    calib: &CohortCalibration,
) -> bool {
    let intron_hi = unique_introns.partition_point(|&(d, _)| d <= bpos);
    let mut touching_unretained: SmallVec<[(u32, u32); 4]> = SmallVec::new();
    for &(d, acc) in &unique_introns[..intron_hi] {
        if bpos <= acc && !retained_set.contains(&(d, acc)) {
            touching_unretained.push((d, acc));
        }
    }

    if touching_unretained.is_empty() {
        return true;
    }

    let bcut_is_splice = cut_vec
        .binary_search_by_key(&bpos, |&(p, _)| p)
        .ok()
        .map(|idx| cut_vec[idx].1.is_donor || cut_vec[idx].1.is_acceptor)
        .unwrap_or(false);
    let left_start_is_acceptor = cut_vec
        .binary_search_by_key(&left_exon.start, |&(p, _)| p)
        .ok()
        .map(|idx| cut_vec[idx].1.is_acceptor)
        .unwrap_or(false);
    let right_end_is_donor = cut_vec
        .binary_search_by_key(&right_exon.end, |&(p, _)| p)
        .ok()
        .map(|idx| cut_vec[idx].1.is_donor)
        .unwrap_or(false);

    let default_rc = RnaCalibration::default();
    let n_rna = sense_slices.len();

    for &(d, acc) in &touching_unretained {
        let Some((mu_pre_vec, _flank_vec)) = unretained_baselines.get(&(d, acc)) else {
            continue;
        };
        let is_strictly_interior = d < bpos && bpos < acc;
        let is_alt_splice_tip =
            (bpos == acc && left_start_is_acceptor) || (bpos == d && right_end_is_donor);
        let mut any_exceeds = false;
        for s in 0..n_rna {
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            let left_cov = left_exon.cov_per_sample[s];
            let right_cov = right_exon.cov_per_sample[s];
            // Measure coverage on the intronic side of bpos so high exonic depth never smears across bpos
            let cross_cov = if bpos == d {
                rle_mean(
                    sense_slices[s],
                    bpos,
                    bpos.saturating_add(4).min(right_exon.end),
                )
                .min(right_cov)
            } else if bpos == acc {
                rle_mean(
                    sense_slices[s],
                    bpos.saturating_sub(4).max(left_exon.start),
                    bpos,
                )
                .min(left_cov)
            } else {
                rle_mean(
                    sense_slices[s],
                    bpos.saturating_sub(2),
                    bpos.saturating_add(2),
                )
                .min(left_cov)
                .min(right_cov)
            };

            let local_min = left_cov.min(right_cov);
            let local_max = left_cov.max(right_cov);
            let local_mu_pre = rc.pre_mrna_ratio * local_max + rc.mu_bg;

            // Compute continuity threshold from the adjacent segments rather than distant outer flanks
            // when bpos lies strictly inside an outer skipping intron at an internal splice cut
            // or inside an internal acceptor..donor cassette exon,
            // and compare alt-splice exon tips directly against the tip coverage rather than a deep constitutive neighbor.
            let thresh = if is_alt_splice_tip {
                let tip_cov = if bpos == acc { left_cov } else { right_cov };
                (0.15 * tip_cov).max(2.0 * rc.mu_bg).max(0.5)
            } else if is_strictly_interior {
                if bcut_is_splice {
                    (0.20 * local_min)
                        .max(2.5 * local_mu_pre)
                        .max(2.0 * rc.mu_bg)
                } else {
                    (0.20 * local_min)
                        .max(2.5 * mu_pre_vec[s])
                        .max(2.0 * rc.mu_bg)
                }
            } else {
                (0.20 * local_min)
                    .max(0.05 * local_max)
                    .max(2.5 * local_mu_pre)
                    .max(2.0 * rc.mu_bg)
            };

            if cross_cov >= thresh && cross_cov > 2.0 * rc.mu_bg {
                any_exceeds = true;
                break;
            }
        }
        if !any_exceeds {
            return false;
        }
    }

    true
}

fn extract_boundary_peaks(
    boundary_preds: Option<&BoundaryStrandPreds>,
    sorted_refined_tss: &[(u32, f32)],
    sorted_refined_tes: &[(u32, f32)],
    locus_start: u32,
    locus_end: u32,
    starts_5p: &[Vec<(u32, f32)>],
    ends_3p: &[Vec<(u32, f32)>],
) -> (Vec<BoundaryPeak>, Vec<BoundaryPeak>) {
    let Some(bp) = boundary_preds else {
        return (Vec::new(), Vec::new());
    };
    let tss = extract_one_boundary_peaks(
        bp.start,
        bp.bin_size.max(1),
        &bp.p_tss_coarse,
        sorted_refined_tss,
        locus_start,
        locus_end,
        starts_5p,
    );
    let tes = extract_one_boundary_peaks(
        bp.start,
        bp.bin_size.max(1),
        &bp.p_tes_coarse,
        sorted_refined_tes,
        locus_start,
        locus_end,
        ends_3p,
    );
    (tss, tes)
}

fn extract_one_boundary_peaks(
    pred_start: u32,
    bin_size: u32,
    coarse: &[f32],
    sorted_refined: &[(u32, f32)],
    locus_start: u32,
    locus_end: u32,
    read_ends: &[Vec<(u32, f32)>],
) -> Vec<BoundaryPeak> {
    let mut peaks: Vec<BoundaryPeak> = Vec::new();

    // 1. Slice 1-bp refined peaks inside [locus_start, locus_end] in O(log P)
    let r_lo = sorted_refined.partition_point(|&(pos, _)| pos < locus_start);
    let r_hi = sorted_refined.partition_point(|&(pos, _)| pos <= locus_end);
    let local_slice = &sorted_refined[r_lo..r_hi];

    // Linear window check within +-25 bp using sorted order (early break!)
    for (i, &(pos, p)) in local_slice.iter().enumerate() {
        if p < BOUNDARY_PEAK_THRESHOLD {
            continue;
        }
        let mut is_local_max = true;
        // Scan left within 25 bp
        let mut j = i;
        while j > 0 {
            j -= 1;
            let (op, op_p) = local_slice[j];
            if pos - op > 25 {
                break;
            }
            if op_p >= BOUNDARY_PEAK_THRESHOLD && op_p >= p {
                is_local_max = false;
                break;
            }
        }
        // Scan right within 25 bp
        if is_local_max {
            for &(op, op_p) in &local_slice[i + 1..] {
                if op - pos > 25 {
                    break;
                }
                if op_p >= BOUNDARY_PEAK_THRESHOLD && op_p > p {
                    is_local_max = false;
                    break;
                }
            }
        }
        if is_local_max {
            peaks.push(BoundaryPeak { pos, prob: p });
        }
    }

    // 2. Scan coarse bins for local maxima not already covered by a refined peak
    if !coarse.is_empty() {
        let start_bin = locus_start.saturating_sub(pred_start) / bin_size;
        let end_bin = locus_end.saturating_sub(pred_start) / bin_size;
        let hi = (end_bin as usize).min(coarse.len().saturating_sub(1));
        let lo = (start_bin as usize).min(hi);

        for i in lo..=hi {
            let p = coarse[i];
            if p < BOUNDARY_PEAK_THRESHOLD {
                continue;
            }
            let left_ok = i == 0 || p >= coarse[i - 1];
            let right_ok = i + 1 >= coarse.len() || p > coarse[i + 1];
            if !(left_ok && right_ok) {
                continue;
            }
            let bin_s = pred_start + (i as u32) * bin_size;
            let bin_e = bin_s + bin_size;

            let pk_idx = peaks.partition_point(|pk| pk.pos < bin_s.saturating_sub(20));
            if let Some(existing) = peaks[pk_idx..]
                .iter_mut()
                .take_while(|pk| pk.pos <= bin_e + 20)
                .next()
            {
                existing.prob = existing.prob.max(p);
                continue;
            }

            let snapped = find_read_end_mode(read_ends, bin_s, bin_e)
                .unwrap_or_else(|| bin_s + bin_size / 2)
                .clamp(locus_start, locus_end);
            peaks.push(BoundaryPeak {
                pos: snapped,
                prob: p,
            });
            peaks.sort_by_key(|pk| pk.pos);
        }
    }

    peaks
}

fn find_read_end_mode(read_ends: &[Vec<(u32, f32)>], start: u32, end: u32) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    let mut agg: BTreeMap<u32, f32> = BTreeMap::new();
    for ends in read_ends {
        let idx = ends.partition_point(|&(p, _)| p < start);
        for &(p, cnt) in &ends[idx..] {
            if p >= end {
                break;
            }
            *agg.entry(p).or_insert(0.0) += cnt;
        }
    }
    for (p, cnt) in agg {
        match best {
            Some((_, bc)) if cnt <= bc => {}
            _ => best = Some((p, cnt)),
        }
    }
    best.map(|(p, _)| p)
}

fn eval_boundary_prob(
    boundary_preds: Option<&BoundaryStrandPreds>,
    sorted_refined_tss: &[(u32, f32)],
    sorted_refined_tes: &[(u32, f32)],
    is_tss: bool,
    pos: u32,
    default_prob: f32,
) -> f32 {
    let Some(bp) = boundary_preds else {
        return default_prob;
    };
    let refined = if is_tss {
        sorted_refined_tss
    } else {
        sorted_refined_tes
    };
    let mut max_p = 0.0f32;
    let idx = refined.partition_point(|&(p, _)| p < pos.saturating_sub(15));
    for &(rp, prob) in &refined[idx..] {
        if rp > pos.saturating_add(15) {
            break;
        }
        max_p = max_p.max(prob);
    }
    if max_p > 0.0 {
        return max_p.clamp(0.0, 1.0);
    }

    let coarse = if is_tss {
        &bp.p_tss_coarse
    } else {
        &bp.p_tes_coarse
    };
    if coarse.is_empty() || bp.bin_size == 0 || pos < bp.start {
        return default_prob;
    }
    let bin = ((pos - bp.start) / bp.bin_size) as usize;
    let b_lo = bin.saturating_sub(1);
    let b_hi = (bin + 1).min(coarse.len().saturating_sub(1));
    if b_lo > b_hi {
        return default_prob;
    }
    let mut c_max = 0.0f32;
    for &v in &coarse[b_lo..=b_hi] {
        c_max = c_max.max(v);
    }
    c_max.clamp(0.0, 1.0)
}

fn read_end_support_sum_weighted(
    read_ends: &[Vec<(u32, f32)>],
    pos: u32,
    tol: u32,
    weights: &[f32],
) -> f32 {
    let lo = pos.saturating_sub(tol);
    let hi = pos.saturating_add(tol);
    let mut total = 0.0f32;
    for (s, ends) in read_ends.iter().enumerate() {
        let w = weights.get(s).copied().unwrap_or(1.0);
        if w <= 0.0 {
            continue;
        }
        let idx = ends.partition_point(|&(p, _)| p < lo);
        for &(p, cnt) in &ends[idx..] {
            if p > hi {
                break;
            }
            total += w * cnt;
        }
    }
    total
}

fn resolve_raw_junc_strand(
    rk: &crate::types::RawJunctionKey,
    st: &JunctionStats,
    mode: StrandMode,
) -> Strand {
    if mode == StrandMode::Unstranded {
        return rk.xs_strand.unwrap_or(Strand::Unstranded);
    }
    let mut plus_wt = 0.0f32;
    let mut minus_wt = 0.0f32;
    for (idx, &wt) in st.orient_counts.iter().enumerate() {
        if wt > 0.0 {
            match crate::types::RawOrient::from_index(idx)
                .unwrap()
                .resolve_strand(mode)
            {
                Strand::Plus => plus_wt += wt,
                Strand::Minus => minus_wt += wt,
                Strand::Unstranded => {}
            }
        }
    }
    if plus_wt > minus_wt {
        Strand::Plus
    } else if minus_wt > plus_wt {
        Strand::Minus
    } else {
        rk.xs_strand.unwrap_or(Strand::Unstranded)
    }
}

#[inline]
fn has_strong_pas_at_tes(
    fasta: Option<&FastaStore>,
    chrom_id: usize,
    tes_pos: u32,
    strand: Strand,
) -> bool {
    let Some(fa) = fasta else {
        return false;
    };
    let lo = match strand {
        Strand::Plus => crate::score::features::fasta_polya_logodds(
            fa,
            chrom_id,
            tes_pos.saturating_sub(50),
            tes_pos,
            Strand::Plus,
        ),
        Strand::Minus => crate::score::features::fasta_polya_logodds(
            fa,
            chrom_id,
            tes_pos,
            tes_pos.saturating_add(50),
            Strand::Minus,
        ),
        Strand::Unstranded => 0.0,
    };
    lo >= 1.6
}

/// Computes the peak depth-normalized 10-bp nascent TSS pause signal over `[tss, tss + 150]`
/// (Plus/Unstranded) or `[tss - 150, tss]` (Minus) across ONLY `matched_tracks`
/// (exact parity with `training/real_data.py` `[tss, tss + 150]` pause window).
fn compute_local_nascent_tss_pause(
    tss_pos: u32,
    strand: Strand,
    matched_tracks: &[usize],
    nasc_10bp: &[Vec<(u32, f32)>],
    calib: &CohortCalibration,
) -> f32 {
    if matched_tracks.is_empty() {
        return 0.0;
    }
    let (win_s, win_e) = match strand {
        Strand::Minus => (tss_pos.saturating_sub(150), tss_pos),
        Strand::Plus | Strand::Unstranded => (tss_pos, tss_pos.saturating_add(150)),
    };
    if win_e <= win_s {
        return 0.0;
    }
    let b0 = (win_s / 10) * 10;
    let b1 = ((win_e.saturating_sub(1)) / 10) * 10;
    let n_bins = ((b1.saturating_sub(b0)) / 10 + 1) as usize;
    let mut mean_ns = vec![0.0_f32; n_bins];
    let k = matched_tracks.len() as f32;

    for &m in matched_tracks {
        if m >= nasc_10bp.len() {
            continue;
        }
        let norm_m = calib
            .nascent
            .get(m)
            .map(|c| c.active_uq_norm.max(1e-3))
            .unwrap_or(1.0);
        let bins = &nasc_10bp[m];
        let idx = bins.partition_point(|&(b, _)| b < b0);
        for &(b, v) in &bins[idx..] {
            if b > b1 {
                break;
            }
            if v > 0.0 {
                let slot = ((b - b0) / 10) as usize;
                if slot < n_bins {
                    mean_ns[slot] += (v / norm_m) / k;
                }
            }
        }
    }

    mean_ns.into_iter().fold(0.0_f32, f32::max)
}

#[allow(clippy::too_many_arguments)]
fn has_strong_local_nascent_tss_pause(
    tss_pos: u32,
    strand: Strand,
    eff_start: u32,
    eff_end: u32,
    matched_tracks: &[usize],
    nasc_10bp: &[Vec<(u32, f32)>],
    calib: &CohortCalibration,
) -> bool {
    if matched_tracks.is_empty() || strand == Strand::Unstranded {
        return false;
    }
    let pause_peak =
        compute_local_nascent_tss_pause(tss_pos, strand, matched_tracks, nasc_10bp, calib);
    let k = matched_tracks.len() as f32;
    let mean_nf_norm: f32 = matched_tracks
        .iter()
        .map(|&m| {
            calib
                .nascent
                .get(m)
                .map(|c| c.noise_floor / c.active_uq_norm.max(1e-3))
                .unwrap_or(0.01)
        })
        .sum::<f32>()
        / k;
    if pause_peak < (3.0 * mean_nf_norm).max(0.5) {
        return false;
    }
    let (up_s, up_e, body_s, body_e) = match strand {
        Strand::Minus => (
            tss_pos,
            tss_pos.saturating_add(300),
            tss_pos.saturating_sub(650).max(eff_start),
            tss_pos.saturating_sub(150).max(eff_start),
        ),
        Strand::Plus | Strand::Unstranded => (
            tss_pos.saturating_sub(300),
            tss_pos,
            tss_pos.saturating_add(150).min(eff_end),
            tss_pos.saturating_add(650).min(eff_end),
        ),
    };
    let mut up_sum = 0.0_f32;
    let mut body_sum = 0.0_f32;
    for &m in matched_tracks {
        if m >= nasc_10bp.len() {
            continue;
        }
        let norm_m = calib
            .nascent
            .get(m)
            .map(|c| c.active_uq_norm.max(1e-3))
            .unwrap_or(1.0);
        if up_e > up_s {
            up_sum += bins_10bp_mean(&nasc_10bp[m], up_s, up_e) / norm_m;
        }
        if body_e > body_s {
            body_sum += bins_10bp_mean(&nasc_10bp[m], body_s, body_e) / norm_m;
        }
    }
    let up_sig = up_sum / k;
    let body_sig = body_sum / k;
    pause_peak >= 2.0 * up_sig && pause_peak >= 1.5 * body_sig
}

/// Computes isoform/node-specific downstream nascent TTZ cleavage drop score in `[0.0, 1.0]`
/// at candidate TES position `tes_pos`, averaging strictly over `matched_tracks`.
#[allow(clippy::too_many_arguments)]
fn compute_local_nascent_ttz_drop(
    tes_pos: u32,
    strand: Strand,
    eff_start: u32,
    eff_end: u32,
    matched_tracks: &[usize],
    nasc_10bp: &[Vec<(u32, f32)>],
    boundary_preds: Option<&BoundaryStrandPreds>,
    nascent_tus: &[NascentTu],
    calib: &CohortCalibration,
) -> f32 {
    if matched_tracks.is_empty() || strand == Strand::Unstranded {
        return 0.0;
    }
    let is_internal_tes = match strand {
        Strand::Minus => tes_pos > eff_start.saturating_add(100),
        Strand::Plus | Strand::Unstranded => tes_pos.saturating_add(100) < eff_end,
    };
    let (up_s, up_e, dn_s, dn_e) = match strand {
        Strand::Minus => {
            let dn_lim = if is_internal_tes {
                tes_pos.saturating_sub(600).max(eff_start)
            } else {
                tes_pos.saturating_sub(1500)
            };
            (
                tes_pos,
                tes_pos.saturating_add(500).min(eff_end),
                dn_lim,
                tes_pos.saturating_sub(50).max(dn_lim),
            )
        }
        Strand::Plus | Strand::Unstranded => {
            let dn_lim = if is_internal_tes {
                tes_pos.saturating_add(600).min(eff_end)
            } else {
                tes_pos.saturating_add(1500)
            };
            (
                tes_pos.saturating_sub(500).max(eff_start),
                tes_pos,
                tes_pos.saturating_add(50).min(dn_lim),
                dn_lim,
            )
        }
    };
    if up_e <= up_s {
        return 0.0;
    }

    let k = matched_tracks.len() as f32;
    let mut up_sum = 0.0_f32;
    let mut dn_sum = 0.0_f32;
    let mut nf_sum = 0.0_f32;
    for &m in matched_tracks {
        if m >= nasc_10bp.len() {
            continue;
        }
        let nc = calib.nascent.get(m);
        let norm_m = nc.map(|c| c.active_uq_norm.max(1e-3)).unwrap_or(1.0);
        let nf_m = nc.map(|c| c.noise_floor).unwrap_or(0.01);
        up_sum += bins_10bp_mean(&nasc_10bp[m], up_s, up_e) / norm_m;
        if dn_e > dn_s {
            dn_sum += bins_10bp_mean(&nasc_10bp[m], dn_s, dn_e) / norm_m;
        }
        nf_sum += nf_m / norm_m;
    }

    let up_sig = up_sum / k;
    let dn_sig = dn_sum / k;
    let mean_nf_norm = nf_sum / k;

    if up_sig <= (2.0 * mean_nf_norm).max(1e-3) {
        return 0.0;
    }

    let raw_drop = ((up_sig - dn_sig) / (up_sig + 1e-4)).clamp(0.0, 1.0);

    // Corroborating local TTZ probability within 500 bp downstream (only when signal actually drops)
    let mut local_p_ttz = 0.0_f32;
    if let Some(bp) = boundary_preds {
        if !bp.p_ttz_coarse.is_empty() && bp.bin_size > 0 {
            let (ts, te) = match strand {
                Strand::Minus => (tes_pos.saturating_sub(500), tes_pos),
                Strand::Plus | Strand::Unstranded => (tes_pos, tes_pos.saturating_add(500)),
            };
            if te >= bp.start {
                let lo = (ts.saturating_sub(bp.start) / bp.bin_size) as usize;
                let hi = ((te.saturating_sub(bp.start) / bp.bin_size) as usize)
                    .min(bp.p_ttz_coarse.len().saturating_sub(1));
                if lo <= hi && lo < bp.p_ttz_coarse.len() {
                    for &p in &bp.p_ttz_coarse[lo..=hi] {
                        local_p_ttz = local_p_ttz.max(p);
                    }
                }
            }
        }
    }
    let has_local_tu_ttz = nascent_tus.iter().any(|tu| {
        strands_compatible(tu.strand, strand)
            && tu.ttz_end.is_some_and(|ttz| match strand {
                Strand::Minus => ttz <= tes_pos && tes_pos.saturating_sub(ttz) <= 500,
                Strand::Plus | Strand::Unstranded => {
                    ttz >= tes_pos && ttz.saturating_sub(tes_pos) <= 500
                }
            })
    });

    if dn_sig <= 0.60 * up_sig && (local_p_ttz >= 0.50 || has_local_tu_ttz) {
        raw_drop
            .max(local_p_ttz)
            .max(if has_local_tu_ttz { 0.65 } else { 0.0 })
            .clamp(0.0, 1.0)
    } else {
        raw_drop
    }
}

/// Identifies `Contiguous` boundaries inside deep tandem readthrough bridges (`50..=2000 bp`
/// low-coverage valley `<= 25%` of flanking exons with `min_20bp <= 15%`, not spanned by any
/// splice junction or guide exon, and supported by cleavage or downstream promoter initiation)
/// so tandem genes do not fuse through low-level readthrough RNA.
#[allow(clippy::too_many_arguments)]
fn detect_tandem_readthrough_contig_breaks(
    exons: &[ExonNode],
    strand: Strand,
    chrom_id: usize,
    eff_start: u32,
    eff_end: u32,
    has_nascent_locus: bool,
    matched_tracks: &[usize],
    nasc_10bp: &[Vec<(u32, f32)>],
    nascent_ttz_drop_per_node: &[f32],
    unique_introns: &[(u32, u32)],
    real_spliced_juncs: &[(u32, u32, f32, f32, f32)],
    local_guides: &[GuideTranscript],
    sense_slices: &[&[(u32, u32, f32)]],
    frag_slices: &[&[(u32, u32, f32)]],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) -> Vec<bool> {
    let n = exons.len();
    let mut broken = vec![false; n];
    if n < 3 || sense_slices.is_empty() {
        return broken;
    }

    let req_stranded_frags = strand != Strand::Unstranded
        && calib
            .rna
            .iter()
            .any(|r| r.strand_mode != StrandMode::Unstranded);
    let locus_len = eff_end.saturating_sub(eff_start).max(1);
    let is_unspliced_bridge_at =
        |b_start: u32, b_end: u32, flank_min: f32, str_flank_min: f32| -> bool {
            if real_spliced_juncs.is_empty() {
                return true;
            }
            let w_lo = b_start.saturating_sub(12_000);
            let w_hi = b_end.saturating_add(12_000);
            let min_w_all = 0.02 * flank_min;
            let min_w_str = if req_stranded_frags && str_flank_min > 0.0 {
                Some(0.02 * str_flank_min)
            } else {
                None
            };
            let mut local_spans: Vec<(u32, u32)> = Vec::new();
            let mut max_psi = 0.0_f32;
            for &(d, a, tot_w_all, tot_w_str, psi) in real_spliced_juncs {
                let weight_ok = tot_w_all >= min_w_all
                    || min_w_str.is_some_and(|ms| tot_w_str > 0.0 && tot_w_str >= ms);
                if d < w_hi && a > w_lo && weight_ok {
                    local_spans.push((d, a));
                    if psi > max_psi {
                        max_psi = psi;
                    }
                }
            }
            if local_spans.is_empty() {
                return true;
            }
            coalesce_spans(&mut local_spans);
            let tot_bp: u32 = local_spans.iter().map(|&(d, a)| a.saturating_sub(d)).sum();
            local_spans.len() == 1
                && tot_bp < 400
                && (tot_bp as f32) < 0.05 * (locus_len as f32)
                && max_psi < 0.75
        };

    let exon_tot: Vec<f32> = exons
        .iter()
        .map(|ex| ex.cov_per_sample.iter().copied().sum::<f32>().max(0.0))
        .collect();
    let exon_str_tot: Vec<f32> = exons
        .iter()
        .map(|ex| {
            ex.cov_per_sample
                .iter()
                .enumerate()
                .filter(|&(si, _)| {
                    !req_stranded_frags
                        || calib
                            .rna
                            .get(si)
                            .map(|r| r.strand_mode)
                            .unwrap_or(StrandMode::Unstranded)
                            != StrandMode::Unstranded
                })
                .map(|(_, &v)| v)
                .sum::<f32>()
                .max(0.0)
        })
        .collect();
    let pooled_mean = |a: u32, b: u32| -> f32 {
        if b <= a {
            return 0.0;
        }
        sense_slices.iter().map(|s| rle_mean(s, a, b)).sum()
    };
    let pooled_frag_mean = |a: u32, b: u32| -> f32 {
        if b <= a {
            return 0.0;
        }
        frag_slices
            .iter()
            .enumerate()
            .filter(|&(si, s)| {
                !s.is_empty()
                    && (!req_stranded_frags
                        || calib
                            .rna
                            .get(si)
                            .map(|r| r.strand_mode)
                            .unwrap_or(StrandMode::Unstranded)
                            != StrandMode::Unstranded)
            })
            .map(|(_, s)| rle_mean(s, a, b))
            .sum()
    };

    for u in 0..(n - 2) {
        if exon_tot[u] < 5.0 {
            continue;
        }
        // Scan contiguous runs u -> u+1 -> ... -> w (bridge nodes u+1..w)
        let mut w = u + 1;
        let mut bridge_end = exons[u].end;
        let bridge_start = exons[u].end;
        while w < n - 1 && exons[w].start == bridge_end {
            bridge_end = exons[w].end;
            let bridge_len = bridge_end.saturating_sub(bridge_start);
            if bridge_len > 2_000 {
                break;
            }
            let dn = w + 1;
            if exons[dn].start == bridge_end && bridge_len >= 50 && exon_tot[dn] >= 5.0 {
                let flank_min = exon_tot[u].min(exon_tot[dn]);
                let all_bridge_low = ((u + 1)..=w).all(|b| exon_tot[b] <= 0.25 * flank_min);
                if all_bridge_low {
                    let spanned_by_intron = unique_introns
                        .iter()
                        .any(|&(d, a)| d < bridge_end && a > bridge_start);
                    let spanned_by_guide = local_guides.iter().any(|g| {
                        g.exons
                            .iter()
                            .any(|&(es, ee)| es < bridge_start && ee > bridge_end)
                    });
                    if !spanned_by_intron && !spanned_by_guide {
                        // Compute minimum 20-bp trough depth inside the bridge
                        let mut min_20 = f32::INFINITY;
                        let mut min_20_pos = bridge_start;
                        let mut p = bridge_start;
                        while p + 20 <= bridge_end {
                            let v = pooled_mean(p, p + 20);
                            if v < min_20 {
                                min_20 = v;
                                min_20_pos = p + 10;
                            }
                            if p + 20 == bridge_end {
                                break;
                            }
                            p = (p + 20).min(bridge_end - 20);
                        }

                        let str_flank_min = exon_str_tot[u].min(exon_str_tot[dn]);
                        let is_unspliced_locus = is_unspliced_bridge_at(
                            bridge_start,
                            bridge_end,
                            flank_min,
                            str_flank_min,
                        );

                        // Spanning PE fragment veto on Contiguous bridge breaks ONLY for
                        // predominantly unspliced domains (spliced multi-exon loci retain exact
                        // v1.0 tandem readthrough break behavior so adjacent spliced genes never
                        // fuse).
                        let pe_veto = if is_unspliced_locus {
                            let f_mid = pooled_frag_mean(
                                min_20_pos.saturating_sub(10),
                                min_20_pos.saturating_add(10),
                            );
                            let f_flank_min = pooled_frag_mean(
                                bridge_start.saturating_sub(200).max(exons[u].start),
                                bridge_start,
                            )
                            .min(pooled_frag_mean(
                                bridge_end,
                                bridge_end.saturating_add(200).min(exons[dn].end),
                            ));
                            f_flank_min > 0.0 && f_mid >= 3.0 && f_mid >= 0.20 * f_flank_min
                        } else {
                            false
                        };

                        let max_trough_ratio = if is_unspliced_locus { 0.05 } else { 0.15 };
                        if !pe_veto && min_20 <= max_trough_ratio * flank_min {
                            let (tes_node, tss_node, tes_pos, tss_pos) = match strand {
                                Strand::Minus => (dn, u, exons[dn].start, exons[u].end),
                                Strand::Plus | Strand::Unstranded => {
                                    (u, dn, exons[u].end, exons[dn].start)
                                }
                            };
                            let deep_trough = min_20 <= 0.10 * flank_min;
                            let ttz_cleavage = has_nascent_locus
                                && nascent_ttz_drop_per_node
                                    .get(tes_node)
                                    .copied()
                                    .unwrap_or(0.0)
                                    >= if deep_trough { 0.35 } else { 0.45 };
                            let pas_cleavage =
                                has_strong_pas_at_tes(fasta, chrom_id, tes_pos, strand);
                            if is_unspliced_locus
                                && !ttz_cleavage
                                && !pas_cleavage
                                && bridge_len <= MAX_REPEAT_DIP_BP
                                && is_low_complexity_repeat_gap(
                                    fasta,
                                    chrom_id,
                                    bridge_start,
                                    bridge_end,
                                )
                            {
                                w += 1;
                                continue;
                            }
                            let has_cleavage = pas_cleavage
                                || exons[tes_node].p_tes >= if deep_trough { 0.30 } else { 0.40 }
                                || ttz_cleavage;
                            let has_promoter = exons[tss_node].p_tss >= 0.55
                                || (has_nascent_locus
                                    && exons[tss_node].p_tss >= 0.25
                                    && has_strong_local_nascent_tss_pause(
                                        tss_pos,
                                        strand,
                                        eff_start,
                                        eff_end,
                                        matched_tracks,
                                        nasc_10bp,
                                        calib,
                                    ));
                            let break_ok = if is_unspliced_locus {
                                (has_cleavage && has_promoter) || ttz_cleavage
                            } else {
                                has_cleavage || has_promoter
                            };
                            if break_ok {
                                for slot in broken.iter_mut().take(w + 1).skip(u) {
                                    *slot = true;
                                }
                                break;
                            }
                        }
                    }
                }
            }
            w += 1;
        }
    }

    broken
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn compute_locus_nascent_summary(
    has_nascent_locus: bool,
    locus_start: u32,
    locus_end: u32,
    strand: Strand,
    nasc_10bp: &[Vec<(u32, f32)>],
    nasc_1bp: &[Cow<'_, [(u32, f32)]>],
    nasc_rle: &[Cow<'_, [(u32, u32, f32)]>],
    matched_active_tracks: &[usize],
    boundary_preds: Option<&BoundaryStrandPreds>,
    nascent_tus: &[NascentTu],
    calib: &CohortCalibration,
) -> (f32, f32, Option<u32>, f32) {
    if !has_nascent_locus || locus_end <= locus_start || matched_active_tracks.is_empty() {
        return (0.0, 0.0, None, 0.0);
    }

    let (tss_pos, tes_pos) = match strand {
        Strand::Minus => (locus_end, locus_start),
        Strand::Plus | Strand::Unstranded => (locus_start, locus_end),
    };

    let mut rate_sum = 0.0f32;
    let mut body_sig_sum = 0.0f32;

    for &m in matched_active_tracks {
        if m >= nasc_10bp.len() {
            continue;
        }
        let norm_m = calib
            .nascent
            .get(m)
            .map(|c| c.active_uq_norm.max(1e-3))
            .unwrap_or(1.0);
        let raw_rate = bins_10bp_mean(&nasc_10bp[m], locus_start, locus_end);
        rate_sum += raw_rate / norm_m;

        let (body_s, body_e) = match strand {
            Strand::Minus => (locus_start, tss_pos.saturating_sub(150).max(locus_start)),
            Strand::Plus | Strand::Unstranded => {
                (tss_pos.saturating_add(150).min(locus_end), locus_end)
            }
        };
        if body_e > body_s {
            body_sig_sum += bins_10bp_mean(&nasc_10bp[m], body_s, body_e) / norm_m;
        } else {
            body_sig_sum += raw_rate / norm_m;
        }
    }

    let k = matched_active_tracks.len() as f32;
    let nascent_rate = rate_sum / k;
    let body_mean = body_sig_sum / k;
    let pause_peak =
        compute_local_nascent_tss_pause(tss_pos, strand, matched_active_tracks, nasc_10bp, calib);
    let pause_index = (pause_peak / (body_mean.max(0.05))).max(0.0);

    // Search strictly in [tss, tss + 150] (Plus/Unstranded) or [tss - 150, tss] (Minus)
    // matching `training/real_data.py` pause peak window.
    let (win_s, win_e) = match strand {
        Strand::Minus => (tss_pos.saturating_sub(150), tss_pos),
        Strand::Plus | Strand::Unstranded => (tss_pos, tss_pos.saturating_add(150)),
    };
    let mut peak_pos: Option<(u32, f32)> = None;
    let mut agg_1bp: BTreeMap<u32, f32> = BTreeMap::new();
    for &m in matched_active_tracks {
        if m >= nasc_1bp.len() {
            continue;
        }
        let norm_m = calib
            .nascent
            .get(m)
            .map(|c| c.active_uq_norm.max(1e-3))
            .unwrap_or(1.0);
        if m < nasc_1bp.len() && !nasc_1bp[m].is_empty() {
            let idx = nasc_1bp[m].partition_point(|&(p, _)| p < win_s);
            for &(p, v) in &nasc_1bp[m][idx..] {
                if p >= win_e {
                    break;
                }
                if v > 0.0 {
                    *agg_1bp.entry(p).or_insert(0.0) += (v / norm_m) / k;
                }
            }
        } else if m < nasc_rle.len() && !nasc_rle[m].is_empty() {
            let idx = nasc_rle[m].partition_point(|&(_, e, _)| e <= win_s);
            for &(s, e, v) in &nasc_rle[m][idx..] {
                if s >= win_e {
                    break;
                }
                if v > 0.0 {
                    let cs = s.max(win_s);
                    let ce = e.min(win_e);
                    let add = (v / norm_m) / k;
                    for p in cs..ce {
                        *agg_1bp.entry(p).or_insert(0.0) += add;
                    }
                }
            }
        }
    }
    if !agg_1bp.is_empty() {
        for (p, v) in agg_1bp {
            let better = match peak_pos {
                None => true,
                Some((bp, bv)) => {
                    v > bv || ((v - bv).abs() <= 1e-6 && p.abs_diff(tss_pos) < bp.abs_diff(tss_pos))
                }
            };
            if better {
                peak_pos = Some((p, v));
            }
        }
    } else {
        let mut agg_10bp: BTreeMap<u32, f32> = BTreeMap::new();
        for &m in matched_active_tracks {
            if m >= nasc_10bp.len() {
                continue;
            }
            let norm_m = calib
                .nascent
                .get(m)
                .map(|c| c.active_uq_norm.max(1e-3))
                .unwrap_or(1.0);
            let idx = nasc_10bp[m].partition_point(|&(p, _)| p < (win_s / 10) * 10);
            for &(b, v) in &nasc_10bp[m][idx..] {
                if b >= win_e {
                    break;
                }
                if v > 0.0 {
                    let mid = (b + 5).clamp(win_s, win_e.saturating_sub(1).max(win_s));
                    *agg_10bp.entry(mid).or_insert(0.0) += (v / norm_m) / k;
                }
            }
        }
        for (p, v) in agg_10bp {
            let better = match peak_pos {
                None => true,
                Some((bp, bv)) => {
                    v > bv || ((v - bv).abs() <= 1e-6 && p.abs_diff(tss_pos) < bp.abs_diff(tss_pos))
                }
            };
            if better {
                peak_pos = Some((p, v));
            }
        }
    }
    let tss_pause_dist = match peak_pos {
        Some((p, v)) if v > 0.0 => (p.abs_diff(tss_pos) as f32).min(150.0),
        _ => 0.0,
    };

    let mut ttz_end: Option<u32> = None;
    for ntu in nascent_tus {
        if strands_compatible(ntu.strand, strand) && ntu.end > locus_start && ntu.start < locus_end
        {
            if let Some(te) = ntu.ttz_end {
                let downstream_ok = match strand {
                    Strand::Minus => te <= tes_pos,
                    Strand::Plus | Strand::Unstranded => te >= tes_pos,
                };
                if downstream_ok {
                    ttz_end = Some(te);
                    break;
                }
            }
        }
    }
    if ttz_end.is_none() {
        if let Some(bp) = boundary_preds {
            if !bp.p_ttz_coarse.is_empty() && bp.bin_size > 0 {
                let (ttz_s, ttz_e) = match strand {
                    Strand::Minus => (tes_pos.saturating_sub(10_000), tes_pos),
                    Strand::Plus | Strand::Unstranded => (tes_pos, tes_pos.saturating_add(10_000)),
                };
                let b_lo = ttz_s.saturating_sub(bp.start) / bp.bin_size;
                let b_hi = ttz_e.saturating_sub(bp.start) / bp.bin_size;
                let lo = (b_lo as usize).min(bp.p_ttz_coarse.len().saturating_sub(1));
                let hi = (b_hi as usize).min(bp.p_ttz_coarse.len().saturating_sub(1));
                let mut best: Option<(u32, f32)> = None;
                for i in lo..=hi {
                    let p = bp.p_ttz_coarse[i];
                    if p >= 0.30 && best.map(|(_, bpv)| p > bpv).unwrap_or(true) {
                        let coord = match strand {
                            Strand::Minus => bp.start + (i as u32) * bp.bin_size,
                            Strand::Plus | Strand::Unstranded => {
                                bp.start + (i as u32 + 1) * bp.bin_size
                            }
                        };
                        best = Some((coord, p));
                    }
                }
                ttz_end = best.map(|(c, _)| c);
            }
        }
    }

    (nascent_rate, pause_index, ttz_end, tss_pause_dist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sketch::{RnaTileBuilder, SketchStore};
    use crate::types::{
        AlignedRead, BoundaryStrandPreds, ChromRegistry, CohortCalibration, EdgeKind, RawOrient,
        RnaCalibration, Strand, StrandMode,
    };

    fn test_read(
        chrom_id: usize,
        blocks: Vec<(u32, u32)>,
        introns: Vec<(u32, u32)>,
        left_ovh: Vec<u16>,
        right_ovh: Vec<u16>,
    ) -> AlignedRead {
        let start = blocks.first().map(|b| b.0).unwrap_or(0);
        let end = blocks.last().map(|b| b.1).unwrap_or(0);
        AlignedRead {
            chrom_id,
            start,
            end,
            blocks: blocks.into_iter().collect(),
            introns: introns.into_iter().collect(),
            left_overhangs: left_ovh.into_iter().collect(),
            right_overhangs: right_ovh.into_iter().collect(),
            raw_orient: RawOrient::R1Rev,
            is_paired: false,
            is_proper_pair: false,
            mate_chrom_id: None,
            mate_start: None,
            tlen: 0,
            mapq: 60,
            nh: 1,
            is_secondary: false,
            xs_strand: None,
            mismatches: 0,
            ..Default::default()
        }
    }

    fn test_calib(n_samples: usize) -> CohortCalibration {
        let mut calib = CohortCalibration::default();
        for _ in 0..n_samples {
            calib.rna.push(RnaCalibration {
                strand_mode: StrandMode::Rf,
                mu_bg: 0.05,
                alpha_bg: 0.2,
                ..Default::default()
            });
        }
        calib
    }

    #[test]
    fn cassette_exon_with_cov_start_end_inside_minor_skipping_intron_survives() {
        // Mirrors chr12 CONF.G1169: cassette exon [1371832, 1371977) with high-depth flanking
        // introns (1290012..1371832, 1371977..1408149) inside a weak 3-read skipping intron
        // (1290012..1408149), where internal exon boundaries also carry cov_start / cov_end tags.
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 1_500_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..80 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(1_289_852, 1_290_012), (1_371_832, 1_371_977)],
                    vec![(1_290_012, 1_371_832)],
                    vec![160],
                    vec![145],
                ),
                &mut store,
            )
            .unwrap();
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(1_371_832, 1_371_977), (1_408_149, 1_408_350)],
                    vec![(1_371_977, 1_408_149)],
                    vec![145],
                    vec![201],
                ),
                &mut store,
            )
            .unwrap();
        }
        // Extra unspliced exon-body reads so cov_start/cov_end sit directly on 1371832 / 1371977
        for _ in 0..40 {
            rna.ingest_read_streaming(
                &test_read(chr12, vec![(1_371_832, 1_371_977)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..3 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(1_289_900, 1_290_012), (1_408_149, 1_408_260)],
                    vec![(1_290_012, 1_408_149)],
                    vec![112],
                    vec![111],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let calib = test_calib(1);
        let tile = store.materialize_tile_group(chr12, &[0], &calib).unwrap();
        let g = build_splice_graph(
            &tile,
            chr12,
            1_289_852,
            1_408_350,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );

        assert!(
            g.exons
                .iter()
                .any(|e| e.start == 1_371_832 && e.end == 1_371_977),
            "expected cassette exon [1371832, 1371977), got {:?}",
            g.exons
        );
        let has_in = g.edges.iter().any(|e| {
            e.kind == EdgeKind::Splice
                && g.exons[e.from].end == 1_290_012
                && g.exons[e.to].start == 1_371_832
        });
        let has_out = g.edges.iter().any(|e| {
            e.kind == EdgeKind::Splice
                && g.exons[e.from].end == 1_371_977
                && g.exons[e.to].start == 1_408_149
        });
        assert!(
            has_in && has_out,
            "expected both cassette splice edges, edges={:?}",
            g.edges
        );

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        assert!(
            cands
                .iter()
                .any(|t| t.exons.len() == 3 && t.exons[1] == (1_371_832, 1_371_977)),
            "expected 3-exon cassette isoform in candidates, got {:?}",
            cands.iter().map(|t| &t.exons).collect::<Vec<_>>()
        );
    }

    #[test]
    fn alt_donor_tip_inside_minor_outer_intron_preserves_contiguous_and_dominant_donor() {
        // Mirrors chr12 CONF.G1088: alt-donor 5' exon tip [401651, 401684) inside minor outer
        // intron (395221, 405511) with 97 reads using donor (401684, 405511) and 2 reads using
        // upstream donor (395221, 405511).
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 500_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..97 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(401_500, 401_684), (405_511, 405_750)],
                    vec![(401_684, 405_511)],
                    vec![184],
                    vec![239],
                ),
                &mut store,
            )
            .unwrap();
        }
        // 1-read minor alt-donor at 401651
        rna.ingest_read_streaming(
            &test_read(
                chr12,
                vec![(401_500, 401_651), (405_511, 405_600)],
                vec![(401_651, 405_511)],
                vec![151],
                vec![89],
            ),
            &mut store,
        )
        .unwrap();
        // 2-read outer skipping intron (395221, 405511) spanning across 401651..401684
        for _ in 0..2 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(395_100, 395_221), (405_511, 405_650)],
                    vec![(395_221, 405_511)],
                    vec![121],
                    vec![139],
                ),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..40 {
            rna.ingest_read_streaming(
                &test_read(chr12, vec![(401_500, 401_684)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let calib = test_calib(1);
        let tile = store.materialize_tile_group(chr12, &[0], &calib).unwrap();
        let g = build_splice_graph(
            &tile,
            chr12,
            395_100,
            405_750,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );

        let has_dominant_splice = g.edges.iter().any(|e| {
            e.kind == EdgeKind::Splice
                && g.exons[e.from].end == 401_684
                && g.exons[e.to].start == 405_511
        });
        assert!(
            has_dominant_splice,
            "expected 97-read dominant splice (401684, 405511), exons={:?}, edges={:?}",
            g.exons, g.edges
        );

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        assert!(
            cands.iter().any(|t| {
                t.exons
                    .windows(2)
                    .any(|w| w[0].1 == 401_684 && w[1].0 == 405_511)
            }),
            "expected candidate using dominant intron (401684, 405511), got {:?}",
            cands.iter().map(|t| &t.exons).collect::<Vec<_>>()
        );
    }

    #[test]
    fn cassette_exon_split_by_boundary_cut_preserves_both_halves_and_splice_edges() {
        // Cassette exon [5000, 5400) split internally at 5200 by a strong BoundaryNet TSS peak,
        // inside a minor outer skipping intron (2200, 8000).
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 20_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..40 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(2_000, 2_200), (5_000, 5_400)],
                    vec![(2_200, 5_000)],
                    vec![200],
                    vec![400],
                ),
                &mut store,
            )
            .unwrap();
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(5_000, 5_400), (8_000, 8_200)],
                    vec![(5_400, 8_000)],
                    vec![400],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        // Extra coverage starting at 5200 to create genuine step-up TSS cut at 5200 (80 vs 240 => 0.33 <= 0.45)
        for _ in 0..160 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(5_200, 5_400), (8_000, 8_200)],
                    vec![(5_400, 8_000)],
                    vec![200],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..2 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(2_000, 2_200), (8_000, 8_200)],
                    vec![(2_200, 8_000)],
                    vec![200],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let calib = test_calib(1);
        let tile = store.materialize_tile_group(chr12, &[0], &calib).unwrap();
        let bpreds = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 1_900,
            end: 8_300,
            bin_size: 100,
            p_tss_coarse: vec![0.0; 64],
            p_tes_coarse: vec![0.0; 64],
            p_ttz_coarse: vec![0.0; 64],
            p_split_coarse: vec![0.0; 64],
            state_probs_coarse: vec![[0.0; 4]; 64],
            refined_tss: vec![(5_200, 0.85)],
            refined_tes: vec![],
            refined_split: vec![],
        };
        let g = build_splice_graph(
            &tile,
            chr12,
            2_000,
            8_200,
            Strand::Plus,
            Some(&bpreds),
            &[],
            &[],
            &calib,
            None,
        );

        assert!(
            g.exons.iter().any(|e| e.start == 5_000 && e.end == 5_200),
            "expected left cassette half [5000, 5200), got {:?}",
            g.exons
        );
        assert!(
            g.exons.iter().any(|e| e.start == 5_200 && e.end == 5_400),
            "expected right cassette half [5200, 5400), got {:?}",
            g.exons
        );
        let has_in = g.edges.iter().any(|e| {
            e.kind == EdgeKind::Splice
                && g.exons[e.from].end == 2_200
                && g.exons[e.to].start == 5_000
        });
        let has_contig = g.edges.iter().any(|e| {
            e.kind == EdgeKind::Contiguous
                && g.exons[e.from].end == 5_200
                && g.exons[e.to].start == 5_200
        });
        let has_out = g.edges.iter().any(|e| {
            e.kind == EdgeKind::Splice
                && g.exons[e.from].end == 5_400
                && g.exons[e.to].start == 8_000
        });
        assert!(
            has_in && has_contig && has_out,
            "expected in splice + Contiguous bridge + out splice, edges={:?}",
            g.edges
        );
    }

    #[test]
    fn true_tes_with_minor_downstream_readthrough_intron_sets_is_tes_cand() {
        // Mirrors chr12:2818106..2818353 (true TES of 4-exon gene with 2 minor readthrough
        // splice reads into downstream gene, so out_edge_cov_sum <= 0.1 * exon_cov_sum).
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Dominant 3-exon upstream gene at 40x terminating at 3500
        for _ in 0..40 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(1_000, 1_200), (2_000, 2_200), (3_000, 3_500)],
                    vec![(1_200, 2_000), (2_200, 3_000)],
                    vec![200, 200],
                    vec![200, 500],
                ),
                &mut store,
            )
            .unwrap();
        }
        // 2 minor readthrough splice reads from 3500 -> 10000..10200
        for _ in 0..2 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(3_300, 3_500), (10_000, 10_200)],
                    vec![(3_500, 10_000)],
                    vec![200],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let calib = test_calib(1);
        let tile = store.materialize_tile_group(chr12, &[0], &calib).unwrap();
        let g = build_splice_graph(
            &tile,
            chr12,
            1_000,
            10_200,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );

        let tes_node = g
            .exons
            .iter()
            .find(|e| e.start == 3_000 && e.end == 3_500)
            .expect("expected exon [3000, 3500)");
        assert!(
            tes_node.is_tes_candidate,
            "true TES with minor 2-read readthrough must be is_tes_candidate=true: {tes_node:?}"
        );
        assert!(
            g.edges
                .iter()
                .any(|e| e.kind == EdgeKind::ExonToSink && e.from == tes_node.id),
            "expected ExonToSink edge from true TES node {}",
            tes_node.id
        );

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        assert!(
            cands
                .iter()
                .any(|t| t.exons == vec![(1_000, 1_200), (2_000, 2_200), (3_000, 3_500)]),
            "expected clean 3-exon gene stopping at true TES (3500), got {:?}",
            cands.iter().map(|t| &t.exons).collect::<Vec<_>>()
        );
    }

    #[test]
    fn gapdh_alt_donor_tip_inside_high_depth_outer_intron_survives() {
        // Mirrors GAPDH (6534569..6534661): 150x alt-donor exon tip bounded by donor->donor
        // inside a 10,000-read outer intron (6534569, 6534810) where distant-flank mu_pre >> 150x.
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 100_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Outer major GAPDH isoform: (5000..5569) -> (5810..6200) at high depth (10,000x, via nh/count)
        for _ in 0..10_000 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(5_000, 5_569), (5_810, 6_200)],
                    vec![(5_569, 5_810)],
                    vec![569],
                    vec![390],
                ),
                &mut store,
            )
            .unwrap();
        }
        // 150x alt-donor isoform using [5569, 5661) tip -> (5661, 5810)
        for _ in 0..150 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(5_000, 5_661), (5_810, 6_200)],
                    vec![(5_661, 5_810)],
                    vec![661],
                    vec![390],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            alpha_bg: 0.2,
            pre_mrna_ratio: 0.02, // 2% of 10,000 = 200 -> 2 * mu_pre = 400 > 150x!
            ..Default::default()
        });
        let tile = store.materialize_tile_group(chr12, &[0], &calib).unwrap();
        let g = build_splice_graph(
            &tile,
            chr12,
            5_000,
            6_200,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );

        assert!(
            g.exons.iter().any(|e| e.start == 5_569 && e.end == 5_661),
            "expected GAPDH-like alt-donor tip [5569, 5661) to survive, exons={:?}",
            g.exons
        );
        assert!(
            g.edges.iter().any(|e| {
                e.kind == EdgeKind::Splice
                    && g.exons[e.from].end == 5_661
                    && g.exons[e.to].start == 5_810
            }),
            "expected alt-donor splice edge (5661, 5810)"
        );
    }

    #[test]
    fn pcbp2_cov_start_donor_exon_inside_moderate_skipping_intron_survives() {
        // Mirrors PCBP2: [cov_start=52102, donor=52376) internal-TSS exon at 300x feeding a
        // 300-read canonical splice (52376, 54726) inside a 65-read skipping intron (43773, 54726)
        // whose distant downstream exon is very deep (20,000x, inflating mu_pre > 300x).
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 100_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // 65-read skipping intron (43773, 54726)
        for _ in 0..65 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(43_500, 43_773), (54_726, 55_000)],
                    vec![(43_773, 54_726)],
                    vec![273],
                    vec![274],
                ),
                &mut store,
            )
            .unwrap();
        }
        // Very deep distant downstream exon to inflate flank/mu_pre of (43773, 54726)
        for _ in 0..10_000 {
            rna.ingest_read_streaming(
                &test_read(chr12, vec![(54_726, 55_000)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        // 300-read internal-TSS exon [52102, 52376) -> (52376, 54726)
        for _ in 0..300 {
            rna.ingest_read_streaming(
                &test_read(
                    chr12,
                    vec![(52_102, 52_376), (54_726, 55_000)],
                    vec![(52_376, 54_726)],
                    vec![274],
                    vec![274],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            alpha_bg: 0.2,
            pre_mrna_ratio: 0.05,
            ..Default::default()
        });
        let tile = store.materialize_tile_group(chr12, &[0], &calib).unwrap();
        let g = build_splice_graph(
            &tile,
            chr12,
            43_500,
            55_000,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );

        assert!(
            g.exons.iter().any(|e| e.start == 52_102 && e.end == 52_376),
            "expected PCBP2-like [cov_start, donor) exon [52102, 52376) to survive, exons={:?}",
            g.exons
        );
        assert!(
            g.edges.iter().any(|e| {
                e.kind == EdgeKind::Splice
                    && g.exons[e.from].end == 52_376
                    && g.exons[e.to].start == 54_726
            }),
            "expected canonical splice (52376, 54726)"
        );
    }

    #[test]
    fn unstranded_overlapping_plus_and_minus_genes_emit_both_strand_graphs() {
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("chr1.fa");
        let fai_path = tmp.path().join("chr1.fa.fai");

        // Contig length 20_000:
        // Plus gene:  exons (1000..1200) -> intron (1200..2000) [GT..AG] -> (2000..2200)
        // Minus gene (overlapping): exons (1500..1700) -> intron (1700..2600) [CT..AC] -> (2600..2800)
        let mut seq = vec![b'A'; 20_000];
        seq[1200..1202].copy_from_slice(b"GT");
        seq[1998..2000].copy_from_slice(b"AG");
        seq[1700..1702].copy_from_slice(b"CT");
        seq[2598..2600].copy_from_slice(b"AC");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t20000\t6\t20000\t20001").unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 20_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..25 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(1_000, 1_200), (2_000, 2_200)],
                    vec![(1_200, 2_000)],
                    vec![200],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..40 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(1_500, 1_700), (2_600, 2_800)],
                    vec![(1_700, 2_600)],
                    vec![200],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Unstranded,
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let graphs = build_tile_group_splice_graphs(
            &tg,
            &BoundaryOutput::default(),
            &[],
            &calib,
            Some(&fasta),
        );

        let plus_g = graphs
            .iter()
            .find(|g| g.strand == Strand::Plus)
            .expect("expected Strand::Plus graph for GT-AG gene");
        let minus_g = graphs
            .iter()
            .find(|g| g.strand == Strand::Minus)
            .expect("expected Strand::Minus graph for CT-AC gene");

        assert!(
            plus_g.edges.iter().any(|e| {
                e.kind == EdgeKind::Splice
                    && plus_g.exons[e.from].end == 1_200
                    && plus_g.exons[e.to].start == 2_000
            }),
            "expected Plus splice (1200, 2000), edges={:?}",
            plus_g.edges
        );
        assert!(
            !plus_g.edges.iter().any(|e| {
                e.kind == EdgeKind::Splice
                    && plus_g.exons[e.from].end == 1_700
                    && plus_g.exons[e.to].start == 2_600
            }),
            "Plus graph must NOT include opposite-strand CT-AC splice (1700, 2600)"
        );
        assert!(
            minus_g.edges.iter().any(|e| {
                e.kind == EdgeKind::Splice
                    && minus_g.exons[e.from].end == 1_700
                    && minus_g.exons[e.to].start == 2_600
            }),
            "expected Minus splice (1700, 2600), edges={:?}",
            minus_g.edges
        );
        assert!(
            !minus_g.edges.iter().any(|e| {
                e.kind == EdgeKind::Splice
                    && minus_g.exons[e.from].end == 1_200
                    && minus_g.exons[e.to].start == 2_000
            }),
            "Minus graph must NOT include opposite-strand GT-AG splice (1200, 2000)"
        );
    }

    #[test]
    fn guide_expansion_does_not_coalesce_abutting_rna_disconnected_spans() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 30_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Two RNA-disconnected genes separated by a 1-bp zero-coverage gap at 12_419:
        // upstream [10_000, 12_419), downstream [12_420, 15_420).
        for _ in 0..10 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(10_000, 10_250), (12_000, 12_419)],
                    vec![(10_250, 12_000)],
                    vec![250],
                    vec![419],
                ),
                &mut store,
            )
            .unwrap();
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(12_420, 13_000), (14_800, 15_420)],
                    vec![(13_000, 14_800)],
                    vec![580],
                    vec![620],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // Guide transcript covers upstream gene [10_000, 12_420), expanding span 1 to abut
        // span 2 at 12_420 without overlapping it.
        let guide = GuideTranscript {
            chrom_id: chr1,
            strand: Strand::Plus,
            reference_id: "GENE_UP.1".into(),
            ref_gene_name: "GENE_UP".into(),
            start: 10_000,
            end: 12_420,
            exons: vec![(10_000, 10_250), (12_000, 12_420)],
            introns: vec![(10_250, 12_000)],
        };

        let graphs =
            build_tile_group_splice_graphs(&tg, &BoundaryOutput::default(), &[guide], &calib, None);
        let plus_spans: Vec<(u32, u32)> = graphs
            .iter()
            .filter(|g| g.strand == Strand::Plus)
            .map(|g| (g.start, g.end))
            .collect();
        assert_eq!(
            plus_spans,
            vec![(10_000, 12_420), (12_420, 15_420)],
            "abutting guide-expanded span must NOT fuse with disconnected downstream locus"
        );
    }

    #[test]
    fn rle_mean_excluding_handles_gaps_overlapping_unsorted_exclusions_and_full_exclusion() {
        // RLE segments inside [1000, 2000):
        // [1000, 1200) cov=10, [1200, 1400) gap=0, [1400, 1700) cov=20, [1700, 2000) cov=100
        let cov = vec![(900, 1200, 10.0), (1400, 1700, 20.0), (1700, 2200, 100.0)];

        // Unsorted, overlapping, partially outside-window exclusions covering [1600, 2100) and [1050, 1150)
        let excluded = vec![(1700, 2100), (1050, 1150), (1600, 1800)];
        // Remaining non-excluded spans in [1000, 2000):
        // [1000, 1050): 50 bp * 10 = 500
        // [1150, 1200): 50 bp * 10 = 500
        // [1200, 1400): 200 bp * 0 = 0 (0-coverage gap MUST be in denominator!)
        // [1400, 1600): 200 bp * 20 = 4000
        // Total non_excluded_bp = 500, total_mass = 5000 => mean = 10.0
        let mean = rle_mean_excluding(&cov, 1000, 2000, &excluded).expect("non-excluded bases > 0");
        assert!(
            (mean - 10.0).abs() < 1e-5,
            "expected mean 10.0 across non-excluded spans including 0-cov gap, got {mean}"
        );

        // Fully excluded window returns None
        assert_eq!(
            rle_mean_excluding(&cov, 1000, 2000, &[(1500, 2200), (800, 1500)]),
            None
        );

        // Empty / inverted window returns None
        assert_eq!(rle_mean_excluding(&cov, 1000, 1000, &[]), None);
        assert_eq!(rle_mean_excluding(&cov, 1500, 1000, &[]), None);

        // Empty coverage over non-excluded span returns Some(0.0)
        assert_eq!(
            rle_mean_excluding(&[], 1000, 2000, &[(1000, 1500)]),
            Some(0.0)
        );
    }

    #[test]
    fn neighbor_excluding_bg_prevents_inflation_and_falls_back_to_mu_bg_when_both_flanks_occupied()
    {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 30_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Left high-coverage same-strand SPLICED neighbor gene occupying [3000, 5000)
        for _ in 0..80 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(3_000, 3_800), (4_200, 5_000)],
                    vec![(3_800, 4_200)],
                    vec![],
                    vec![],
                ),
                &mut store,
            )
            .unwrap();
        }
        // Central low/moderate-coverage single-exon lncRNA at [5050, 5550)
        for _ in 0..5 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(5_050, 5_550)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        // Right high-coverage same-strand SPLICED neighbor gene covering [5600, 7100)
        // leaving [7100, 7550) clean 0-coverage.
        for _ in 0..80 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(5_600, 6_200), (6_500, 7_100)],
                    vec![(6_200, 6_500)],
                    vec![],
                    vec![],
                ),
                &mut store,
            )
            .unwrap();
        }
        // Second isolated region: an unspliced fragmented smear [15000, 16900) + [17000, 17500) + [17600, 19500)
        // Unspliced neighbors MUST NOT be excluded so locus_bg still catches smear fragments.
        for _ in 0..80 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(15_000, 16_900)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(17_600, 19_500)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..5 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(17_000, 17_500)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // 1) build_tile_group_splice_graphs excludes SPLICED adjacent neighbors within ±2 kb
        //    so compact genomes do not penalize single-exon genes flanked by expressed spliced genes,
        //    while unspliced smear flanks remain unmasked so smear fragments still trigger locus_bg.
        let graphs =
            build_tile_group_splice_graphs(&tg, &BoundaryOutput::default(), &[], &calib, None);
        let center_graph = graphs
            .iter()
            .find(|g| g.strand == Strand::Plus && g.start == 5_050 && g.end == 5_550)
            .expect("expected central single-exon locus [5050, 5550)");
        assert!(
            (center_graph.locus_bg_per_sample[0] - 0.05).abs() < 1e-6,
            "expected build_tile_group_splice_graphs to exclude spliced neighbors and yield mu_bg=0.05, got {}",
            center_graph.locus_bg_per_sample[0]
        );

        let smear_graph = graphs
            .iter()
            .find(|g| g.strand == Strand::Plus && g.start == 17_000 && g.end == 17_500)
            .expect("expected smear single-exon locus [17000, 17500)");
        assert!(
            smear_graph.locus_bg_per_sample[0] > 50.0,
            "expected unspliced smear flanks NOT to be excluded (locus_bg > 50), got {}",
            smear_graph.locus_bg_per_sample[0]
        );

        // 2) Explicit excluded_spans via build_splice_graph_from_projected_with_excluded_bg
        //    excludes specified neighbor spans and falls back to mu_bg when both flanks are occupied.
        let proj = ProjectedStrandSignals::build(&tg, Strand::Plus, &calib, None);
        let excluded_g = build_splice_graph_from_projected_with_excluded_bg(
            &proj,
            chr1,
            5_050,
            5_550,
            None,
            &[],
            &[],
            &calib,
            None,
            &[(3_000, 5_000), (5_600, 7_100)],
        );
        assert!(
            (excluded_g.locus_bg_per_sample[0] - 0.05).abs() < 1e-6,
            "expected explicitly excluded neighbor flanks to yield mu_bg=0.05, got {}",
            excluded_g.locus_bg_per_sample[0]
        );

        let both_occupied_g = build_splice_graph_from_projected_with_excluded_bg(
            &proj,
            chr1,
            5_050,
            5_550,
            None,
            &[],
            &[],
            &calib,
            None,
            &[(2_500, 5_050), (5_550, 8_000)],
        );
        assert!(
            (both_occupied_g.locus_bg_per_sample[0] - 0.05).abs() < 1e-6,
            "expected fully-occupied flanks to fall back to mu_bg=0.05, got {}",
            both_occupied_g.locus_bg_per_sample[0]
        );
    }

    #[test]
    fn b2_joint_mode_keeps_continuation_guard_unless_local_ttz_drop_supports_cleavage() {
        use crate::sketch::NascentTileBuilder;
        use crate::types::{
            NascentCalibration, NascentPolarity, NascentResolution, SampleAffinityMatrix,
        };

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 40_000);
        let mut store = SketchStore::new(1, 1).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Gene A (Plus): exon1 [1000, 1300) -> intron (1300, 1600) -> continuous 3' UTR [1600, 2400)
        // with a 50-bp micro-notch [1900, 1950) dipping from 20x to 6x then resuming 20x.
        for _ in 0..20 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(1_000, 1_300), (1_600, 1_700)],
                    vec![(1_300, 1_600)],
                    vec![300],
                    vec![100],
                ),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..6 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(1_600, 2_400)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..14 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(1_600, 1_900)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(1_950, 2_400)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }

        // Gene B (Plus): identical RNA layout at [11_000, 12_400), EXCEPT nascent Pol II drops
        // sharply right after 11_900 (genuine cleavage / TTZ drop)!
        for _ in 0..20 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(11_000, 11_300), (11_600, 11_700)],
                    vec![(11_300, 11_600)],
                    vec![300],
                    vec![100],
                ),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..6 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(11_600, 12_400)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..14 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(11_600, 11_900)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(11_950, 12_400)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut nasc = NascentTileBuilder::new(0);
        // Gene A: continuous Pol II elongation across 1000..2600 (NO cleavage drop at 1900!)
        nasc.ingest_nascent_track_intervals(chr1, Strand::Plus, &[(1_000, 2_600, 4.0)]);
        // Gene B: Pol II elongates across 11000..11900 then drops to 0 after 11900 (TTZ drop = 1.0!)
        nasc.ingest_nascent_track_intervals(chr1, Strand::Plus, &[(11_000, 11_900, 4.0)]);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rna0".into(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.05,
            active_uq_norm: 1.0,
            total_signal: 1000.0,
        });
        let mut aff = SampleAffinityMatrix::new(1, 1);
        aff.matched[0][0] = true;
        aff.beta_nasc[0][0] = 0.5;
        calib.affinity = aff;

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // Gene A: Joint mode with continuous nascent signal MUST protect micro-notch at 1900!
        let bp_a = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 900,
            end: 2_600,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 170],
            p_tes_coarse: vec![0.0; 170],
            p_ttz_coarse: vec![0.0; 170],
            p_split_coarse: vec![0.0; 170],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 170],
            refined_tss: vec![(1_000, 0.90)],
            refined_tes: vec![(1_900, 0.70), (2_400, 0.90)],
            refined_split: vec![],
        };
        let g_a = build_splice_graph(
            &tg,
            chr1,
            1_000,
            2_400,
            Strand::Plus,
            Some(&bp_a),
            &[],
            &[],
            &calib,
            None,
        );
        assert!(g_a.has_nascent_locus);
        assert!(
            !g_a.exons
                .iter()
                .any(|e| e.end == 1_900 && e.is_tes_candidate),
            "Joint mode MUST NOT truncate continuous 3' UTR at 1900 when nascent Pol II continues downstream: {:?}",
            g_a.exons
        );

        // Gene B: Joint mode WITH sharp local nascent TTZ drop after 11_900 MUST keep cleavage cut!
        let bp_b = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 10_900,
            end: 12_600,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 170],
            p_tes_coarse: vec![0.0; 170],
            p_ttz_coarse: vec![0.0; 170],
            p_split_coarse: vec![0.0; 170],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 170],
            refined_tss: vec![(11_000, 0.90)],
            refined_tes: vec![(11_900, 0.70), (12_400, 0.90)],
            refined_split: vec![],
        };
        let g_b = build_splice_graph(
            &tg,
            chr1,
            11_000,
            12_400,
            Strand::Plus,
            Some(&bp_b),
            &[],
            &[],
            &calib,
            None,
        );
        assert!(g_b.has_nascent_locus);
        let node_cleave = g_b
            .exons
            .iter()
            .find(|e| e.end == 11_900)
            .expect("expected internal TES cut at 11_900 when local nascent TTZ drops sharply");
        assert!(node_cleave.is_tes_candidate);
        assert!(
            g_b.nascent_ttz_drop_per_node[node_cleave.id] >= 0.80,
            "expected high local TTZ drop >= 0.80 at 11_900, got {}",
            g_b.nascent_ttz_drop_per_node[node_cleave.id]
        );
    }

    #[test]
    fn b3_matched_only_nascent_node_and_edge_stats_exclude_unmatched_track() {
        use crate::sketch::NascentTileBuilder;
        use crate::types::{
            NascentCalibration, NascentPolarity, NascentResolution, SampleAffinityMatrix,
        };

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 30_000);
        let mut store = SketchStore::new(1, 2).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..25 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(1_000, 1_300), (2_000, 2_300), (3_000, 3_500)],
                    vec![(1_300, 2_000), (2_300, 3_000)],
                    vec![200, 200],
                    vec![200, 300],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        // Track 0 (MATCHED to RNA 0): strong pause peak at [1030, 1050) = 12.0, body [1050, 3500) = 2.0, drops to 0 after 3500
        let mut nasc0 = NascentTileBuilder::new(0);
        nasc0.ingest_nascent_track_intervals(
            chr1,
            Strand::Plus,
            &[(1_030, 1_050, 12.0), (1_050, 3_500, 2.0)],
        );
        nasc0.finish_into_store(&mut store).unwrap();

        // Track 1 (UNMATCHED!): huge confounding signal 100.0 everywhere including downstream of 3500
        let mut nasc1 = NascentTileBuilder::new(1);
        nasc1.ingest_nascent_track_intervals(chr1, Strand::Plus, &[(500, 6_000, 100.0)]);
        nasc1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rna0".into(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        for m in 0..2 {
            calib.nascent.push(NascentCalibration {
                sample_name: format!("nasc{m}"),
                polarity: NascentPolarity::PairedTrack,
                resolution: NascentResolution::FragmentBody,
                noise_floor: 0.05,
                active_uq_norm: 1.0,
                total_signal: 1000.0,
            });
        }
        let mut aff = SampleAffinityMatrix::new(1, 2);
        aff.matched[0][0] = true;
        aff.matched[0][1] = false; // track 1 is UNMATCHED!
        aff.beta_nasc[0][0] = 0.5;
        calib.affinity = aff;

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let g = build_splice_graph(
            &tg,
            chr1,
            1_000,
            3_500,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );

        assert!(g.has_nascent_locus);
        assert_eq!(g.exons.len(), 3);
        assert_eq!(g.nascent_tss_pause_per_node.len(), 3);
        assert_eq!(g.nascent_ttz_drop_per_node.len(), 3);
        assert_eq!(g.nascent_intron_rate_per_edge.len(), g.edges.len());

        // Track 1 (100.0) must NOT contaminate locus rate, pause, TTZ drop, or per-edge rates!
        assert!(
            g.nascent_rate_locus < 5.0,
            "unmatched track 1 (100.0) contaminated nascent_rate_locus={}",
            g.nascent_rate_locus
        );
        assert!(
            (g.nascent_tss_pause_per_node[0] - 12.0).abs() < 0.2,
            "TSS exon 0 pause should be ~12.0 from matched track 0, got {}",
            g.nascent_tss_pause_per_node[0]
        );
        assert!(
            (g.nascent_tss_pause_per_node[1] - 2.0).abs() < 0.2,
            "internal exon 1 pause should be ~2.0 (flat elongation), got {}",
            g.nascent_tss_pause_per_node[1]
        );
        assert!(
            g.nascent_ttz_drop_per_node[0] < 0.2,
            "internal exon 0 TTZ drop should be low (~0), got {}",
            g.nascent_ttz_drop_per_node[0]
        );
        assert!(
            g.nascent_ttz_drop_per_node[2] > 0.9,
            "terminal TES exon 2 TTZ drop should be >0.9 (unmatched track 1 excluded!), got {}",
            g.nascent_ttz_drop_per_node[2]
        );
        assert!(
            g.tss_pause_dist_locus >= 25.0 && g.tss_pause_dist_locus <= 55.0,
            "expected [tss, tss+150] pause dist ~35-40 bp, got {}",
            g.tss_pause_dist_locus
        );

        for (eid, row) in g.nascent_intron_rate_per_edge.iter().enumerate() {
            assert_eq!(row.len(), 2);
            assert_eq!(
                row[1], 0.0,
                "unmatched track 1 must be 0.0 on edge {eid}, got {}",
                row[1]
            );
            if g.edges[eid].kind == EdgeKind::Splice {
                assert!(
                    (row[0] - 2.0).abs() < 0.1,
                    "expected matched intron rate 2.0 on splice edge {eid}, got {}",
                    row[0]
                );
            }
        }
    }

    #[test]
    fn b2_tandem_readthrough_bridge_with_pas_and_proseq_pause_splits_cleanly() {
        use crate::sketch::NascentTileBuilder;
        use crate::types::{
            NascentCalibration, NascentPolarity, NascentResolution, SampleAffinityMatrix,
        };
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("tandem.fa");
        let fai_path = tmp.path().join("tandem.fa.fai");
        let mut seq = vec![b'C'; 20_000];
        // Upstream gene introns (GT-AG) + AATAAA upstream of TES 12_420
        seq[10_400..10_402].copy_from_slice(b"GT");
        seq[11_998..12_000].copy_from_slice(b"AG");
        seq[12_395..12_401].copy_from_slice(b"AATAAA");
        // Downstream gene intron (GT-AG)
        seq[13_200..13_202].copy_from_slice(b"GT");
        seq[14_798..14_800].copy_from_slice(b"AG");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t20000\t6\t20000\t20001").unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 20_000);
        let mut store = SketchStore::new(1, 1).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Upstream gene: [10_000, 10_400) -> [12_000, 12_420) at 40x
        for _ in 0..40 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(10_000, 10_400), (12_000, 12_420)],
                    vec![(10_400, 12_000)],
                    vec![200],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        // 450-bp low-coverage readthrough bridge [12_420, 12_870): 5x flanks, 2x middle valley
        for _ in 0..2 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(12_420, 12_870)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        for _ in 0..3 {
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(12_420, 12_520)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
            rna.ingest_read_streaming(
                &test_read(chr1, vec![(12_770, 12_870)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
        }
        // Downstream gene: [12_870, 13_200) -> [14_800, 15_400) at 50x
        for _ in 0..50 {
            rna.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(12_870, 13_200), (14_800, 15_400)],
                    vec![(13_200, 14_800)],
                    vec![200],
                    vec![200],
                ),
                &mut store,
            )
            .unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut nasc = NascentTileBuilder::new(0);
        // Upstream elongation + TTZ + sharp downstream PRO-seq pause peak at 12_910 (40 bp after 12_870)
        nasc.ingest_nascent_track_intervals(
            chr1,
            Strand::Plus,
            &[
                (10_000, 12_420, 2.0),
                (12_420, 12_870, 0.8),
                (12_900, 12_920, 14.0),
                (12_920, 15_400, 2.5),
            ],
        );
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rna0".into(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.05,
            active_uq_norm: 1.0,
            total_signal: 1000.0,
        });
        let mut aff = SampleAffinityMatrix::new(1, 1);
        aff.matched[0][0] = true;
        aff.beta_nasc[0][0] = 0.5;
        calib.affinity = aff;

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        // Even with muted BoundaryNet p_tss = 0.30 at 12_870 and no split_points,
        // the tandem readthrough valley + PAS + PRO-seq pause peak must break Contiguous edges!
        let b_out = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 9_900,
                end: 15_600,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 570],
                p_tes_coarse: vec![0.0; 570],
                p_ttz_coarse: vec![0.0; 570],
                p_split_coarse: vec![0.0; 570],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 570],
                refined_tss: vec![(10_000, 0.90), (12_870, 0.30)],
                refined_tes: vec![(12_420, 0.70), (15_400, 0.90)],
                refined_split: vec![],
            }),
            ..Default::default()
        };

        let graphs = build_tile_group_splice_graphs(&tg, &b_out, &[], &calib, Some(&fasta));
        let all_cands: Vec<_> = graphs
            .iter()
            .flat_map(|g| crate::flow::solve_nmf_flow(g, &calib))
            .collect();

        assert!(
            all_cands
                .iter()
                .all(|t| !(t.start <= 10_200 && t.end >= 15_000)),
            "tandem genes bridged by 450 bp readthrough valley must NOT fuse into a chimeric transcript: {:?}",
            all_cands.iter().map(|t| (t.start, t.end, &t.exons)).collect::<Vec<_>>()
        );
        assert!(
            all_cands
                .iter()
                .any(|t| t.exons == vec![(10_000, 10_400), (12_000, 12_420)]),
            "upstream gene must be cleanly recovered: {:?}",
            all_cands.iter().map(|t| &t.exons).collect::<Vec<_>>()
        );
        assert!(
            all_cands
                .iter()
                .any(|t| t.exons == vec![(12_870, 13_200), (14_800, 15_400)]),
            "downstream gene must be cleanly recovered: {:?}",
            all_cands.iter().map(|t| &t.exons).collect::<Vec<_>>()
        );
    }

    #[test]
    fn mixed_unstranded_plus_junction_not_blocked_by_antisense_minus_span() {
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("mixed.fa");
        let fai_path = tmp.path().join("mixed.fa.fai");
        let mut seq = vec![b'C'; 20_000];
        // Plus gene intron (10_400, 12_000): GT-AG
        seq[10_400..10_402].copy_from_slice(b"GT");
        seq[11_998..12_000].copy_from_slice(b"AG");
        // Antisense minus gene intron (9_800, 13_200): CT-AC on forward strand
        seq[9_800..9_802].copy_from_slice(b"CT");
        seq[13_198..13_200].copy_from_slice(b"AC");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t20000\t6\t20000\t20001").unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 20_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Sample 0 (Rf): Plus exons [10_000,10_400) and [12_000,12_400) separated by intron gap,
        // plus an overlapping Minus antisense transcript spanning [9_500, 13_500).
        let mut r0 = RnaTileBuilder::new(0);
        for _ in 0..10 {
            r0.ingest_read_streaming(
                &test_read(chr1, vec![(10_000, 10_400)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
            r0.ingest_read_streaming(
                &test_read(chr1, vec![(12_000, 12_400)], vec![], vec![], vec![]),
                &mut store,
            )
            .unwrap();
            let mut anti = test_read(
                chr1,
                vec![(9_500, 9_800), (13_200, 13_500)],
                vec![(9_800, 13_200)],
                vec![100],
                vec![100],
            );
            anti.raw_orient = RawOrient::R1Fwd;
            r0.ingest_read_streaming(&anti, &mut store).unwrap();
        }
        r0.finish_into_store(&mut store).unwrap();

        // Sample 1 (Unstranded): 4 reads spanning the Plus GT-AG intron (10_400, 12_000)
        // with no XS tag so it must still bridge the two Plus spans despite the antisense Minus span.
        let mut r1 = RnaTileBuilder::new(1);
        for _ in 0..4 {
            let mut jr = test_read(
                chr1,
                vec![(10_200, 10_400), (12_000, 12_200)],
                vec![(10_400, 12_000)],
                vec![100],
                vec![100],
            );
            jr.xs_strand = None;
            r1.ingest_read_streaming(&jr, &mut store).unwrap();
        }
        r1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rf0".into(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            sample_name: "unstr1".into(),
            strand_mode: StrandMode::Unstranded,
            mu_bg: 0.05,
            ..Default::default()
        });

        let tg = store.materialize_tile_group(chr1, &[0, 1], &calib).unwrap();
        let graphs = build_tile_group_splice_graphs(
            &tg,
            &BoundaryOutput::default(),
            &[],
            &calib,
            Some(&fasta),
        );
        let plus_graphs: Vec<_> = graphs.iter().filter(|g| g.strand == Strand::Plus).collect();
        assert_eq!(
            plus_graphs.len(),
            1,
            "antisense minus span must not split plus spans linked by unstranded junction: {:?}",
            plus_graphs
                .iter()
                .map(|g| (g.start, g.end))
                .collect::<Vec<_>>()
        );
        assert!(
            plus_graphs[0].edges.iter().any(|e| {
                e.kind == EdgeKind::Splice
                    && plus_graphs[0].exons[e.from].end == 10_400
                    && plus_graphs[0].exons[e.to].start == 12_000
            }),
            "plus graph must contain (10_400, 12_000) splice edge"
        );
    }

    #[test]
    fn minor_splice_anchored_exon_inside_deep_intron_rescued() {
        // Exon [10_500, 10_650) with 8x coverage attached to donor at 10_650 (8x splice)
        // inside a 1000x unretained outer intron (10_000, 12_000) with mu_pre = 4.0:
        // seg_cov 8.0 <= 2.5*mu_pre (10.0) and <= 0.05*1000 (50.0), yet >= 0.65*8.0 and > 1.5*4.0.
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "s0".into(),
            mu_bg: 0.05,
            pre_mrna_ratio: 0.02,
            ..Default::default()
        });

        let rna_cov = vec![
            (9_800, 10_000, 1000.0),
            (10_500, 10_650, 8.0),
            (12_000, 12_200, 1000.0),
        ];
        let sense_slices: Vec<&[(u32, u32, f32)]> = vec![rna_cov.as_slice()];

        let mut junc_cov_map: FastHashMap<(u32, u32), Vec<f32>> = FastHashMap::default();
        junc_cov_map.insert((10_000, 12_000), vec![1000.0]);
        junc_cov_map.insert((10_650, 12_000), vec![8.0]);

        let mut donor_max_cov: FastHashMap<u32, Vec<f32>> = FastHashMap::default();
        donor_max_cov.insert(10_650, vec![8.0]);
        let acceptor_max_cov: FastHashMap<u32, Vec<f32>> = FastHashMap::default();

        let mut unretained_baselines: IntronBaselineMap = FastHashMap::default();
        unretained_baselines.insert((10_000, 12_000), (vec![4.0], vec![1000.0]));

        let fl = CutpointFlags {
            is_cov_start: true,
            ..Default::default()
        };
        let fr = CutpointFlags {
            is_donor: true,
            ..Default::default()
        };
        let is_gap = is_pure_intronic_gap(
            10_500,
            10_650,
            fl,
            fr,
            &[(10_000, 12_000), (10_650, 12_000)],
            &FastHashSet::default(),
            &FastHashSet::default(),
            &unretained_baselines,
            &junc_cov_map,
            &donor_max_cov,
            &acceptor_max_cov,
            &sense_slices,
            &calib,
        );
        assert!(
            !is_gap,
            "minor 8x alt-first exon attached to 8x splice inside 1000x intron must be preserved"
        );
    }

    #[test]
    fn mixed_unstranded_utr_extension_extends_single_gene_without_crossing_antisense() {
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("utr_ext.fa");
        let fai_path = tmp.path().join("utr_ext.fa.fai");
        let mut seq = vec![b'C'; 20_000];
        seq[10_400..10_402].copy_from_slice(b"GT");
        seq[11_098..11_100].copy_from_slice(b"AG");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t20000\t6\t20000\t20001").unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 20_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Sample 0 (Rf): Plus gene [10_000, 10_400) -> [11_100, 11_500) ending at 11_500.
        let mut r0 = RnaTileBuilder::new(0);
        for _ in 0..10 {
            r0.ingest_read_streaming(
                &test_read(
                    chr1,
                    vec![(10_000, 10_400), (11_100, 11_500)],
                    vec![(10_400, 11_100)],
                    vec![100],
                    vec![100],
                ),
                &mut store,
            )
            .unwrap();
        }
        r0.finish_into_store(&mut store).unwrap();

        // Sample 1 (Unstranded): deep continuous 3' UTR coverage extending [11_100, 12_800).
        let mut r1 = RnaTileBuilder::new(1);
        for _ in 0..12 {
            let mut ur = test_read(chr1, vec![(11_100, 12_800)], vec![], vec![], vec![]);
            ur.xs_strand = None;
            r1.ingest_read_streaming(&ur, &mut store).unwrap();
        }
        r1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rf0".into(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            sample_name: "unstr1".into(),
            strand_mode: StrandMode::Unstranded,
            mu_bg: 0.05,
            ..Default::default()
        });

        let tg = store.materialize_tile_group(chr1, &[0, 1], &calib).unwrap();
        let graphs = build_tile_group_splice_graphs(
            &tg,
            &BoundaryOutput::default(),
            &[],
            &calib,
            Some(&fasta),
        );
        let plus_graphs: Vec<_> = graphs.iter().filter(|g| g.strand == Strand::Plus).collect();
        assert_eq!(plus_graphs.len(), 1);
        assert!(
            plus_graphs[0].end >= 12_700,
            "unstranded 3' UTR extension must be incorporated into plus locus: end={}",
            plus_graphs[0].end
        );
    }

    #[test]
    fn one_of_n_cohort_sharp_internal_cut_splits_despite_other_tissues() {
        // 6-sample cohort: samples 0..5 run continuously at 30x across [10_000, 10_600);
        // sample 5 has an internal TSS at 10_300 (in=25x, out=0x, >=5 5' read ends at 10_300).
        // With prob = 0.70 and inside_anchor_dist = 300 > 60, 1-of-N must keep the cut at 10_300.
        let fixed_anchors: BTreeSet<u32> = [10_000, 10_600].into_iter().collect();
        let mut sense: Vec<Vec<(u32, u32, f32)>> = vec![vec![(10_000, 10_600, 30.0)]; 5];
        sense.push(vec![(10_300, 10_600, 25.0)]);
        let sense_slices: Vec<&[(u32, u32, f32)]> = sense.iter().map(|v| v.as_slice()).collect();

        let mut starts_5p: Vec<Vec<(u32, f32)>> = vec![Vec::new(); 6];
        starts_5p[5] = vec![(10_300, 6.0)];

        let mut calib = CohortCalibration::default();
        for s in 0..6 {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{s}"),
                mu_bg: 0.05,
                ..Default::default()
            });
        }
        let polya_ctx = compute_cohort_polya_weights(&calib, 6);

        assert!(
            should_keep_internal_boundary_cut(
                10_300,
                0.70,
                true,
                false,
                Strand::Plus,
                0,
                None,
                false,
                0.0,
                false,
                false,
                &fixed_anchors,
                &sense_slices,
                &[],
                None,
                &starts_5p,
                &calib,
                &polya_ctx,
            ),
            "1-of-6 tissue sharp internal TSS cut must survive despite 5 continuous tissues"
        );

        // Regression test (#95 & #98 Blockers 2-3): mixed polyA + total cohort on a non-polyA
        // unspliced lncRNA (MALAT1/NEAT1_2-class) testing:
        //  (a) trace 2.5x polyA leakage vs 1,550x total RNA does NOT mark polyA active;
        //  (b) gentle 1,550x -> 1,000x internal ATTAAA cut is suppressed;
        //  (c) spurious internal TSS cut in continuous >=25x upstream RNA (MALAT1:65501851) is suppressed;
        //  (d) narrow unbroken dip (1,582x -> 22x -> 2,738x, MALAT1:65502393) is suppressed even if
        //      a rejected raw TSS peak sits on the rebound, while a surviving kept TSS preserves it;
        //  (e) FASTA (TA)_35 repeat mappability shadow suppresses BOTH the pre-repeat TES AND the
        //      paired post-repeat rebound TSS, while normal G+T-rich DNA (MALAT1:65501862) is NOT
        //      treated as a repeat shadow;
        //  (f) spliced 3'-UTR APA and sharp proximal cleavage (NEAT1_1: 1,550x -> 100x) stay preserved!
        let mut calib_mixed = CohortCalibration::default();
        calib_mixed.rna.push(RnaCalibration {
            sample_name: "polya".into(),
            strand_mode: StrandMode::Rf,
            pre_mrna_ratio: 0.01,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        calib_mixed.rna.push(RnaCalibration {
            sample_name: "total".into(),
            strand_mode: StrandMode::Rf,
            pre_mrna_ratio: 0.30,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        let polya_ctx_mixed = compute_cohort_polya_weights(&calib_mixed, 2);
        assert!(
            !is_polya_sample_active_in_cohort(&[2.5, 1550.0], 0, &calib_mixed, &polya_ctx_mixed),
            "trace 2.5x polyA leakage (0.16% of 1,550x total RNA) must NOT mark polyA active"
        );
        assert!(
            is_polya_sample_active_in_cohort(&[100.0, 100.0], 0, &calib_mixed, &polya_ctx_mixed),
            "normal polyA+ mRNA (100x vs 100x total) must mark polyA active"
        );

        let malat1_polya = vec![(10_000, 14_000, 2.5_f32)];
        let malat1_total = vec![(10_000, 14_000, 1550.0_f32), (14_000, 18_000, 1000.0_f32)];
        let malat1_slices: Vec<&[(u32, u32, f32)]> = vec![&malat1_polya, &malat1_total];
        let malat1_anchors: BTreeSet<u32> = [10_000, 18_000].into_iter().collect();
        let empty_5p: Vec<Vec<(u32, f32)>> = vec![Vec::new(); 2];
        let empty_kept_tss: BTreeSet<u32> = BTreeSet::new();
        assert!(
            !should_keep_internal_boundary_cut(
                14_000,
                0.80,
                false,
                true, // unspliced continuous lncRNA body
                Strand::Plus,
                0,
                None,
                false,
                0.0,
                false,
                true, // strong ATTAAA hexamer present
                &malat1_anchors,
                &malat1_slices,
                &[],
                Some(&empty_kept_tss),
                &empty_5p,
                &calib_mixed,
                &polya_ctx_mixed,
            ),
            "gentle 1,550x->1,000x internal ATTAAA modulation inside unspliced lncRNA must NOT sever contig"
        );
        // Spurious internal TSS at 14_001 inside continuous 1,550x upstream RNA must be suppressed!
        assert!(
            !should_keep_internal_boundary_cut(
                14_001,
                0.85,
                true, // is_tss
                true, // unspliced continuous lncRNA body
                Strand::Plus,
                0,
                None,
                false,
                0.0,
                false,
                false,
                &malat1_anchors,
                &malat1_slices,
                &[],
                None,
                &empty_5p,
                &calib_mixed,
                &polya_ctx_mixed,
            ),
            "spurious internal TSS inside 1,550x continuous unspliced lncRNA must be suppressed"
        );
        // Real major promoter step after low 5' leader (MALAT1:65499128: 15x leader -> 80x shoulder
        // -> 250x ramp -> 1,500x body) in a 4-sample mixed cohort (2 trace 2.5x polyA + 2 deep total)
        // MUST be preserved — trace polyA samples must NOT outvote total RNA!
        {
            let mut calib_4 = CohortCalibration::default();
            for name in ["pA_1", "pA_2"] {
                calib_4.rna.push(RnaCalibration {
                    sample_name: name.to_string(),
                    strand_mode: StrandMode::Rf,
                    pre_mrna_ratio: 0.02,
                    mu_bg: 0.05,
                    norm_factor: 1.0,
                    ..Default::default()
                });
            }
            for name in ["tot_1", "tot_2"] {
                calib_4.rna.push(RnaCalibration {
                    sample_name: name.to_string(),
                    strand_mode: StrandMode::Rf,
                    pre_mrna_ratio: 0.20,
                    mu_bg: 0.05,
                    norm_factor: 1.0,
                    ..Default::default()
                });
            }
            let polya_ctx_4 = compute_cohort_polya_weights(&calib_4, 4);
            let leader_polya = vec![(10_000, 18_000, 2.5_f32)];
            let leader_total = vec![
                (10_000, 11_300, 15.0_f32),
                (11_300, 11_350, 80.0_f32),
                (11_350, 11_400, 250.0_f32),
                (11_400, 18_000, 1500.0_f32),
            ];
            let leader_slices: Vec<&[(u32, u32, f32)]> =
                vec![&leader_polya, &leader_polya, &leader_total, &leader_total];
            let empty_5p_4: Vec<Vec<(u32, f32)>> = vec![Vec::new(); 4];
            assert!(
                should_keep_internal_boundary_cut(
                    11_350,
                    0.85,
                    true, // is_tss at major promoter step
                    true,
                    Strand::Plus,
                    0,
                    None,
                    false,
                    0.0,
                    false,
                    false,
                    &malat1_anchors,
                    &leader_slices,
                    &[],
                    None,
                    &empty_5p_4,
                    &calib_4,
                    &polya_ctx_4,
                ),
                "major promoter step after low 5' leader (MALAT1:65499128) must survive trace-polyA voting"
            );
        }
        // Narrow unbroken dip (1,582x -> 22x -> 2,738x, MALAT1:65502393) suppressed even when a
        // rejected raw TSS peak sits on the rebound, but preserved if a real kept TSS survives!
        let notch_total = vec![
            (10_000, 14_000, 1582.0_f32),
            (14_000, 14_100, 22.0_f32),
            (14_100, 18_000, 2738.0_f32),
        ];
        let notch_slices: Vec<&[(u32, u32, f32)]> = vec![&malat1_polya, &notch_total];
        let fake_rebound_tss = vec![BoundaryPeak {
            pos: 14_110,
            prob: 0.80,
        }];
        assert!(
            !should_keep_internal_boundary_cut(
                14_000,
                0.85,
                false,
                true,
                Strand::Plus,
                0,
                None,
                false,
                0.0,
                false,
                true,
                &malat1_anchors,
                &notch_slices,
                &fake_rebound_tss,
                Some(&empty_kept_tss),
                &empty_5p,
                &calib_mixed,
                &polya_ctx_mixed,
            ),
            "narrow unbroken 1,582x->22x->2,738x dip without a kept downstream TSS must NOT sever unspliced lncRNA"
        );
        // FASTA (TA)_35 repeat mappability shadow (NEAT1_2:65437151..65437250): BOTH pre-repeat TES
        // AND paired post-repeat rebound TSS suppressed, while normal G+T-rich DNA is NOT a shadow!
        {
            let tmp_rep = tempfile::tempdir().unwrap();
            let fa_p = tmp_rep.path().join("rep.fa");
            let fai_p = tmp_rep.path().join("rep.fa.fai");
            let bases = *b"ACGT";
            let mut rseq: Vec<u8> = (0..20_000usize)
                .map(|i| bases[(i.wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 3])
                .collect();
            for k in 0..35 {
                rseq[14_030 + 2 * k] = b'T';
                rseq[14_030 + 2 * k + 1] = b'A';
            }
            // Embed actual MALAT1:65501862..65501952 G+T-rich sequence at 16_000..16_090
            let malat1_gt = b"GGCAGTGGCCTGTTACGGTTGGGATTGGTGGGGTGGGTTTAGGTAATTGTTTAGTTTATGATTGCAGATAAACTCATGCCAGAGAACTTA";
            rseq[16_000..16_000 + malat1_gt.len()].copy_from_slice(malat1_gt);
            std::fs::write(
                &fa_p,
                format!(">chr1\n{}\n", String::from_utf8(rseq).unwrap()),
            )
            .unwrap();
            std::fs::write(&fai_p, "chr1\t20000\t6\t20000\t20001\n").unwrap();
            let fa_rep = FastaStore::open(&fa_p).unwrap();
            assert!(has_strict_repeat_shadow(Some(&fa_rep), 0, 14_000, 14_090));
            assert!(
                !has_strict_repeat_shadow(Some(&fa_rep), 0, 16_000, 16_090),
                "normal G+T-rich MALAT1 exon sequence must NOT trigger strict repeat shadow"
            );
            let rep_total = vec![
                (10_000, 14_000, 102.0_f32),
                (14_000, 14_110, 2.0_f32),
                (14_110, 18_000, 102.0_f32),
            ];
            let rep_slices: Vec<&[(u32, u32, f32)]> = vec![&malat1_polya, &rep_total];
            let paired_rebound_tss = vec![BoundaryPeak {
                pos: 14_110,
                prob: 0.90,
            }];
            assert!(
                !should_keep_internal_boundary_cut(
                    14_000,
                    0.85,
                    false,
                    true,
                    Strand::Plus,
                    0,
                    Some(&fa_rep),
                    false,
                    0.0,
                    false,
                    false, // no canonical PAS at (TA)_35 shadow
                    &malat1_anchors,
                    &rep_slices,
                    &paired_rebound_tss,
                    Some(&empty_kept_tss),
                    &empty_5p,
                    &calib_mixed,
                    &polya_ctx_mixed,
                ),
                "FASTA (TA)_35 repeat shadow TES with paired rebound TSS must be suppressed"
            );
            assert!(
                !should_keep_internal_boundary_cut(
                    14_110,
                    0.90,
                    true, // paired rebound TSS right after (TA)_35
                    true,
                    Strand::Plus,
                    0,
                    Some(&fa_rep),
                    false,
                    0.0,
                    false,
                    false,
                    &malat1_anchors,
                    &rep_slices,
                    &paired_rebound_tss,
                    None,
                    &empty_5p,
                    &calib_mixed,
                    &polya_ctx_mixed,
                ),
                "FASTA (TA)_35 repeat shadow rebound TSS must also be suppressed"
            );
        }
        // Same cut inside a spliced multi-exon 3' UTR (is_unspliced_at_cut = false) STILL keeps APA cut!
        assert!(
            should_keep_internal_boundary_cut(
                14_000,
                0.80,
                false,
                false, // spliced multi-exon 3' UTR APA
                Strand::Plus,
                0,
                None,
                false,
                0.0,
                false,
                true,
                &malat1_anchors,
                &malat1_slices,
                &[],
                Some(&empty_kept_tss),
                &empty_5p,
                &calib_mixed,
                &polya_ctx_mixed,
            ),
            "spliced multi-exon 3' UTR APA cleavage must remain preserved"
        );
        // Sharp proximal cleavage inside unspliced lncRNA (NEAT1_1: 1,550x -> 100x = 6.5%) STILL keeps cut!
        let neat1_total = vec![(10_000, 14_000, 1550.0_f32), (14_000, 18_000, 100.0_f32)];
        let neat1_slices: Vec<&[(u32, u32, f32)]> = vec![&malat1_polya, &neat1_total];
        assert!(
            should_keep_internal_boundary_cut(
                14_000,
                0.80,
                false,
                true,
                Strand::Plus,
                0,
                None,
                false,
                0.0,
                false,
                true,
                &malat1_anchors,
                &neat1_slices,
                &[],
                Some(&empty_kept_tss),
                &empty_5p,
                &calib_mixed,
                &polya_ctx_mixed,
            ),
            "sharp proximal cleavage (NEAT1_1: 1,550x -> 100x) must remain preserved"
        );
    }

    #[test]
    fn all_unstranded_multi_sample_splits_overlapping_genes_on_pooled_two_reads() {
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("unstr_pool.fa");
        let fai_path = tmp.path().join("unstr_pool.fa.fai");
        let mut seq = vec![b'C'; 20_000];
        // Plus gene intron (10_400, 11_200): GT-AG
        seq[10_400..10_402].copy_from_slice(b"GT");
        seq[11_198..11_200].copy_from_slice(b"AG");
        // Overlapping Minus gene intron (10_600, 11_800): CT-AC
        seq[10_600..10_602].copy_from_slice(b"CT");
        seq[11_798..11_800].copy_from_slice(b"AC");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t20000\t6\t20000\t20001").unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 20_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Each unstranded sample contributes only 1 read for the Plus intron and 1 for the Minus intron
        // (2 pooled across samples < per-sample 2), plus overlapping exon coverage across [10_000, 12_200).
        for si in 0..2 {
            let mut r = RnaTileBuilder::new(si);
            let mut jp = test_read(
                chr1,
                vec![(10_000, 10_400), (11_200, 11_500)],
                vec![(10_400, 11_200)],
                vec![100],
                vec![100],
            );
            jp.xs_strand = None;
            r.ingest_read_streaming(&jp, &mut store).unwrap();
            let mut jm = test_read(
                chr1,
                vec![(10_200, 10_600), (11_800, 12_200)],
                vec![(10_600, 11_800)],
                vec![100],
                vec![100],
            );
            jm.xs_strand = None;
            r.ingest_read_streaming(&jm, &mut store).unwrap();
            r.finish_into_store(&mut store).unwrap();
        }

        let mut calib = CohortCalibration::default();
        for si in 0..2 {
            calib.rna.push(RnaCalibration {
                sample_name: format!("u{si}"),
                strand_mode: StrandMode::Unstranded,
                mu_bg: 0.05,
                ..Default::default()
            });
        }

        let tg = store.materialize_tile_group(chr1, &[0, 1], &calib).unwrap();
        let graphs = build_tile_group_splice_graphs(
            &tg,
            &BoundaryOutput::default(),
            &[],
            &calib,
            Some(&fasta),
        );
        assert!(
            graphs.iter().any(|g| g.strand == Strand::Plus),
            "pooled 2-read unstranded Plus junction must resolve Plus locus"
        );
        assert!(
            graphs.iter().any(|g| g.strand == Strand::Minus),
            "pooled 2-read unstranded Minus junction must resolve Minus locus"
        );
    }

    #[test]
    fn low_complexity_repeat_gap_detector_and_minor_exitron_blocking_rules() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 5_000);
        // Build a synthetic sequence with:
        //  [1000..1060): (AT)_30 microsatellite repeat
        //  [2000..2050): high-complexity unique sequence
        //  [3000..3030): 30 bp poly-C homopolymer
        let mut seq = vec![b'G'; 5_000];
        let pat = b"ACGTTGCACTGATGCAATCG";
        for (i, b) in seq.iter_mut().enumerate() {
            *b = pat[i % pat.len()];
        }
        for (i, b) in seq.iter_mut().enumerate().take(1060).skip(1000) {
            *b = if i % 2 == 0 { b'A' } else { b'T' };
        }
        for b in &mut seq[3000..3030] {
            *b = b'C';
        }
        let dir = tempfile::tempdir().unwrap();
        let fa_path = dir.path().join("rep.fa");
        let fai_path = dir.path().join("rep.fa.fai");
        let seq_str = String::from_utf8(seq).unwrap();
        std::fs::write(&fa_path, format!(">chr1\n{seq_str}\n")).unwrap();
        std::fs::write(&fai_path, "chr1\t5000\t6\t5000\t5001\n").unwrap();
        let fasta = FastaStore::open(&fa_path).unwrap();
        fasta.bind_registry(&chrom_reg);

        assert!(is_low_complexity_repeat_gap(Some(&fasta), chr1, 1000, 1060));
        assert!(is_low_complexity_repeat_gap(Some(&fasta), chr1, 3000, 3030));
        assert!(!is_low_complexity_repeat_gap(
            Some(&fasta),
            chr1,
            2000,
            2050
        ));

        // Minor cryptic exitron inside 100x continuous unspliced exon body vs skipping junction
        // spanning a genuinely spliced-out constitutive intron.
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            norm_factor: 10.0,
            ..Default::default()
        });
        let cov_cont: Vec<(u32, u32, f32)> = vec![(500, 2500, 100.0)];
        let sense_slices = [cov_cont.as_slice()];
        let mut jmap: FastHashMap<(u32, u32), Vec<f32>> = FastHashMap::default();
        jmap.insert((1000, 1400), vec![5.0]);
        assert!(is_minor_cryptic_exitron_interval(
            1000,
            1400,
            Strand::Plus,
            &[(1000, 1400)],
            &FastHashSet::default(),
            &jmap,
            &sense_slices,
            &[],
            &calib,
        ));

        // Now add a dominant spliced-out constitutive intron (1000, 1200) with 500x junction
        // (intron cov 100 < 2 * 500): skipping junction (1000, 1400) must NOT be called exitron!
        jmap.insert((1000, 1200), vec![500.0]);
        assert!(!is_minor_cryptic_exitron_interval(
            1000,
            1400,
            Strand::Plus,
            &[(1000, 1200), (1000, 1400)],
            &FastHashSet::default(),
            &jmap,
            &sense_slices,
            &[],
            &calib,
        ));
    }

    #[test]
    fn nested_antisense_se_locus_bg_decontaminates_unstranded_without_touching_divergent_or_spliced(
    ) {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 100_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        // Sample 0 (Unstranded, norm=50): deep 100x host coverage across [5_000, 25_000)
        // Sample 1 (Rf stranded, norm=10):
        //   - Plus host gene (R1Rev -> Plus) at 20x across [5_000, 25_000)
        //   - Nested Minus SE lncRNA (R1Fwd -> Minus) at 15x strictly inside [10_000, 12_000)
        let mut s0 = RnaTileBuilder::new(0);
        for _ in 0..100 {
            s0.ingest_read(&test_read(
                chr1,
                vec![(5_000, 25_000)],
                vec![],
                vec![],
                vec![],
            ));
        }
        s0.finish_into_store(&mut store).unwrap();

        let mut s1 = RnaTileBuilder::new(1);
        for _ in 0..20 {
            let mut host = test_read(chr1, vec![(5_000, 25_000)], vec![], vec![], vec![]);
            host.raw_orient = RawOrient::R1Rev; // Rf -> Plus
            s1.ingest_read(&host);
        }
        for _ in 0..15 {
            let mut lnc = test_read(chr1, vec![(10_000, 12_000)], vec![], vec![], vec![]);
            lnc.raw_orient = RawOrient::R1Fwd; // Rf -> Minus
            s1.ingest_read(&lnc);
        }
        s1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "unstr".to_string(),
            strand_mode: StrandMode::Unstranded,
            mu_bg: 0.0001,
            norm_factor: 50.0,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            sample_name: "rf".to_string(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.0001,
            norm_factor: 10.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let pm = ProjectedStrandSignals::build(&tg, Strand::Minus, &calib, None);

        // Nested Minus SE [10_000, 12_000) must NOT inherit 100x Plus host as unstranded locus_bg!
        let g_nested = build_splice_graph_from_projected_with_excluded_bg(
            &pm,
            chr1,
            10_000,
            12_000,
            None,
            &[],
            &[],
            &calib,
            None,
            &[],
        );
        assert!(
            g_nested.locus_bg_per_sample[0] < 1.0,
            "nested antisense SE unstranded locus_bg should be de-contaminated, got {}",
            g_nested.locus_bg_per_sample[0]
        );
        assert!(
            g_nested.locus_bg_per_sample[1] < 0.01,
            "stranded locus_bg should stay near mu_bg, got {}",
            g_nested.locus_bg_per_sample[1]
        );
    }

    #[test]
    fn bridge_mappability_dips_blocks_splice_boundary_adjacent_3p_utr_extension() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Stranded PE sample with:
        //  - Multi-exon Plus gene intron (2_000, 5_000) terminating right AT span_s = 5_000
        //    (terminal 3' UTR exon [5_000, 8_000)) + downstream island [8_100, 9_500) bridged by
        //    5 stray PE fragments across the 100 bp intergenic gap [8_000, 8_100).
        //  - Truly unspliced Plus lncRNA [20_000, 23_000) + [23_100, 26_000) bridged by 5 PE
        //    fragments across a 100 bp mappability dip [23_000, 23_100).
        let mut s0 = RnaTileBuilder::new(0);
        for _ in 0..20 {
            let mut r = test_read(
                chr1,
                vec![(1_500, 2_000), (5_000, 5_500)],
                vec![(2_000, 5_000)],
                vec![20],
                vec![20],
            );
            r.raw_orient = RawOrient::R1Rev;
            s0.ingest_read(&r);
        }
        for (a, b) in [
            (5_000, 8_000),
            (8_100, 9_500),
            (20_000, 23_000),
            (23_100, 26_000),
        ] {
            for _ in 0..20 {
                let mut r = test_read(chr1, vec![(a, b)], vec![], vec![], vec![]);
                r.raw_orient = RawOrient::R1Rev;
                s0.ingest_read(&r);
            }
        }
        for (p_l, p_r) in [(7_900, 8_150), (22_900, 23_150)] {
            for _ in 0..5 {
                let mut left = test_read(chr1, vec![(p_l, p_l + 50)], vec![], vec![], vec![]);
                left.raw_orient = RawOrient::R1Rev;
                left.is_paired = true;
                left.is_proper_pair = true;
                left.mate_chrom_id = Some(chr1);
                left.mate_start = Some(p_r);
                left.tlen = (p_r + 50 - p_l) as i32;
                s0.ingest_read(&left);
            }
        }
        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rf_pe".to_string(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let pp = ProjectedStrandSignals::build(&tg, Strand::Plus, &calib, None);

        // Simulate terminal 3' UTR span [5_000, 8_000) separated from downstream [8_100, 9_500),
        // alongside unspliced lncRNA [20_000, 23_000) + [23_100, 26_000).
        let mut spans = vec![
            (5_000, 8_000),
            (8_100, 9_500),
            (20_000, 23_000),
            (23_100, 26_000),
        ];
        bridge_mappability_dips(&pp, None, &calib, None, &mut spans);

        assert!(
            spans.contains(&(5_000, 8_000)) && spans.contains(&(8_100, 9_500)),
            "splice-boundary-adjacent 3' UTR [5_000, 8_000) must NOT PE-bridge into [8_100, 9_500): {spans:?}"
        );
        assert!(
            spans.contains(&(20_000, 26_000)),
            "truly unspliced lncRNA PE-bridged 100 bp mappability dip must merge to (20_000, 26_000): {spans:?}"
        );
    }

    #[test]
    fn spliced_3p_utr_cryptic_intron_not_promoted_to_constitutive_exitron() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Spliced multi-exon Plus gene:
        //  - Constitutive intron (2_000, 4_000) with 120 reads, zero intron coverage
        //  - 2-read cryptic 3'-UTR/readthrough intron (4_050, 5_000) only 50 bp downstream,
        //    with 45x flanks and 22x bridge coverage (~49% of flank -> would fail v1.0 55% check,
        //    but WOULD have been falsely promoted by unconditional `is_minor_cryptic_exitron_interval`!)
        // Unspliced Plus lncRNA [22_000, 28_000):
        //  - Identical 2-read cryptic exitron (24_050, 25_000) inside 45x flanks / 22x interior
        //    MUST still be promoted so the unspliced lncRNA stays contiguous!
        let mut s0 = RnaTileBuilder::new(0);
        for _ in 0..120 {
            let mut r = test_read(
                chr1,
                vec![(1_500, 2_000), (4_000, 4_050)],
                vec![(2_000, 4_000)],
                vec![25],
                vec![25],
            );
            r.raw_orient = RawOrient::R1Rev;
            s0.ingest_read(&r);
        }
        for (a, b, depth) in [
            (4_000, 4_050, 45),
            (4_050, 5_000, 22),
            (5_000, 6_000, 45),
            (22_000, 24_050, 45),
            (24_050, 25_000, 22),
            (25_000, 28_000, 45),
        ] {
            for _ in 0..depth {
                let mut r = test_read(chr1, vec![(a, b)], vec![], vec![], vec![]);
                r.raw_orient = RawOrient::R1Rev;
                s0.ingest_read(&r);
            }
        }
        for (d, a) in [(4_050, 5_000), (24_050, 25_000)] {
            for _ in 0..2 {
                let mut r = test_read(
                    chr1,
                    vec![(d - 50, d), (a, a + 50)],
                    vec![(d, a)],
                    vec![25],
                    vec![25],
                );
                r.raw_orient = RawOrient::R1Rev;
                s0.ingest_read(&r);
            }
        }
        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rf_total".to_string(),
            strand_mode: StrandMode::Rf,
            pre_mrna_ratio: 0.15,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let pp = ProjectedStrandSignals::build(&tg, Strand::Plus, &calib, None);

        // Spliced gene: (4_050, 5_000) MUST NOT be kept as a contiguous exon segment!
        let g_spliced = build_splice_graph_from_projected_with_excluded_bg(
            &pp,
            chr1,
            1_500,
            6_000,
            None,
            &[],
            &[],
            &calib,
            None,
            &[],
        );
        assert!(
            !g_spliced
                .exons
                .iter()
                .any(|e| e.start == 4_050 && e.end == 5_000),
            "2-read cryptic 3'-UTR intron (4_050, 5_000) in spliced multi-exon gene must NOT be promoted into constitutive_exitrons: exons={:?}",
            g_spliced
                .exons
                .iter()
                .map(|e| (e.start, e.end))
                .collect::<Vec<_>>()
        );

        // Unspliced lncRNA: (24_050, 25_000) MUST stay bridged as a constitutive exitron!
        let g_unspliced = build_splice_graph_from_projected_with_excluded_bg(
            &pp,
            chr1,
            22_000,
            28_000,
            None,
            &[],
            &[],
            &calib,
            None,
            &[],
        );
        assert!(
            g_unspliced
                .exons
                .iter()
                .any(|e| e.start <= 24_050 && e.end >= 25_000)
                || g_unspliced
                    .exons
                    .iter()
                    .any(|e| e.start == 24_050 && e.end == 25_000),
            "2-read cryptic exitron (24_050, 25_000) in unspliced lncRNA must remain bridged: exons={:?}",
            g_unspliced
                .exons
                .iter()
                .map(|e| (e.start, e.end))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn unspliced_exitron_rebound_acceptor_suppresses_spurious_internal_tss() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 30_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Unspliced continuous 8 kb Plus lncRNA [10_000, 18_000) with a narrow 243-bp cryptic
        // exitron dip (14_000, 14_243): 150x upstream -> 45x dip -> 220x rebound at acceptor
        // 14_243 with 5' read starts and a BoundaryNet TSS peak at 14_243.
        let mut s0 = RnaTileBuilder::new(0);
        for (a, b, depth) in [
            (10_000, 14_000, 150),
            (14_000, 14_243, 45),
            (14_243, 18_000, 220),
        ] {
            for _ in 0..depth {
                let mut r = test_read(chr1, vec![(a, b)], vec![], vec![], vec![]);
                r.raw_orient = RawOrient::R1Rev;
                s0.ingest_read(&r);
            }
        }
        // Cryptic exitron (14_000, 14_243) with 4 reads
        for _ in 0..4 {
            let mut r = test_read(
                chr1,
                vec![(13_950, 14_000), (14_243, 14_293)],
                vec![(14_000, 14_243)],
                vec![25],
                vec![25],
            );
            r.raw_orient = RawOrient::R1Rev;
            s0.ingest_read(&r);
        }
        // Extra 5' read starts right at 14_243 (simulating dip-rebound read pileup)
        for _ in 0..20 {
            let mut r = test_read(chr1, vec![(14_243, 14_343)], vec![], vec![], vec![]);
            r.raw_orient = RawOrient::R1Rev;
            s0.ingest_read(&r);
        }
        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rf_total".to_string(),
            strand_mode: StrandMode::Rf,
            pre_mrna_ratio: 0.15,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let preds = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 10_000,
            end: 18_000,
            bin_size: 100,
            p_tss_coarse: vec![0.0; 80],
            p_tes_coarse: vec![0.0; 80],
            p_ttz_coarse: vec![0.0; 80],
            p_split_coarse: vec![0.0; 80],
            state_probs_coarse: vec![[0.0; 4]; 80],
            refined_tss: vec![(14_243, 0.85)],
            refined_tes: Vec::new(),
            refined_split: Vec::new(),
        };
        let pp = ProjectedStrandSignals::build(&tg, Strand::Plus, &calib, Some(&preds));

        let g = build_splice_graph_from_projected_with_excluded_bg(
            &pp,
            chr1,
            10_000,
            18_000,
            Some(&preds),
            &[],
            &[],
            &calib,
            None,
            &[],
        );
        let rebound_node = g
            .exons
            .iter()
            .find(|e| e.start == 14_243)
            .expect("expected exon node starting at exitron acceptor 14_243");
        assert!(
            !rebound_node.is_tss_candidate,
            "rebound splice-acceptor 14_243 inside continuous unspliced lncRNA must NOT open spurious SOURCE -> node edge"
        );
        assert!(
            !g.edges
                .iter()
                .any(|e| e.kind == EdgeKind::SourceToExon && e.to == rebound_node.id),
            "no SourceToExon edge should enter rebound acceptor 14_243"
        );
    }

    #[test]
    fn trace_cryptic_exitron_in_deep_unspliced_lncrna_suppressed_from_splice_edges() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 40_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Deep 200x continuous unspliced Plus lncRNA [10_000, 18_000) with:
        //  - 1.5%-PSI trace cryptic exitron (11_500, 13_000) (3 reads in 200x body -> 66:1 ratio)
        //  - 8.3%-PSI real alternative splice (15_000, 15_400) (18 reads in 200x body -> 11:1 ratio)
        let mut s0 = RnaTileBuilder::new(0);
        for _ in 0..200 {
            let mut r = test_read(chr1, vec![(10_000, 18_000)], vec![], vec![], vec![]);
            r.raw_orient = RawOrient::R1Rev;
            s0.ingest_read(&r);
        }
        for _ in 0..3 {
            let mut r = test_read(
                chr1,
                vec![(11_450, 11_500), (13_000, 13_050)],
                vec![(11_500, 13_000)],
                vec![25],
                vec![25],
            );
            r.raw_orient = RawOrient::R1Rev;
            s0.ingest_read(&r);
        }
        for _ in 0..18 {
            let mut r = test_read(
                chr1,
                vec![(14_950, 15_000), (15_400, 15_450)],
                vec![(15_000, 15_400)],
                vec![25],
                vec![25],
            );
            r.raw_orient = RawOrient::R1Rev;
            s0.ingest_read(&r);
        }
        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rf_total".to_string(),
            strand_mode: StrandMode::Rf,
            pre_mrna_ratio: 0.15,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let pp = ProjectedStrandSignals::build(&tg, Strand::Plus, &calib, None);

        let g = build_splice_graph_from_projected_with_excluded_bg(
            &pp,
            chr1,
            10_000,
            18_000,
            None,
            &[],
            &[],
            &calib,
            None,
            &[],
        );
        let splice_coords: Vec<(u32, u32)> = g
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Splice)
            .map(|e| (g.exons[e.from].end, g.exons[e.to].start))
            .collect();
        assert!(
            !splice_coords.contains(&(11_500, 13_000)),
            "1.5%-PSI trace cryptic exitron (11_500, 13_000) in 200x unspliced lncRNA must be suppressed from Splice edges: {splice_coords:?}"
        );
        assert!(
            splice_coords.contains(&(15_000, 15_400)),
            "8.3%-PSI alternative splice (15_000, 15_400) must remain preserved as a Splice edge: {splice_coords:?}"
        );

        // When provided as a -G guide intron, even a 1.5%-PSI intron MUST remain preserved!
        let guide = GuideTranscript {
            chrom_id: chr1,
            strand: Strand::Plus,
            start: 10_000,
            end: 18_000,
            exons: vec![(10_000, 11_500), (13_000, 18_000)],
            introns: vec![(11_500, 13_000)],
            reference_id: "G_EXITRON".to_string(),
            ref_gene_name: "MALAT1_SYNTH".to_string(),
        };
        let g_guided = build_splice_graph_from_projected_with_excluded_bg(
            &pp,
            chr1,
            10_000,
            18_000,
            None,
            &[],
            &[guide],
            &calib,
            None,
            &[],
        );
        let guided_splices: Vec<(u32, u32)> = g_guided
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Splice)
            .map(|e| (g_guided.exons[e.from].end, g_guided.exons[e.to].start))
            .collect();
        assert!(
            guided_splices.contains(&(11_500, 13_000)),
            "-G guide intron (11_500, 13_000) must remain preserved: {guided_splices:?}"
        );
    }
}
