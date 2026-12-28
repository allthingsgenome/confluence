//! Locus partitioning and deterministic chimeric gene-fusion splitter.

use crate::types::{
    BoundaryOutput, BoundaryStrandPreds, CohortCalibration, JunctionKey, Strand, StrandMode,
    TileGroup, COARSE_BIN_SIZE,
};

const UNSTRANDED_NEIGHBOR_PAD: u32 = 50;
const MAX_SPLIT_PAIR_SPAN: u32 = 5_000;
const SPLIT_DEDUP_RADIUS: u32 = 200;
const MIN_SPLIT_EDGE_MARGIN: u32 = 100;
const MIN_JUNC_SPLIT_MARGIN: u32 = 50;
const COARSE_REFINED_SPLIT_DEDUP: u32 = 100;
const CONDITION1_VALLEY_RATIO: f64 = 0.25;
const CONDITION1_SINGLE_EXON_VALLEY_RATIO: f64 = 0.10;
const CONDITION1_SINGLE_EXON_ZERO_GAP_BP: u32 = 150;
const COND1_LOCAL_SITE_HALF_SPAN: u32 = 500;
const CONDITION1_SPLICED_MIN_PROB: f32 = 0.65;
const CONDITION2_VALLEY_RATIO: f64 = 0.25;
const CONDITION2_SINGLE_EXON_VALLEY_RATIO: f64 = 0.105;
const CONDITION2_SINGLE_EXON_DEEP_CONTINUOUS_VALLEY_RATIO: f64 = 0.05;
const CONDITION2_SINGLE_EXON_HIGH_CONTIG_RAW_COV: f64 = 10.0;
const CONTINUOUS_NARROW_NOTCH_MIN_RAW_COV: f64 = 25.0;
const CONTINUOUS_NARROW_NOTCH_200BP_RATIO: f64 = 0.15;
const CONDITION2_SINGLE_EXON_ZERO_GAP_BP: u32 = 25;
const CONDITION2_SINGLE_EXON_SPAN_MEAN_RATIO: f64 = 0.45;
const REAL_SPLICED_INTRON_MIN_PSI: f64 = 0.50;
const REAL_SPLICED_INTRON_MIN_FLANK_FRAC: f64 = 0.05;
const UNSPLICED_LOCAL_SPLICED_RADIUS_BP: u32 = 12_000;
const UNSPLICED_LOCAL_MIN_JUNC_VS_FLANK_FRAC: f64 = 0.02;
const MINOR_ALT_SPLICE_MAX_BP: u32 = 400;
const MINOR_ALT_SPLICE_MAX_LOCUS_FRAC: f64 = 0.05;
const MINOR_ALT_SPLICE_MAX_PSI: f64 = 0.75;
const PE_VETO_UNSPLICED_RATIO: f64 = 0.20;
const PE_VETO_UNSPLICED_MIN_RAW: f64 = 3.0;
const PE_VETO_SAMPLE_UNSPLICED_RATIO: f64 = 0.25;
const PE_VETO_SAMPLE_MIN_FLANK: f64 = 4.0;
const PE_VETO_TTZ_OVERRIDE_MIN_RAW: f64 = 5.0;
const PE_VETO_TTZ_OVERRIDE_RATIO: f64 = 0.50;
const CHIMERIC_LONG_JUNC_MIN_BP: u32 = 25_000;
const CHIMERIC_LONG_JUNC_MAX_READS: u32 = 4;
const CHIMERIC_LONG_JUNC_MIN_LOCAL_DEPTH: f64 = 100.0;
const CHIMERIC_LONG_JUNC_MAX_DEPTH_FRAC: f64 = 0.005;
const LONG_UNSPLICED_BRIDGE_BP: u32 = 100_000;
const LONG_BRIDGE_FLANK_WIN: u32 = 200;

type SampleRle = (Vec<(u32, u32, f32)>, f32);

/// Sorted, fusion-split genomic locus ready for `SpliceGraph` construction.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PartitionedLocus {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
}

/// Partitions `tg` into strand-resolved connected components of exons + valid junctions,
/// attaches unstranded reads to overlapping/dominant local strand, and splits unspliced
/// chimeric readthrough bridges.
pub fn partition_and_split_loci(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
) -> Vec<PartitionedLocus> {
    partition_and_split_loci_with_junctions(tg, calib, boundary, None)
}

/// Same as `partition_and_split_loci`, also populating `boundary.split_points_plus` and
/// `boundary.split_points_minus`.
pub fn partition_and_split_loci_mut(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &mut BoundaryOutput,
) -> Vec<PartitionedLocus> {
    let (loci, splits_p, splits_m) = partition_and_split_internal(tg, calib, boundary, None);
    boundary.split_points_plus = splits_p;
    boundary.split_points_minus = splits_m;
    loci
}

/// Variant allowing externally filtered valid splice junctions to be passed in.
pub fn partition_and_split_loci_with_junctions(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
    valid_junctions: Option<&[JunctionKey]>,
) -> Vec<PartitionedLocus> {
    partition_and_split_internal(tg, calib, boundary, valid_junctions).0
}

/// Augmented binary interval tree over sorted `(donor, acceptor, w_all, w_str)` junctions
/// supporting `O(log J)` overlap checks and `O(log J + K_overlap * log J)` window queries.
struct JuncIndex {
    juncs: Vec<(u32, u32, f32, f32)>,
    tree_max_end: Vec<u32>,
}

impl JuncIndex {
    #[cfg(test)]
    fn new(juncs: Vec<(u32, u32, f32)>) -> Self {
        Self::new_with_str(juncs.into_iter().map(|(d, a, w)| (d, a, w, w)).collect())
    }

    fn new_with_str(mut juncs: Vec<(u32, u32, f32, f32)>) -> Self {
        juncs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let n = juncs.len();
        let mut idx = Self {
            juncs,
            tree_max_end: vec![0; n * 4],
        };
        if n > 0 {
            idx.build(1, 0, n - 1);
        }
        idx
    }

    fn build(&mut self, v: usize, l: usize, r: usize) -> u32 {
        let m = if l == r {
            self.juncs[l].1
        } else {
            let mid = l + (r - l) / 2;
            let lm = self.build(v * 2, l, mid);
            let rm = self.build(v * 2 + 1, mid + 1, r);
            lm.max(rm)
        };
        self.tree_max_end[v] = m;
        m
    }

    /// Returns `true` iff any junction overlaps `[qs, qe)` (`d < qe && a > qs`) in `O(log J)`.
    fn has_overlap(&self, qs: u32, qe: u32) -> bool {
        if self.juncs.is_empty() || qs >= qe {
            return false;
        }
        self.has_overlap_node(1, 0, self.juncs.len() - 1, qs, qe)
    }

    fn has_overlap_node(&self, v: usize, l: usize, r: usize, qs: u32, qe: u32) -> bool {
        if self.juncs[l].0 >= qe || self.tree_max_end[v] <= qs {
            return false;
        }
        if self.juncs[r].0 < qe || l == r {
            return true;
        }
        let mid = l + (r - l) / 2;
        self.has_overlap_node(v * 2, l, mid, qs, qe)
            || (self.juncs[mid + 1].0 < qe && self.has_overlap_node(v * 2 + 1, mid + 1, r, qs, qe))
    }

    /// Calls `f(donor, acceptor, w_all, w_str)` for every junction overlapping `[qs, qe)` (`d < qe && a > qs`).
    fn for_each_overlapping<F: FnMut(u32, u32, f32, f32)>(&self, qs: u32, qe: u32, mut f: F) {
        if self.juncs.is_empty() || qs >= qe {
            return;
        }
        self.visit_node(1, 0, self.juncs.len() - 1, qs, qe, &mut f);
    }

    fn visit_node<F: FnMut(u32, u32, f32, f32)>(
        &self,
        v: usize,
        l: usize,
        r: usize,
        qs: u32,
        qe: u32,
        f: &mut F,
    ) {
        if self.juncs[l].0 >= qe || self.tree_max_end[v] <= qs {
            return;
        }
        if l == r {
            let (d, a, w_all, w_str) = self.juncs[l];
            f(d, a, w_all, w_str);
            return;
        }
        let mid = l + (r - l) / 2;
        self.visit_node(v * 2, l, mid, qs, qe, f);
        if self.juncs[mid + 1].0 < qe {
            self.visit_node(v * 2 + 1, mid + 1, r, qs, qe, f);
        }
    }

    fn overlapping_entries(&self, qs: u32, qe: u32) -> Vec<(u32, u32, f32, f32)> {
        let mut out = Vec::new();
        self.for_each_overlapping(qs, qe, |d, a, w_all, w_str| out.push((d, a, w_all, w_str)));
        out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out
    }

    fn overlapping_pairs(&self, qs: u32, qe: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        self.for_each_overlapping(qs, qe, |d, a, _, _| out.push((d, a)));
        out.sort_unstable();
        out
    }
}

fn rle_mean_raw(rle: &[(u32, u32, f32)], start: u32, end: u32) -> f64 {
    if end <= start || rle.is_empty() {
        return 0.0;
    }
    let idx = rle.partition_point(|&(_, e, _)| e <= start);
    let mut area = 0.0_f64;
    for &(s, e, d) in &rle[idx..] {
        if s >= end {
            break;
        }
        let ov_s = s.max(start);
        let ov_e = e.min(end);
        if ov_e > ov_s && d > 0.0 {
            area += ((ov_e - ov_s) as f64) * (d as f64);
        }
    }
    area / ((end - start) as f64)
}

/// Returns `true` iff `(donor, acceptor)` exhibits the signature of an ultra-long RT
/// template-switching chimera connecting two deep continuous exon bodies (e.g. NEAT1->MALAT1):
/// coverage remains high (`>= 50x`, `>= 35%` of outer flank) on the intronic side of BOTH
/// endpoints (no splice drop into an intron!) while junction support is `< 0.5%` of `>= 100x`
/// flanking exon depth. Never rejects genuine long introns whose intronic flanks drop sharply.
fn is_ultra_long_exon_to_exon_chimera(
    rles: &[SampleRle],
    donor: u32,
    acceptor: u32,
    w_raw: f32,
) -> bool {
    let w = w_raw as f64;
    for (rle, _) in rles {
        let d_out = rle_mean_raw(rle, donor.saturating_sub(50), donor);
        let d_in = rle_mean_raw(rle, donor, donor.saturating_add(50));
        let a_in = rle_mean_raw(rle, acceptor.saturating_sub(50), acceptor);
        let a_out = rle_mean_raw(rle, acceptor, acceptor.saturating_add(50));
        let local_depth = d_out.max(a_out);
        if local_depth >= CHIMERIC_LONG_JUNC_MIN_LOCAL_DEPTH
            && d_in >= 50.0
            && a_in >= 50.0
            && d_in >= 0.35 * d_out
            && a_in >= 0.35 * a_out
            && w < CHIMERIC_LONG_JUNC_MAX_DEPTH_FRAC * local_depth
        {
            return true;
        }
    }
    false
}

fn push_coalesced_rle_spans(rle: &[(u32, u32, f32)], out: &mut Vec<(u32, u32)>) {
    let mut cur: Option<(u32, u32)> = None;
    for &(a, b, w) in rle {
        if a >= b || w <= 0.0 {
            continue;
        }
        match &mut cur {
            Some(c) if a <= c.1 => {
                c.1 = c.1.max(b);
            }
            Some(c) => {
                out.push(*c);
                *c = (a, b);
            }
            None => {
                cur = Some((a, b));
            }
        }
    }
    if let Some(c) = cur {
        out.push(c);
    }
}

fn partition_and_split_internal(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
    external_junctions: Option<&[JunctionKey]>,
) -> (Vec<PartitionedLocus>, Vec<u32>, Vec<u32>) {
    let n_rna = calib.num_rna();
    if n_rna == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let mut plus_cov_spans: Vec<(u32, u32)> = Vec::new();
    let mut minus_cov_spans: Vec<(u32, u32)> = Vec::new();
    let mut unstr_cov_spans: Vec<(u32, u32)> = Vec::new();

    let mut plus_rles: Vec<SampleRle> = Vec::with_capacity(n_rna);
    let mut minus_rles: Vec<SampleRle> = Vec::with_capacity(n_rna);
    let mut unstr_rles: Vec<SampleRle> = Vec::new();

    let mut plus_frag_rles: Vec<SampleRle> = Vec::new();
    let mut minus_frag_rles: Vec<SampleRle> = Vec::new();

    let mut plus_juncs: Vec<(u32, u32, f32, f32)> = Vec::new();
    let mut minus_juncs: Vec<(u32, u32, f32, f32)> = Vec::new();
    let mut unstr_juncs: Vec<(u32, u32, f32, f32)> = Vec::new();

    let mut plus_junc_map: std::collections::BTreeMap<(u32, u32), (u32, f32, f32, f32)> =
        std::collections::BTreeMap::new();
    let mut minus_junc_map: std::collections::BTreeMap<(u32, u32), (u32, f32, f32, f32)> =
        std::collections::BTreeMap::new();
    let mut unstr_junc_map: std::collections::BTreeMap<(u32, u32), (u32, f32, f32, f32)> =
        std::collections::BTreeMap::new();

    for s in 0..n_rna {
        let rc = &calib.rna[s];
        let norm_s = rc.norm_factor.max(1.0);
        if rc.strand_mode == StrandMode::Unstranded {
            let (all_cov, _) = tg.rna_sense_antisense_cov(s, Strand::Unstranded, calib);
            push_coalesced_rle_spans(&all_cov, &mut unstr_cov_spans);
            unstr_rles.push((all_cov, norm_s));
        } else {
            let (pc, mc) = tg.rna_sense_antisense_cov(s, Strand::Plus, calib);
            push_coalesced_rle_spans(&pc, &mut plus_cov_spans);
            plus_rles.push((pc, norm_s));

            push_coalesced_rle_spans(&mc, &mut minus_cov_spans);
            minus_rles.push((mc, norm_s));

            let pf = tg.rna_sense_frag_span(s, Strand::Plus, calib);
            if !pf.is_empty() {
                plus_frag_rles.push((pf, norm_s));
            }
            let mf = tg.rna_sense_frag_span(s, Strand::Minus, calib);
            if !mf.is_empty() {
                minus_frag_rles.push((mf, norm_s));
            }
        }

        if external_junctions.is_none() {
            for (jk, st) in tg.rna_resolved_junctions(s, calib) {
                let w = st.total_weight();
                if jk.donor >= jk.acceptor || w <= 0.0 || st.read_count == 0 {
                    continue;
                }
                let target = match jk.strand {
                    Strand::Plus => &mut plus_junc_map,
                    Strand::Minus => &mut minus_junc_map,
                    Strand::Unstranded => &mut unstr_junc_map,
                };
                let entry = target
                    .entry((jk.donor, jk.acceptor))
                    .or_insert((0, 0.0, 0.0, 0.0));
                entry.0 = entry.0.saturating_add(st.read_count);
                entry.1 += w / norm_s;
                entry.2 += w;
                if rc.strand_mode != StrandMode::Unstranded {
                    entry.3 += w / norm_s;
                }
            }
        }
    }

    if external_junctions.is_none() {
        for (map, dst, cov_rles) in [
            (plus_junc_map, &mut plus_juncs, plus_rles.as_slice()),
            (minus_junc_map, &mut minus_juncs, minus_rles.as_slice()),
            (unstr_junc_map, &mut unstr_juncs, unstr_rles.as_slice()),
        ] {
            for ((d, a), (rcnt, w_norm, w_raw, w_norm_str)) in map {
                let ilen = a - d;
                let min_reads = if ilen > 50_000 {
                    3
                } else if ilen > 2_000 || (n_rna >= 2 && w_norm < 0.25) {
                    2
                } else {
                    1
                };
                if rcnt < min_reads {
                    continue;
                }
                // Reject ultra-long, ultra-low-fraction exon-to-exon chimeric mapping artifacts
                // (e.g., 3-read 74 kb NEAT1->MALAT1 chimeras at <0.5% of >=100x continuous exon
                // depth on both sides of donor and acceptor) without dropping real long introns.
                if ilen > CHIMERIC_LONG_JUNC_MIN_BP
                    && rcnt <= CHIMERIC_LONG_JUNC_MAX_READS
                    && is_ultra_long_exon_to_exon_chimera(cov_rles, d, a, w_raw)
                {
                    continue;
                }
                dst.push((d, a, w_norm, w_norm_str));
            }
        }
    }

    if let Some(ext_j) = external_junctions {
        for jk in ext_j {
            if jk.donor >= jk.acceptor {
                continue;
            }
            match jk.strand {
                Strand::Plus => plus_juncs.push((jk.donor, jk.acceptor, 1.0, 1.0)),
                Strand::Minus => minus_juncs.push((jk.donor, jk.acceptor, 1.0, 1.0)),
                Strand::Unstranded => unstr_juncs.push((jk.donor, jk.acceptor, 1.0, 0.0)),
            }
        }
    }

    // Build initial stranded connected components (exons + junctions)
    let mut plus_spans_all = plus_cov_spans;
    for &(d, a, _, _) in &plus_juncs {
        plus_spans_all.push((d, a));
    }
    let plus_comps = merge_connected_intervals(plus_spans_all);

    let mut minus_spans_all = minus_cov_spans;
    for &(d, a, _, _) in &minus_juncs {
        minus_spans_all.push((d, a));
    }
    let minus_comps = merge_connected_intervals(minus_spans_all);

    // Build sorted junction indices for O(log J + K_overlap) queries
    unstr_juncs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let plus_junc_idx_init = JuncIndex::new_with_str(plus_juncs.clone());
    let minus_junc_idx_init = JuncIndex::new_with_str(minus_juncs.clone());

    // Build unstranded connected components and assign to overlapping/dominant local strand if available
    let mut unstr_spans_all = unstr_cov_spans;
    for &(d, a, _, _) in &unstr_juncs {
        unstr_spans_all.push((d, a));
    }
    let unstr_comps = merge_connected_intervals(unstr_spans_all);

    let mut final_unstr_comps: Vec<(u32, u32)> = Vec::new();
    let mut plus_extra_rles: Vec<(u32, u32)> = Vec::new();
    let mut minus_extra_rles: Vec<(u32, u32)> = Vec::new();

    for (us, ue) in unstr_comps {
        let p_ov =
            stranded_evidence_in_window(us, ue, &plus_comps, &plus_rles, &plus_junc_idx_init, 0);
        let m_ov =
            stranded_evidence_in_window(us, ue, &minus_comps, &minus_rles, &minus_junc_idx_init, 0);

        let (p_ev, m_ev) = if p_ov > 0.0 || m_ov > 0.0 {
            (p_ov, m_ov)
        } else {
            (
                stranded_evidence_in_window(
                    us,
                    ue,
                    &plus_comps,
                    &plus_rles,
                    &plus_junc_idx_init,
                    UNSTRANDED_NEIGHBOR_PAD,
                ),
                stranded_evidence_in_window(
                    us,
                    ue,
                    &minus_comps,
                    &minus_rles,
                    &minus_junc_idx_init,
                    UNSTRANDED_NEIGHBOR_PAD,
                ),
            )
        };

        if p_ev > m_ev && p_ev > 0.0 {
            plus_extra_rles.push((us, ue));
            let j_lo = unstr_juncs.partition_point(|&(d, _, _, _)| d < us);
            for &(d, a, w_all, w_str) in &unstr_juncs[j_lo..] {
                if d >= ue {
                    break;
                }
                if a <= ue {
                    plus_juncs.push((d, a, w_all, w_str));
                }
            }
        } else if m_ev > p_ev && m_ev > 0.0 {
            minus_extra_rles.push((us, ue));
            let j_lo = unstr_juncs.partition_point(|&(d, _, _, _)| d < us);
            for &(d, a, w_all, w_str) in &unstr_juncs[j_lo..] {
                if d >= ue {
                    break;
                }
                if a <= ue {
                    minus_juncs.push((d, a, w_all, w_str));
                }
            }
        } else {
            final_unstr_comps.push((us, ue));
        }
    }

    plus_extra_rles.sort_unstable();
    minus_extra_rles.sort_unstable();

    // Re-merge Plus and Minus components after attaching unstranded intervals
    let plus_loci = if plus_extra_rles.is_empty() {
        plus_comps
    } else {
        let mut plus_all = plus_comps;
        plus_all.extend_from_slice(&plus_extra_rles);
        merge_connected_intervals(plus_all)
    };
    let plus_junc_idx = JuncIndex::new_with_str(plus_juncs);

    let minus_loci = if minus_extra_rles.is_empty() {
        minus_comps
    } else {
        let mut minus_all = minus_comps;
        minus_all.extend_from_slice(&minus_extra_rles);
        merge_connected_intervals(minus_all)
    };
    let minus_junc_idx = JuncIndex::new_with_str(minus_juncs);
    let unstr_junc_idx = JuncIndex::new_with_str(unstr_juncs);

    // Split unspliced bridges per strand
    let mut out_loci: Vec<PartitionedLocus> = Vec::new();
    let mut all_splits_plus: Vec<u32> = Vec::new();
    let mut all_splits_minus: Vec<u32> = Vec::new();

    for (ls, le) in plus_loci {
        let local_extra = slice_overlapping_spans(&plus_extra_rles, ls, le);
        let splits = find_locus_splits_with_frags(
            ls,
            le,
            Strand::Plus,
            boundary.plus.as_ref(),
            &plus_junc_idx,
            &plus_rles,
            &unstr_rles,
            &plus_frag_rles,
            local_extra,
            n_rna,
        );
        emit_split_sub_loci(tg.chrom_id, ls, le, Strand::Plus, &splits, &mut out_loci);
        all_splits_plus.extend(splits);
    }

    for (ls, le) in minus_loci {
        let local_extra = slice_overlapping_spans(&minus_extra_rles, ls, le);
        let splits = find_locus_splits_with_frags(
            ls,
            le,
            Strand::Minus,
            boundary.minus.as_ref(),
            &minus_junc_idx,
            &minus_rles,
            &unstr_rles,
            &minus_frag_rles,
            local_extra,
            n_rna,
        );
        emit_split_sub_loci(tg.chrom_id, ls, le, Strand::Minus, &splits, &mut out_loci);
        all_splits_minus.extend(splits);
    }

    for (ls, le) in final_unstr_comps {
        let splits = find_unstranded_locus_splits(
            ls,
            le,
            boundary.plus.as_ref(),
            boundary.minus.as_ref(),
            &unstr_junc_idx,
            &plus_junc_idx,
            &minus_junc_idx,
            &unstr_rles,
            n_rna,
        );
        emit_split_sub_loci(
            tg.chrom_id,
            ls,
            le,
            Strand::Unstranded,
            &splits,
            &mut out_loci,
        );
        for &sp in &splits {
            if !plus_junc_idx.has_overlap(
                sp.saturating_sub(MIN_JUNC_SPLIT_MARGIN),
                sp.saturating_add(MIN_JUNC_SPLIT_MARGIN),
            ) {
                all_splits_plus.push(sp);
            }
            if !minus_junc_idx.has_overlap(
                sp.saturating_sub(MIN_JUNC_SPLIT_MARGIN),
                sp.saturating_add(MIN_JUNC_SPLIT_MARGIN),
            ) {
                all_splits_minus.push(sp);
            }
        }
    }

    out_loci.sort();
    all_splits_plus.sort_unstable();
    all_splits_plus.dedup();
    all_splits_minus.sort_unstable();
    all_splits_minus.dedup();

    (out_loci, all_splits_plus, all_splits_minus)
}

fn merge_connected_intervals(mut spans: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    spans.retain(|&(a, b)| a < b);
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn slice_overlapping_spans(spans: &[(u32, u32)], qs: u32, qe: u32) -> &[(u32, u32)] {
    if spans.is_empty() || qs >= qe {
        return &[];
    }
    let lo = spans.partition_point(|&(_, e)| e <= qs);
    let hi = lo + spans[lo..].partition_point(|&(s, _)| s < qe);
    &spans[lo..hi]
}

fn stranded_evidence_in_window(
    ws: u32,
    we: u32,
    comps: &[(u32, u32)],
    rles: &[SampleRle],
    junc_idx: &JuncIndex,
    pad: u32,
) -> f64 {
    let qs = ws.saturating_sub(pad);
    let qe = we.saturating_add(pad);
    let ci = comps.partition_point(|&(_, ce)| ce <= qs);
    let overlaps_comp = ci < comps.len() && comps[ci].0 < qe;
    if !overlaps_comp {
        return 0.0;
    }

    let mut score = 0.0_f64;
    for (rle, norm) in rles {
        let idx = rle.partition_point(|&(_, e, _)| e <= qs);
        for &(s, e, d) in &rle[idx..] {
            if s >= qe {
                break;
            }
            let ov = e.min(qe) - s.max(qs);
            score += ((ov as f64) * (d as f64)) / (*norm as f64);
        }
    }
    junc_idx.for_each_overlapping(qs, qe, |_, _, w, _| {
        score += (w as f64) * 50.0;
    });
    score
}

fn merge_closed_intervals(mut spans: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

#[inline]
fn contains_closed(spans: &[(u32, u32)], x: u32) -> bool {
    let idx = spans.partition_point(|&(_, e)| e < x);
    idx < spans.len() && spans[idx].0 <= x
}

/// Pooled, sample-normalized mean coverage track over `[loc_start, loc_end)` with prefix sums
/// for `O(log R)` exact point and range mean-coverage queries.
struct PooledRle {
    segs: Vec<(u32, u32, f64)>,
    prefix_area: Vec<f64>,
}

impl PooledRle {
    fn build(
        loc_start: u32,
        loc_end: u32,
        strand_rles: &[SampleRle],
        unstr_rles: &[SampleRle],
        attached_unstr_spans: &[(u32, u32)],
        n_rna: usize,
    ) -> Self {
        let denom = n_rna.max(1) as f64;
        let mut events: Vec<(u32, f64, i32)> = Vec::new();
        for (rle, norm) in strand_rles {
            let scale = (*norm as f64) * denom;
            let idx = rle.partition_point(|&(_, e, _)| e <= loc_start);
            for &(s, e, d) in &rle[idx..] {
                if s >= loc_end {
                    break;
                }
                if d <= 0.0 {
                    continue;
                }
                let cs = s.max(loc_start);
                let ce = e.min(loc_end);
                if cs < ce {
                    let v = (d as f64) / scale;
                    events.push((cs, v, 1));
                    events.push((ce, -v, -1));
                }
            }
        }
        for &(us, ue) in attached_unstr_spans {
            let qs = us.max(loc_start);
            let qe = ue.min(loc_end);
            if qs >= qe {
                continue;
            }
            for (rle, norm) in unstr_rles {
                let scale = (*norm as f64) * denom;
                let idx = rle.partition_point(|&(_, e, _)| e <= qs);
                for &(s, e, d) in &rle[idx..] {
                    if s >= qe {
                        break;
                    }
                    if d <= 0.0 {
                        continue;
                    }
                    let cs = s.max(qs);
                    let ce = e.min(qe);
                    if cs < ce {
                        let v = (d as f64) / scale;
                        events.push((cs, v, 1));
                        events.push((ce, -v, -1));
                    }
                }
            }
        }
        events.sort_unstable_by_key(|&(p, _, _)| p);
        let mut segs: Vec<(u32, u32, f64)> = Vec::new();
        let mut i = 0;
        let mut cur_pos = loc_start;
        let mut cur_cov = 0.0_f64;
        let mut active_cnt: i32 = 0;
        while i < events.len() {
            let p = events[i].0;
            if p > cur_pos && active_cnt > 0 && cur_cov > 0.0 {
                segs.push((cur_pos, p, cur_cov));
            }
            cur_pos = p;
            while i < events.len() && events[i].0 == p {
                cur_cov += events[i].1;
                active_cnt += events[i].2;
                i += 1;
            }
            if active_cnt <= 0 {
                active_cnt = 0;
                cur_cov = 0.0;
            } else if cur_cov < 0.0 {
                cur_cov = 0.0;
            }
        }
        let mut prefix_area = Vec::with_capacity(segs.len() + 1);
        prefix_area.push(0.0);
        let mut acc = 0.0_f64;
        for &(s, e, c) in &segs {
            acc += ((e - s) as f64) * c;
            prefix_area.push(acc);
        }
        Self { segs, prefix_area }
    }

    fn build_raw_sum(
        loc_start: u32,
        loc_end: u32,
        strand_rles: &[SampleRle],
        unstr_rles: &[SampleRle],
        attached_unstr_spans: &[(u32, u32)],
    ) -> Self {
        let mut events: Vec<(u32, f64, i32)> = Vec::new();
        for (rle, _) in strand_rles {
            let idx = rle.partition_point(|&(_, e, _)| e <= loc_start);
            for &(s, e, d) in &rle[idx..] {
                if s >= loc_end {
                    break;
                }
                if d <= 0.0 {
                    continue;
                }
                let cs = s.max(loc_start);
                let ce = e.min(loc_end);
                if cs < ce {
                    let v = d as f64;
                    events.push((cs, v, 1));
                    events.push((ce, -v, -1));
                }
            }
        }
        for &(us, ue) in attached_unstr_spans {
            let qs = us.max(loc_start);
            let qe = ue.min(loc_end);
            if qs >= qe {
                continue;
            }
            for (rle, _) in unstr_rles {
                let idx = rle.partition_point(|&(_, e, _)| e <= qs);
                for &(s, e, d) in &rle[idx..] {
                    if s >= qe {
                        break;
                    }
                    if d <= 0.0 {
                        continue;
                    }
                    let cs = s.max(qs);
                    let ce = e.min(qe);
                    if cs < ce {
                        let v = d as f64;
                        events.push((cs, v, 1));
                        events.push((ce, -v, -1));
                    }
                }
            }
        }
        events.sort_unstable_by_key(|&(p, _, _)| p);
        let mut segs: Vec<(u32, u32, f64)> = Vec::new();
        let mut i = 0;
        let mut cur_pos = loc_start;
        let mut cur_cov = 0.0_f64;
        let mut active_cnt: i32 = 0;
        while i < events.len() {
            let p = events[i].0;
            if p > cur_pos && active_cnt > 0 && cur_cov > 0.0 {
                segs.push((cur_pos, p, cur_cov));
            }
            cur_pos = p;
            while i < events.len() && events[i].0 == p {
                cur_cov += events[i].1;
                active_cnt += events[i].2;
                i += 1;
            }
            if active_cnt <= 0 {
                active_cnt = 0;
                cur_cov = 0.0;
            } else if cur_cov < 0.0 {
                cur_cov = 0.0;
            }
        }
        let mut prefix_area = Vec::with_capacity(segs.len() + 1);
        prefix_area.push(0.0);
        let mut acc = 0.0_f64;
        for &(s, e, c) in &segs {
            acc += ((e - s) as f64) * c;
            prefix_area.push(acc);
        }
        Self { segs, prefix_area }
    }

    #[inline]
    fn cov_at(&self, pos: u32) -> f64 {
        let idx = self.segs.partition_point(|&(_, e, _)| e <= pos);
        if let Some(&(s, e, c)) = self.segs.get(idx) {
            if pos >= s && pos < e {
                return c;
            }
        }
        0.0
    }

    #[inline]
    fn area_up_to(&self, x: u32) -> f64 {
        let i = self.segs.partition_point(|&(s, _, _)| s < x);
        if i == 0 {
            return 0.0;
        }
        let (s, e, c) = self.segs[i - 1];
        if x >= e {
            self.prefix_area[i]
        } else {
            self.prefix_area[i - 1] + ((x - s) as f64) * c
        }
    }

    #[inline]
    fn mean_cov(&self, start: u32, end: u32) -> f64 {
        if start >= end {
            return 0.0;
        }
        (self.area_up_to(end) - self.area_up_to(start)) / ((end - start) as f64)
    }

    #[inline]
    fn has_zero_gap(&self, ws: u32, we: u32, min_gap_bp: u32) -> bool {
        if we.saturating_sub(ws) < min_gap_bp {
            return false;
        }
        let mut cur = ws;
        let idx = self.segs.partition_point(|&(_, e, _)| e <= ws);
        for &(s, e, _) in &self.segs[idx..] {
            if s >= we {
                break;
            }
            if s > cur && s - cur >= min_gap_bp {
                return true;
            }
            cur = cur.max(e);
            if cur >= we {
                return false;
            }
        }
        we.saturating_sub(cur) >= min_gap_bp
    }
}

#[inline]
fn has_site_at_or_above_in_window(
    refined: &[(u32, f32)],
    coarse: &[f32],
    preds: &BoundaryStrandPreds,
    win_start: u32,
    win_end: u32,
    min_prob: f32,
) -> bool {
    if win_start > win_end {
        return false;
    }
    let r_lo = refined.partition_point(|&(p, _)| p < win_start);
    if refined[r_lo..]
        .iter()
        .take_while(|&&(pos, _)| pos <= win_end)
        .any(|&(_, p)| p >= min_prob)
    {
        return true;
    }
    let bin_sz = preds.bin_size.max(1);
    if !coarse.is_empty() && win_end >= preds.start {
        let b_lo = (win_start.saturating_sub(preds.start) / bin_sz) as usize;
        let b_hi =
            (((win_end - preds.start) / bin_sz) as usize).min(coarse.len().saturating_sub(1));
        for (b, &p) in coarse.iter().enumerate().take(b_hi + 1).skip(b_lo) {
            if p >= min_prob {
                let pos = preds.start + (b as u32) * bin_sz + bin_sz / 2;
                if pos >= win_start && pos <= win_end {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn has_cond1_in_preds(
    preds: &BoundaryStrandPreds,
    loc_start: u32,
    loc_end: u32,
    in_interior: &impl Fn(u32) -> bool,
) -> bool {
    let r_lo_split = preds
        .refined_split
        .partition_point(|&(p, _)| p <= loc_start);
    if preds.refined_split[r_lo_split..]
        .iter()
        .take_while(|&&(pos, _)| pos < loc_end)
        .any(|&(pos, p)| p > 0.5 && in_interior(pos))
    {
        return true;
    }

    let bin_sz = preds.bin_size.max(1);
    if loc_end > preds.start {
        let b_lo = (loc_start.saturating_sub(preds.start) / bin_sz) as usize;
        let b_hi_excl =
            (((loc_end - 1 - preds.start) / bin_sz) as usize + 1).min(preds.p_split_coarse.len());
        if b_lo < b_hi_excl {
            return preds.p_split_coarse[b_lo..b_hi_excl]
                .iter()
                .any(|&p| p > 0.5);
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn collect_cond1_splits_from_preds(
    preds: &BoundaryStrandPreds,
    loc_start: u32,
    loc_end: u32,
    cond1_min_prob: f32,
    in_interior: &impl Fn(u32) -> bool,
    protected_spans: &[(u32, u32)],
    passes_cond1_gate: &impl Fn(u32) -> bool,
    pool: &PooledRle,
    raw_splits: &mut Vec<(u32, f64)>,
) {
    let r_lo_split = preds
        .refined_split
        .partition_point(|&(p, _)| p <= loc_start);
    let mut refined_split_positions: Vec<u32> = Vec::new();
    for &(pos, p) in &preds.refined_split[r_lo_split..] {
        if pos >= loc_end {
            break;
        }
        if p > 0.5
            && p >= cond1_min_prob
            && in_interior(pos)
            && !contains_closed(protected_spans, pos)
            && passes_cond1_gate(pos)
        {
            let c_here = pool.cov_at(pos);
            raw_splits.push((pos, c_here));
            refined_split_positions.push(pos);
        }
    }
    refined_split_positions.sort_unstable();

    let bin_sz = preds.bin_size.max(1);
    if loc_end > preds.start {
        let b_lo = (loc_start.saturating_sub(preds.start) / bin_sz) as usize;
        let b_hi_excl =
            (((loc_end - 1 - preds.start) / bin_sz) as usize + 1).min(preds.p_split_coarse.len());
        if b_lo < b_hi_excl {
            let b_hi = b_hi_excl - 1;
            let mut b = b_lo;
            while b <= b_hi {
                if preds.p_split_coarse[b] > 0.5 {
                    let mut best_b = b;
                    let mut best_p = preds.p_split_coarse[b];
                    let mut j = b + 1;
                    while j <= b_hi && preds.p_split_coarse[j] > 0.5 {
                        if preds.p_split_coarse[j] > best_p {
                            best_p = preds.p_split_coarse[j];
                            best_b = j;
                        }
                        j += 1;
                    }
                    let x = preds.start + (best_b as u32) * bin_sz + bin_sz / 2;
                    let rp_idx = refined_split_positions
                        .partition_point(|&rp| rp < x.saturating_sub(COARSE_REFINED_SPLIT_DEDUP));
                    let near_refined = rp_idx < refined_split_positions.len()
                        && refined_split_positions[rp_idx]
                            <= x.saturating_add(COARSE_REFINED_SPLIT_DEDUP);
                    if best_p >= cond1_min_prob
                        && !near_refined
                        && in_interior(x)
                        && !contains_closed(protected_spans, x)
                        && passes_cond1_gate(x)
                    {
                        let c_here = pool.cov_at(x);
                        raw_splits.push((x, c_here));
                    }
                    b = j;
                } else {
                    b += 1;
                }
            }
        }
    }
}

fn dedup_splits(raw_splits: &mut [(u32, f64)]) -> Vec<u32> {
    if raw_splits.is_empty() {
        return Vec::new();
    }
    // Deduplicate nearby splits keeping lowest coverage valley (tie-break: smaller coordinate)
    raw_splits.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let mut kept: Vec<u32> = Vec::new();
    for &(x, _) in raw_splits.iter() {
        if kept.iter().all(|&kx| kx.abs_diff(x) >= SPLIT_DEDUP_RADIUS) {
            kept.push(x);
        }
    }
    kept.sort_unstable();
    kept
}

fn max_window_mean_in_range(pool: &PooledRle, rs: u32, re: u32, win_len: u32) -> f64 {
    if rs >= re {
        return 0.0;
    }
    if re - rs <= win_len {
        return pool.mean_cov(rs, re);
    }
    let mut best = pool
        .mean_cov(rs, rs + win_len)
        .max(pool.mean_cov(re - win_len, re));
    let s_idx = pool.segs.partition_point(|&(_, e, _)| e <= rs);
    for &(s, e, c) in &pool.segs[s_idx..] {
        if s >= re {
            break;
        }
        if c <= best {
            continue;
        }
        let cs = s.max(rs);
        let ce = e.min(re);
        if cs >= ce {
            continue;
        }
        let m1 = pool.mean_cov(cs, cs.saturating_add(win_len).min(re));
        let m2 = pool.mean_cov(ce.saturating_sub(win_len).max(rs), ce);
        let mid = cs + (ce - cs) / 2;
        let half = win_len / 2;
        let m3 = pool.mean_cov(
            mid.saturating_sub(half).max(rs),
            mid.saturating_add(win_len - half).min(re),
        );
        best = best.max(m1).max(m2).max(m3);
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn split_long_unspliced_bridges(
    loc_start: u32,
    loc_end: u32,
    protected_spans: &[(u32, u32)],
    junc_closed_spans: &[(u32, u32)],
    pool: &PooledRle,
    in_interior: &impl Fn(u32) -> bool,
    raw_splits: &mut Vec<(u32, f64)>,
) {
    if loc_end.saturating_sub(loc_start) <= LONG_UNSPLICED_BRIDGE_BP {
        return;
    }

    let mut existing_splits = dedup_splits(raw_splits);
    let mut unprotected: Vec<(u32, u32)> = Vec::new();
    let mut cur = loc_start;
    for &(ps, pe) in protected_spans {
        if ps > cur {
            unprotected.push((cur, ps.min(loc_end)));
        }
        cur = cur.max(pe.saturating_add(1));
        if cur >= loc_end {
            break;
        }
    }
    if cur < loc_end {
        unprotected.push((cur, loc_end));
    }

    let mut stack: Vec<(u32, u32, u32, u32)> = Vec::new();
    for (us, ue) in unprotected {
        if ue.saturating_sub(us) <= LONG_UNSPLICED_BRIDGE_BP {
            continue;
        }
        let mut s_cur = us;
        let idx = existing_splits.partition_point(|&sp| sp <= us);
        for &sp in &existing_splits[idx..] {
            if sp >= ue {
                break;
            }
            if sp.saturating_sub(s_cur) > LONG_UNSPLICED_BRIDGE_BP {
                let lb = existing_splits
                    .partition_point(|&x| x <= s_cur)
                    .checked_sub(1)
                    .map(|i| existing_splits[i])
                    .unwrap_or(loc_start);
                stack.push((s_cur, sp, lb, sp));
            }
            s_cur = sp;
        }
        if ue.saturating_sub(s_cur) > LONG_UNSPLICED_BRIDGE_BP {
            let lb = existing_splits
                .partition_point(|&x| x <= s_cur)
                .checked_sub(1)
                .map(|i| existing_splits[i])
                .unwrap_or(loc_start);
            let rb = existing_splits
                .get(existing_splits.partition_point(|&x| x < ue))
                .copied()
                .unwrap_or(loc_end);
            stack.push((s_cur, ue, lb, rb));
        }
    }

    let mut pts_scratch: Vec<u32> = Vec::new();
    let mut iters = 0usize;
    while let Some((s, e, lb, rb)) = stack.pop() {
        iters += 1;
        if iters > 128 {
            break;
        }
        if e.saturating_sub(s) <= LONG_UNSPLICED_BRIDGE_BP
            || e < s.saturating_add(2 * MIN_SPLIT_EDGE_MARGIN)
        {
            continue;
        }
        let qs = s.saturating_add(MIN_SPLIT_EDGE_MARGIN).saturating_sub(1);
        let qe = e.saturating_sub(MIN_SPLIT_EDGE_MARGIN).saturating_add(1);
        if qs + 1 >= qe {
            continue;
        }
        let Some((vx, _)) =
            find_min_cov_valley_pooled(qs, qe, junc_closed_spans, pool, &mut pts_scratch)
        else {
            continue;
        };
        if vx <= s
            || vx >= e
            || !in_interior(vx)
            || contains_closed(protected_spans, vx)
            || contains_closed(junc_closed_spans, vx)
            || existing_splits
                .iter()
                .any(|&kx| kx.abs_diff(vx) < SPLIT_DEDUP_RADIUS)
        {
            continue;
        }
        let valley_mean = pool.mean_cov(
            vx.saturating_sub(25).max(loc_start),
            vx.saturating_add(25).min(loc_end),
        );
        let left_flank = max_window_mean_in_range(pool, lb, vx, LONG_BRIDGE_FLANK_WIN);
        let right_flank = max_window_mean_in_range(pool, vx, rb, LONG_BRIDGE_FLANK_WIN);
        let flank_min = left_flank.min(right_flank);
        if flank_min > 0.0 && valley_mean < CONDITION1_VALLEY_RATIO * flank_min {
            raw_splits.push((vx, valley_mean));
            existing_splits.push(vx);
            existing_splits.sort_unstable();
            if vx.saturating_sub(s) > LONG_UNSPLICED_BRIDGE_BP {
                stack.push((s, vx, lb, vx));
            }
            if e.saturating_sub(vx) > LONG_UNSPLICED_BRIDGE_BP {
                stack.push((vx, e, vx, rb));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn find_unstranded_locus_splits(
    loc_start: u32,
    loc_end: u32,
    plus_preds: Option<&BoundaryStrandPreds>,
    minus_preds: Option<&BoundaryStrandPreds>,
    unstr_junc_idx: &JuncIndex,
    plus_junc_idx: &JuncIndex,
    minus_junc_idx: &JuncIndex,
    unstr_rles: &[SampleRle],
    n_rna: usize,
) -> Vec<u32> {
    if plus_preds.is_none() && minus_preds.is_none() {
        return Vec::new();
    }
    if loc_end < loc_start.saturating_add(2 * MIN_SPLIT_EDGE_MARGIN) {
        return Vec::new();
    }

    let in_interior = |x: u32| -> bool {
        x >= loc_start.saturating_add(MIN_SPLIT_EDGE_MARGIN)
            && x.saturating_add(MIN_SPLIT_EDGE_MARGIN) <= loc_end
    };

    let has_cond1 = plus_preds
        .map(|p| has_cond1_in_preds(p, loc_start, loc_end, &in_interior))
        .unwrap_or(false)
        || minus_preds
            .map(|p| has_cond1_in_preds(p, loc_start, loc_end, &in_interior))
            .unwrap_or(false);

    // Condition 2 boundary candidates across Plus & Minus:
    // - Upstream-end (left_sites): TES+ (Plus) and TSS- (Minus)
    // - Downstream-start (right_sites): TSS+ (Plus) and TES- (Minus)
    // Covers tandem (TES+, TSS+) & (TSS-, TES-), convergent (TES+, TES-), and divergent (TSS-, TSS+).
    let mut left_sites: Vec<u32> = Vec::new();
    if let Some(pp) = plus_preds {
        left_sites.extend(collect_sites_above_half(
            &pp.refined_tes,
            &pp.p_tes_coarse,
            pp,
            loc_start,
            loc_end,
        ));
    }
    if let Some(mp) = minus_preds {
        left_sites.extend(collect_sites_above_half(
            &mp.refined_tss,
            &mp.p_tss_coarse,
            mp,
            loc_start,
            loc_end,
        ));
    }
    left_sites.sort_unstable();
    left_sites.dedup();

    let mut right_sites: Vec<u32> = Vec::new();
    if !left_sites.is_empty() {
        if let Some(pp) = plus_preds {
            right_sites.extend(collect_sites_above_half(
                &pp.refined_tss,
                &pp.p_tss_coarse,
                pp,
                loc_start,
                loc_end,
            ));
        }
        if let Some(mp) = minus_preds {
            right_sites.extend(collect_sites_above_half(
                &mp.refined_tes,
                &mp.p_tes_coarse,
                mp,
                loc_start,
                loc_end,
            ));
        }
        right_sites.sort_unstable();
        right_sites.dedup();
    }

    let is_long_locus = loc_end.saturating_sub(loc_start) > LONG_UNSPLICED_BRIDGE_BP;
    if !is_long_locus && !has_cond1 && (left_sites.is_empty() || right_sites.is_empty()) {
        return Vec::new();
    }

    let mut locus_juncs = unstr_junc_idx.overlapping_pairs(loc_start, loc_end);
    locus_juncs.extend(plus_junc_idx.overlapping_pairs(loc_start, loc_end));
    locus_juncs.extend(minus_junc_idx.overlapping_pairs(loc_start, loc_end));
    if !plus_junc_idx.juncs.is_empty() || !minus_junc_idx.juncs.is_empty() {
        locus_juncs.sort_unstable();
        locus_juncs.dedup();
    }

    let protected_spans = merge_closed_intervals(
        locus_juncs
            .iter()
            .map(|&(d, a)| {
                (
                    d.saturating_sub(MIN_JUNC_SPLIT_MARGIN),
                    a.saturating_add(MIN_JUNC_SPLIT_MARGIN),
                )
            })
            .collect(),
    );
    let junc_closed_spans = merge_closed_intervals(locus_juncs.clone());

    let pool = PooledRle::build(loc_start, loc_end, unstr_rles, &[], &[], n_rna);
    let mean_cov_win =
        |ws: u32, we: u32| -> f64 { pool.mean_cov(ws.max(loc_start), we.min(loc_end)) };

    let mut raw_splits: Vec<(u32, f64)> = Vec::new();
    let cond1_min_prob = if locus_juncs.is_empty() {
        0.5_f32
    } else {
        CONDITION1_SPLICED_MIN_PROB
    };

    let passes_cond1_gate = |pos: u32| -> bool {
        let bridge_mean = mean_cov_win(pos.saturating_sub(25), pos.saturating_add(25));
        let left_mean = mean_cov_win(pos.saturating_sub(250), pos.saturating_sub(25));
        let right_mean = mean_cov_win(pos.saturating_add(25), pos.saturating_add(250));
        let flank_min = left_mean.min(right_mean);
        flank_min > 0.0 && bridge_mean < CONDITION1_VALLEY_RATIO * flank_min
    };

    if has_cond1 {
        if let Some(pp) = plus_preds {
            collect_cond1_splits_from_preds(
                pp,
                loc_start,
                loc_end,
                cond1_min_prob,
                &in_interior,
                &protected_spans,
                &passes_cond1_gate,
                &pool,
                &mut raw_splits,
            );
        }
        if let Some(mp) = minus_preds {
            collect_cond1_splits_from_preds(
                mp,
                loc_start,
                loc_end,
                cond1_min_prob,
                &in_interior,
                &protected_spans,
                &passes_cond1_gate,
                &pool,
                &mut raw_splits,
            );
        }
    }

    if !left_sites.is_empty() && !right_sites.is_empty() {
        let mut pts_scratch: Vec<u32> = Vec::new();
        for &x1 in &left_sites {
            let c1 = mean_cov_win(x1.saturating_sub(200), x1);
            if c1 <= 0.0 {
                continue;
            }
            let mut r_idx = right_sites.partition_point(|&x2| x2 <= x1);
            while r_idx < right_sites.len() {
                let x2 = right_sites[r_idx];
                if x2 - x1 > MAX_SPLIT_PAIR_SPAN {
                    break;
                }
                if x2 >= x1 + 2 {
                    if unstr_junc_idx.has_overlap(x1, x2)
                        || plus_junc_idx.has_overlap(x1, x2)
                        || minus_junc_idx.has_overlap(x1, x2)
                    {
                        break;
                    }
                    let c2 = mean_cov_win(x2, x2.saturating_add(200));
                    let ref_cov = c1.min(c2);
                    if ref_cov > 0.0 {
                        if let Some((vx, _)) = find_min_cov_valley_pooled(
                            x1,
                            x2,
                            &junc_closed_spans,
                            &pool,
                            &mut pts_scratch,
                        ) {
                            let valley_mean =
                                mean_cov_win(vx.saturating_sub(20), vx.saturating_add(20));
                            if valley_mean < CONDITION2_VALLEY_RATIO * ref_cov
                                && in_interior(vx)
                                && !contains_closed(&protected_spans, vx)
                            {
                                raw_splits.push((vx, valley_mean));
                                break;
                            }
                        }
                    }
                }
                r_idx += 1;
            }
        }
    }

    if is_long_locus {
        split_long_unspliced_bridges(
            loc_start,
            loc_end,
            &protected_spans,
            &junc_closed_spans,
            &pool,
            &in_interior,
            &mut raw_splits,
        );
    }

    dedup_splits(&mut raw_splits)
}

#[allow(dead_code, clippy::too_many_arguments)]
fn find_locus_splits(
    loc_start: u32,
    loc_end: u32,
    strand: Strand,
    preds_opt: Option<&BoundaryStrandPreds>,
    junc_idx: &JuncIndex,
    strand_rles: &[SampleRle],
    unstr_rles: &[SampleRle],
    attached_unstr_spans: &[(u32, u32)],
    n_rna: usize,
) -> Vec<u32> {
    find_locus_splits_with_frags(
        loc_start,
        loc_end,
        strand,
        preds_opt,
        junc_idx,
        strand_rles,
        unstr_rles,
        &[],
        attached_unstr_spans,
        n_rna,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_locus_splits_with_frags(
    loc_start: u32,
    loc_end: u32,
    strand: Strand,
    preds_opt: Option<&BoundaryStrandPreds>,
    junc_idx: &JuncIndex,
    strand_rles: &[SampleRle],
    unstr_rles: &[SampleRle],
    strand_frag_rles: &[SampleRle],
    attached_unstr_spans: &[(u32, u32)],
    n_rna: usize,
) -> Vec<u32> {
    let Some(preds) = preds_opt else {
        return Vec::new();
    };
    if loc_end < loc_start.saturating_add(2 * MIN_SPLIT_EDGE_MARGIN) {
        return Vec::new();
    }

    let in_interior = |x: u32| -> bool {
        x >= loc_start.saturating_add(MIN_SPLIT_EDGE_MARGIN)
            && x.saturating_add(MIN_SPLIT_EDGE_MARGIN) <= loc_end
    };

    // Fast pre-check for Condition 1 and Condition 2 candidates before querying junctions or RLEs.
    let r_lo_split = preds
        .refined_split
        .partition_point(|&(p, _)| p <= loc_start);
    let mut has_cond1 = preds.refined_split[r_lo_split..]
        .iter()
        .take_while(|&&(pos, _)| pos < loc_end)
        .any(|&(pos, p)| p > 0.5 && in_interior(pos));

    let bin_sz = preds.bin_size.max(1);
    let coarse_range = if loc_end > preds.start {
        let b_lo = (loc_start.saturating_sub(preds.start) / bin_sz) as usize;
        let b_hi_excl =
            (((loc_end - 1 - preds.start) / bin_sz) as usize + 1).min(preds.p_split_coarse.len());
        if b_lo < b_hi_excl {
            Some((b_lo, b_hi_excl - 1))
        } else {
            None
        }
    } else {
        None
    };

    if !has_cond1 {
        if let Some((b_lo, b_hi)) = coarse_range {
            has_cond1 = preds.p_split_coarse[b_lo..=b_hi].iter().any(|&p| p > 0.5);
        }
    }

    let left_sites = match strand {
        Strand::Minus => collect_sites_above_half_with_prob(
            &preds.refined_tss,
            &preds.p_tss_coarse,
            preds,
            loc_start,
            loc_end,
        ),
        Strand::Plus | Strand::Unstranded => collect_sites_above_half_with_prob(
            &preds.refined_tes,
            &preds.p_tes_coarse,
            preds,
            loc_start,
            loc_end,
        ),
    };
    let right_sites = if left_sites.is_empty() {
        Vec::new()
    } else {
        match strand {
            Strand::Minus => collect_sites_above_half_with_prob(
                &preds.refined_tes,
                &preds.p_tes_coarse,
                preds,
                loc_start,
                loc_end,
            ),
            Strand::Plus | Strand::Unstranded => collect_sites_above_half_with_prob(
                &preds.refined_tss,
                &preds.p_tss_coarse,
                preds,
                loc_start,
                loc_end,
            ),
        }
    };

    if !has_cond1 && (left_sites.is_empty() || right_sites.is_empty()) {
        return Vec::new();
    }

    let locus_junc_entries = junc_idx.overlapping_entries(loc_start, loc_end);
    let locus_juncs: Vec<(u32, u32)> = locus_junc_entries
        .iter()
        .map(|&(d, a, _, _)| (d, a))
        .collect();
    let protected_spans = merge_closed_intervals(
        locus_juncs
            .iter()
            .map(|&(d, a)| {
                (
                    d.saturating_sub(MIN_JUNC_SPLIT_MARGIN),
                    a.saturating_add(MIN_JUNC_SPLIT_MARGIN),
                )
            })
            .collect(),
    );
    let junc_closed_spans = merge_closed_intervals(locus_juncs.clone());

    let pool = PooledRle::build(
        loc_start,
        loc_end,
        strand_rles,
        unstr_rles,
        attached_unstr_spans,
        n_rna,
    );

    // Use strictly stranded PE fragments for stranded split vetoes so unstranded opposite-strand
    // reads from overlapping antisense genes in mixed cohorts never suppress real splits.
    let frag_pools = if !strand_frag_rles.is_empty() {
        let norm_f = PooledRle::build(loc_start, loc_end, strand_frag_rles, &[], &[], n_rna);
        let raw_f = PooledRle::build_raw_sum(loc_start, loc_end, strand_frag_rles, &[], &[]);
        if norm_f.segs.is_empty() {
            None
        } else {
            Some((norm_f, raw_f))
        }
    } else {
        None
    };

    let mean_cov_win =
        |ws: u32, we: u32| -> f64 { pool.mean_cov(ws.max(loc_start), we.min(loc_end)) };

    // Aggregate duplicate (d, a) entries (e.g. stranded + attached unstranded junctions) with
    // strictly matched (w_all, w_str) numerators and denominators so real spliced-out introns of
    // stranded multi-exon genes are NEVER diluted by 150x unstranded polyA coverage lacking XS
    // tags, AND unstranded cryptic exitron reads never inflate stranded-only PSI!
    let n_rna_f = n_rna.max(1) as f64;
    let mut agg_juncs: std::collections::BTreeMap<(u32, u32), (f64, f64)> =
        std::collections::BTreeMap::new();
    for &(d, a, w_all, w_str) in &locus_junc_entries {
        if a > d && w_all > 0.0 {
            let e = agg_juncs.entry((d, a)).or_insert((0.0, 0.0));
            e.0 += w_all as f64;
            e.1 += w_str as f64;
        }
    }
    let strand_only_pool = if !strand_rles.is_empty() && !attached_unstr_spans.is_empty() {
        Some(PooledRle::build(
            loc_start,
            loc_end,
            strand_rles,
            &[],
            &[],
            n_rna,
        ))
    } else {
        None
    };

    let mut real_spliced_juncs: Vec<(u32, u32, f64, f64, f64)> = Vec::new();
    for ((d, a), (w_all, w_str)) in agg_juncs {
        let ilen = a - d;
        let (ic_s, ic_e) = if ilen >= 40 { (d + 10, a - 10) } else { (d, a) };
        let intron_cov = mean_cov_win(ic_s, ic_e) * n_rna_f;
        let lf = mean_cov_win(d.saturating_sub(50), d) * n_rna_f;
        let rf = mean_cov_win(a, a.saturating_add(50)) * n_rna_f;
        let flank_max = lf.max(rf);
        let psi_all = w_all / (w_all + intron_cov);
        let ok_all = psi_all >= REAL_SPLICED_INTRON_MIN_PSI
            && (flank_max <= 0.0 || w_all >= REAL_SPLICED_INTRON_MIN_FLANK_FRAC * flank_max);

        let (ok_str, psi_str) = if let Some(ref sp) = strand_only_pool {
            if w_str > 0.0 {
                let ic_str = sp.mean_cov(ic_s.max(loc_start), ic_e.min(loc_end)) * n_rna_f;
                let lf_str =
                    sp.mean_cov(d.saturating_sub(50).max(loc_start), d.min(loc_end)) * n_rna_f;
                let rf_str =
                    sp.mean_cov(a.max(loc_start), a.saturating_add(50).min(loc_end)) * n_rna_f;
                let f_str = lf_str.max(rf_str);
                let p_str = w_str / (w_str + ic_str);
                (
                    f_str > 0.0
                        && p_str >= REAL_SPLICED_INTRON_MIN_PSI
                        && w_str >= REAL_SPLICED_INTRON_MIN_FLANK_FRAC * f_str,
                    p_str,
                )
            } else {
                (false, 0.0)
            }
        } else {
            (false, 0.0)
        };

        if ok_all || ok_str {
            let best_psi = match (ok_all, ok_str) {
                (true, true) => psi_all.max(psi_str),
                (true, false) => psi_all,
                (false, true) => psi_str,
                (false, false) => 0.0,
            };
            real_spliced_juncs.push((d, a, w_all, w_str, best_psi));
        }
    }
    let locus_len = loc_end.saturating_sub(loc_start).max(1);
    let is_unspliced_domain_at = |pos: u32, flank_min_mean: f64| -> bool {
        if real_spliced_juncs.is_empty() {
            return true;
        }
        let w_lo = pos.saturating_sub(UNSPLICED_LOCAL_SPLICED_RADIUS_BP);
        let w_hi = pos.saturating_add(UNSPLICED_LOCAL_SPLICED_RADIUS_BP);
        let min_w_all = UNSPLICED_LOCAL_MIN_JUNC_VS_FLANK_FRAC * (flank_min_mean * n_rna_f);
        let min_w_str = strand_only_pool.as_ref().and_then(|sp| {
            let sl = sp.mean_cov(
                pos.saturating_sub(250).max(loc_start),
                pos.saturating_sub(25).max(loc_start),
            );
            let sr = sp.mean_cov(
                pos.saturating_add(25).min(loc_end),
                pos.saturating_add(250).min(loc_end),
            );
            let smin = sl.min(sr);
            (smin > 0.0).then_some(UNSPLICED_LOCAL_MIN_JUNC_VS_FLANK_FRAC * (smin * n_rna_f))
        });
        let mut local_spans: Vec<(u32, u32)> = Vec::new();
        let mut max_psi = 0.0_f64;
        for &(d, a, w_all, w_str, psi) in &real_spliced_juncs {
            let weight_ok =
                w_all >= min_w_all || min_w_str.is_some_and(|ms| w_str > 0.0 && w_str >= ms);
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
        let merged_local = merge_connected_intervals(local_spans);
        let tot_bp: u32 = merged_local.iter().map(|&(d, a)| a.saturating_sub(d)).sum();
        merged_local.len() == 1
            && tot_bp < MINOR_ALT_SPLICE_MAX_BP
            && (tot_bp as f64) < MINOR_ALT_SPLICE_MAX_LOCUS_FRAC * (locus_len as f64)
            && max_psi < MINOR_ALT_SPLICE_MAX_PSI
    };

    let raw_pool = if !strand_rles.is_empty() {
        PooledRle::build_raw_sum(loc_start, loc_end, strand_rles, &[], &[])
    } else {
        PooledRle::build_raw_sum(loc_start, loc_end, &[], unstr_rles, attached_unstr_spans)
    };

    let has_strong_ttz_near = |pos: u32| -> bool {
        if preds.p_ttz_coarse.is_empty() || pos < preds.start {
            return false;
        }
        let ws = pos.saturating_sub(300).max(preds.start);
        let we = pos.saturating_add(300);
        let b_lo = ((ws - preds.start) / bin_sz) as usize;
        let b_hi = (((we - preds.start) / bin_sz) as usize)
            .min(preds.p_ttz_coarse.len().saturating_sub(1));
        b_lo <= b_hi && preds.p_ttz_coarse[b_lo..=b_hi].iter().any(|&p| p >= 0.50)
    };

    // Spanning proper paired-end fragment veto (STRICTLY on unspliced domains — never applied
    // to spliced multi-exon loci so tandem readthrough fusions always split cleanly!).
    let is_pe_bridged_veto = |pos: u32| -> bool {
        let Some((ref norm_f, ref raw_f)) = frag_pools else {
            return false;
        };
        let vs = pos.saturating_sub(10).max(loc_start);
        let ve = pos.saturating_add(10).min(loc_end);
        let f_raw = raw_f.mean_cov(vs, ve);
        if f_raw < PE_VETO_UNSPLICED_MIN_RAW {
            return false;
        }
        let ttz_strong = has_strong_ttz_near(pos);
        let fl_s = pos.saturating_sub(250).max(loc_start);
        let fl_e = pos.saturating_sub(25).max(loc_start);
        let fr_s = pos.saturating_add(25).min(loc_end);
        let fr_e = pos.saturating_add(250).min(loc_end);
        let f_pos = norm_f.mean_cov(vs, ve);
        let f_flank_min = norm_f.mean_cov(fl_s, fl_e).min(norm_f.mean_cov(fr_s, fr_e));
        if f_flank_min > 0.0 {
            if ttz_strong {
                if f_raw >= PE_VETO_TTZ_OVERRIDE_MIN_RAW
                    && f_pos >= PE_VETO_TTZ_OVERRIDE_RATIO * f_flank_min
                {
                    return true;
                }
            } else if f_pos >= PE_VETO_UNSPLICED_RATIO * f_flank_min {
                return true;
            }
        }
        if !ttz_strong {
            for (rle, _) in strand_frag_rles {
                if rle.is_empty() {
                    continue;
                }
                let sp = rle_mean_raw(rle, vs, ve);
                if sp < PE_VETO_UNSPLICED_MIN_RAW {
                    continue;
                }
                let sl = rle_mean_raw(rle, fl_s, fl_e);
                let sr = rle_mean_raw(rle, fr_s, fr_e);
                let smin = sl.min(sr);
                if smin >= PE_VETO_SAMPLE_MIN_FLANK && sp >= PE_VETO_SAMPLE_UNSPLICED_RATIO * smin {
                    return true;
                }
            }
        }
        false
    };

    // Continuous high-coverage veto (STRICTLY on unspliced domains): protect continuous >5 kb
    // unspliced lncRNAs (e.g. MALAT1 internal A-rich/homopolymer notches even in single-end
    // libraries) from Condition 1 & Condition 2 fragmentation when there is NO nascent TTZ and
    // NO zero-coverage gap, and either:
    //  (A) raw depth stays >=10x with >=5% of ref_cov (or >=10% of local ±250 bp flank), OR
    //  (B) a narrow localized sequencing/homopolymer notch stays >=25x raw with ZERO 1-bp gaps
    //      across ±150 bp and >=15% mean depth across the surrounding 200 bp window.
    let is_continuous_high_cov_veto =
        |pos: u32, ref_cov: f64, gap_ws: u32, gap_we: u32, val_half: u32, ttz_ok: bool| -> bool {
            if ttz_ok || ref_cov <= 0.0 {
                return false;
            }
            if pool.has_zero_gap(gap_ws, gap_we, CONDITION2_SINGLE_EXON_ZERO_GAP_BP) {
                return false;
            }
            let vs = pos.saturating_sub(val_half).max(loc_start);
            let ve = pos.saturating_add(val_half).min(loc_end);
            let raw_val = raw_pool.mean_cov(vs, ve);
            if raw_val < CONDITION2_SINGLE_EXON_HIGH_CONTIG_RAW_COV {
                return false;
            }
            let val_mean = mean_cov_win(vs, ve);
            let local_flank_min = mean_cov_win(pos.saturating_sub(250), pos.saturating_sub(25))
                .min(mean_cov_win(
                    pos.saturating_add(25),
                    pos.saturating_add(250),
                ));
            if val_mean >= CONDITION2_SINGLE_EXON_DEEP_CONTINUOUS_VALLEY_RATIO * ref_cov
                || (local_flank_min > 0.0 && val_mean >= 0.10 * local_flank_min)
            {
                return true;
            }
            if raw_val >= CONTINUOUS_NARROW_NOTCH_MIN_RAW_COV
                && !pool.has_zero_gap(
                    pos.saturating_sub(150).max(loc_start),
                    pos.saturating_add(150).min(loc_end),
                    1,
                )
                && mean_cov_win(pos.saturating_sub(100), pos.saturating_add(100))
                    >= CONTINUOUS_NARROW_NOTCH_200BP_RATIO * ref_cov
            {
                return true;
            }
            false
        };

    let mut raw_splits: Vec<(u32, f64)> = Vec::new();
    let cond1_min_prob = CONDITION1_SPLICED_MIN_PROB;

    // Condition 1:
    // - Spliced multi-exon loci: exact v1.0 behavior — p_split(x) >= 0.65 at an unspliced
    //   interior bridge with a 50-bp coverage valley (`bridge_mean < 0.25 * flank_min`).
    // - Predominantly unspliced loci: p_split(x) >= 0.65 AND local strand-ordered TES/TSS peaks
    //   (>= 0.65) straddling `pos` within ±500 bp AND NOT PE-bridged AND either an explicit
    //   contiguous zero-coverage gap >= 150 bp within `[pos - 250, pos + 250]` OR a deep valley
    //   (`bridge_mean < 0.10 * flank_min`) not vetoed by continuous high-coverage protection.
    let has_local_single_exon_pair = |pos: u32| -> bool {
        let left_lo = pos
            .saturating_sub(COND1_LOCAL_SITE_HALF_SPAN)
            .max(loc_start);
        let left_hi = pos.min(loc_end);
        let right_lo = pos.max(loc_start);
        let right_hi = pos.saturating_add(COND1_LOCAL_SITE_HALF_SPAN).min(loc_end);
        match strand {
            Strand::Minus => {
                has_site_at_or_above_in_window(
                    &preds.refined_tss,
                    &preds.p_tss_coarse,
                    preds,
                    left_lo,
                    left_hi,
                    CONDITION1_SPLICED_MIN_PROB,
                ) && has_site_at_or_above_in_window(
                    &preds.refined_tes,
                    &preds.p_tes_coarse,
                    preds,
                    right_lo,
                    right_hi,
                    CONDITION1_SPLICED_MIN_PROB,
                )
            }
            Strand::Plus | Strand::Unstranded => {
                has_site_at_or_above_in_window(
                    &preds.refined_tes,
                    &preds.p_tes_coarse,
                    preds,
                    left_lo,
                    left_hi,
                    CONDITION1_SPLICED_MIN_PROB,
                ) && has_site_at_or_above_in_window(
                    &preds.refined_tss,
                    &preds.p_tss_coarse,
                    preds,
                    right_lo,
                    right_hi,
                    CONDITION1_SPLICED_MIN_PROB,
                )
            }
        }
    };

    let passes_cond1_gate = |pos: u32| -> bool {
        let bridge_mean = mean_cov_win(pos.saturating_sub(25), pos.saturating_add(25));
        let left_mean = mean_cov_win(pos.saturating_sub(250), pos.saturating_sub(25));
        let right_mean = mean_cov_win(pos.saturating_add(25), pos.saturating_add(250));
        let flank_min = left_mean.min(right_mean);
        if flank_min <= 0.0 {
            return false;
        }
        if !is_unspliced_domain_at(pos, flank_min) {
            return bridge_mean < CONDITION1_VALLEY_RATIO * flank_min;
        }
        if is_pe_bridged_veto(pos) || !has_local_single_exon_pair(pos) {
            return false;
        }
        let gap_ws = pos.saturating_sub(250).max(loc_start);
        let gap_we = pos.saturating_add(250).min(loc_end);
        if pool.has_zero_gap(gap_ws, gap_we, CONDITION1_SINGLE_EXON_ZERO_GAP_BP) {
            return true;
        }
        if is_continuous_high_cov_veto(pos, flank_min, gap_ws, gap_we, 25, has_strong_ttz_near(pos))
        {
            return false;
        }
        bridge_mean < CONDITION1_SINGLE_EXON_VALLEY_RATIO * flank_min
    };

    if has_cond1 {
        let mut refined_split_positions: Vec<u32> = Vec::new();
        for &(pos, p) in &preds.refined_split[r_lo_split..] {
            if pos >= loc_end {
                break;
            }
            if p > 0.5
                && p >= cond1_min_prob
                && in_interior(pos)
                && !contains_closed(&protected_spans, pos)
                && passes_cond1_gate(pos)
            {
                let c_here = pool.cov_at(pos);
                raw_splits.push((pos, c_here));
                refined_split_positions.push(pos);
            }
        }
        if let Some((b_lo, b_hi)) = coarse_range {
            let mut b = b_lo;
            while b <= b_hi {
                if preds.p_split_coarse[b] > 0.5 {
                    let mut best_b = b;
                    let mut best_p = preds.p_split_coarse[b];
                    let mut j = b + 1;
                    while j <= b_hi && preds.p_split_coarse[j] > 0.5 {
                        if preds.p_split_coarse[j] > best_p {
                            best_p = preds.p_split_coarse[j];
                            best_b = j;
                        }
                        j += 1;
                    }
                    let x = preds.start + (best_b as u32) * bin_sz + bin_sz / 2;
                    let rp_idx = refined_split_positions
                        .partition_point(|&rp| rp < x.saturating_sub(COARSE_REFINED_SPLIT_DEDUP));
                    let near_refined = rp_idx < refined_split_positions.len()
                        && refined_split_positions[rp_idx]
                            <= x.saturating_add(COARSE_REFINED_SPLIT_DEDUP);
                    if best_p >= cond1_min_prob
                        && !near_refined
                        && in_interior(x)
                        && !contains_closed(&protected_spans, x)
                        && passes_cond1_gate(x)
                    {
                        let c_here = pool.cov_at(x);
                        raw_splits.push((x, c_here));
                    }
                    b = j;
                } else {
                    b += 1;
                }
            }
        }
    }

    // Condition 2: upstream cleavage + coverage valley + downstream initiation
    // Plus strand: x1 = TES (>0.5), x2 = TSS (>0.5)
    // Minus strand: x1 = TSS (>0.5), x2 = TES (>0.5)
    if !left_sites.is_empty() && !right_sites.is_empty() {
        let mut pts_scratch: Vec<u32> = Vec::new();
        for &(x1, p1) in &left_sites {
            let c1 = mean_cov_win(x1.saturating_sub(200), x1);
            if c1 <= 0.0 {
                continue;
            }
            // Find nearest downstream x2 > x1 within MAX_SPLIT_PAIR_SPAN
            let mut r_idx = right_sites.partition_point(|&(x2, _)| x2 <= x1);
            while r_idx < right_sites.len() {
                let (x2, p2) = right_sites[r_idx];
                if x2 - x1 > MAX_SPLIT_PAIR_SPAN {
                    break;
                }
                if x2 >= x1 + 2 {
                    // Any junction overlapping (x1, x2) also overlaps (x1, x2') for all x2' > x2.
                    if junc_idx.has_overlap(x1, x2) {
                        break;
                    }
                    let c2 = mean_cov_win(x2, x2.saturating_add(200));
                    let ref_cov = c1.min(c2);
                    if ref_cov > 0.0 {
                        if let Some((vx, _)) = find_min_cov_valley_pooled(
                            x1,
                            x2,
                            &junc_closed_spans,
                            &pool,
                            &mut pts_scratch,
                        ) {
                            let valley_mean =
                                mean_cov_win(vx.saturating_sub(20), vx.saturating_add(20));
                            let cond2_ok = if !in_interior(vx)
                                || contains_closed(&protected_spans, vx)
                            {
                                false
                            } else if !is_unspliced_domain_at(vx, ref_cov) {
                                valley_mean < CONDITION2_VALLEY_RATIO * ref_cov
                            } else if is_pe_bridged_veto(vx) {
                                false
                            } else {
                                let ttz_ok = has_strong_ttz_near(vx);
                                let peaks_ok = ttz_ok
                                    || (p1 >= CONDITION1_SPLICED_MIN_PROB
                                        && p2 >= CONDITION1_SPLICED_MIN_PROB);
                                let has_zero_gap =
                                    pool.has_zero_gap(x1, x2, CONDITION2_SINGLE_EXON_ZERO_GAP_BP);
                                let continuous_high_cov_veto =
                                    is_continuous_high_cov_veto(vx, ref_cov, x1, x2, 20, ttz_ok);
                                let deep_valley = !continuous_high_cov_veto
                                    && (valley_mean
                                        < CONDITION2_SINGLE_EXON_VALLEY_RATIO * ref_cov
                                        || has_zero_gap
                                        || (ttz_ok
                                            && valley_mean < CONDITION2_VALLEY_RATIO * ref_cov));
                                let span_ok = has_zero_gap
                                    || ttz_ok
                                    || x2.saturating_sub(x1) < 100
                                    || mean_cov_win(x1, x2)
                                        < CONDITION2_SINGLE_EXON_SPAN_MEAN_RATIO * ref_cov;
                                peaks_ok && deep_valley && span_ok
                            };
                            if cond2_ok {
                                raw_splits.push((vx, valley_mean));
                                break;
                            }
                        }
                    }
                }
                r_idx += 1;
            }
        }
    }

    if raw_splits.is_empty() {
        return Vec::new();
    }

    // Deduplicate nearby splits keeping lowest coverage valley (tie-break: smaller coordinate)
    raw_splits.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let mut kept: Vec<u32> = Vec::new();
    for (x, _) in raw_splits {
        if kept.iter().all(|&kx| kx.abs_diff(x) >= SPLIT_DEDUP_RADIUS) {
            kept.push(x);
        }
    }
    kept.sort_unstable();
    kept
}

fn collect_sites_above_half_with_prob(
    refined: &[(u32, f32)],
    coarse: &[f32],
    preds: &BoundaryStrandPreds,
    loc_start: u32,
    loc_end: u32,
) -> Vec<(u32, f32)> {
    let mut refined_sites: Vec<(u32, f32)> = Vec::new();
    let r_lo = refined.partition_point(|&(p, _)| p < loc_start);
    for &(pos, p) in &refined[r_lo..] {
        if pos > loc_end {
            break;
        }
        if p > 0.5 {
            if let Some(last) = refined_sites.last_mut() {
                if last.0 == pos {
                    last.1 = last.1.max(p);
                    continue;
                }
            }
            refined_sites.push((pos, p));
        }
    }
    let mut sites = refined_sites.clone();
    let bin_sz = preds.bin_size.max(1);
    if !coarse.is_empty() && loc_end >= preds.start {
        let b_lo = (loc_start.saturating_sub(preds.start) / bin_sz) as usize;
        let b_hi =
            (((loc_end - preds.start) / bin_sz) as usize).min(coarse.len().saturating_sub(1));
        let mut b = b_lo;
        while b <= b_hi {
            if coarse[b] > 0.5 {
                let mut best_b = b;
                let mut best_p = coarse[b];
                let mut j = b + 1;
                while j <= b_hi && coarse[j] > 0.5 {
                    if coarse[j] > best_p {
                        best_p = coarse[j];
                        best_b = j;
                    }
                    j += 1;
                }
                let pos = preds.start + (best_b as u32) * bin_sz + bin_sz / 2;
                if pos >= loc_start && pos <= loc_end {
                    let lo_r =
                        refined_sites.partition_point(|&(rp, _)| rp < pos.saturating_sub(25));
                    let has_refined_near = lo_r < refined_sites.len()
                        && refined_sites[lo_r].0 <= pos.saturating_add(25);
                    if !has_refined_near {
                        sites.push((pos, best_p));
                    }
                }
                b = j;
            } else {
                b += 1;
            }
        }
    }
    if sites.len() > refined_sites.len() {
        sites.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        let mut deduped: Vec<(u32, f32)> = Vec::with_capacity(sites.len());
        for (pos, prob) in sites {
            if let Some(last) = deduped.last_mut() {
                if last.0 == pos {
                    last.1 = last.1.max(prob);
                    continue;
                }
            }
            deduped.push((pos, prob));
        }
        return deduped;
    }
    sites
}

fn collect_sites_above_half(
    refined: &[(u32, f32)],
    coarse: &[f32],
    preds: &BoundaryStrandPreds,
    loc_start: u32,
    loc_end: u32,
) -> Vec<u32> {
    let mut refined_sites: Vec<u32> = Vec::new();
    let r_lo = refined.partition_point(|&(p, _)| p < loc_start);
    for &(pos, p) in &refined[r_lo..] {
        if pos > loc_end {
            break;
        }
        if p > 0.5 && refined_sites.last().copied() != Some(pos) {
            refined_sites.push(pos);
        }
    }
    let mut sites = refined_sites.clone();
    let bin_sz = preds.bin_size.max(1);
    if !coarse.is_empty() && loc_end >= preds.start {
        let b_lo = (loc_start.saturating_sub(preds.start) / bin_sz) as usize;
        let b_hi =
            (((loc_end - preds.start) / bin_sz) as usize).min(coarse.len().saturating_sub(1));
        let mut b = b_lo;
        while b <= b_hi {
            if coarse[b] > 0.5 {
                let mut best_b = b;
                let mut best_p = coarse[b];
                let mut j = b + 1;
                while j <= b_hi && coarse[j] > 0.5 {
                    if coarse[j] > best_p {
                        best_p = coarse[j];
                        best_b = j;
                    }
                    j += 1;
                }
                let pos = preds.start + (best_b as u32) * bin_sz + bin_sz / 2;
                if pos >= loc_start && pos <= loc_end {
                    let lo_r = refined_sites.partition_point(|&rp| rp < pos.saturating_sub(25));
                    let has_refined_near =
                        lo_r < refined_sites.len() && refined_sites[lo_r] <= pos.saturating_add(25);
                    if !has_refined_near {
                        sites.push(pos);
                    }
                }
                b = j;
            } else {
                b += 1;
            }
        }
    }
    if sites.len() > refined_sites.len() {
        sites.sort_unstable();
        sites.dedup();
    }
    sites
}

fn find_min_cov_valley_pooled(
    x1: u32,
    x2: u32,
    junc_closed_spans: &[(u32, u32)],
    pool: &PooledRle,
    pts: &mut Vec<u32>,
) -> Option<(u32, f64)> {
    // Keep a small interior margin (up to 1 coarse 10-bp bin) from x1/x2 on wide gaps so
    // +-5 bp coarse-bin jitter at an upstream/downstream gene edge cannot pull the split
    // inside the flanking exon's 5'/3' taper.
    let margin = (x2.saturating_sub(x1) / 10).clamp(1, COARSE_BIN_SIZE);
    let qs = x1.saturating_add(margin);
    let qe = x2.saturating_sub(margin - 1);
    if qs >= qe {
        return None;
    }

    pts.clear();
    pts.push((qs + qe) / 2);
    pts.push(qs);
    pts.push(qe - 1);

    let s_idx = pool.segs.partition_point(|&(_, e, _)| e <= qs);
    for &(s, e, _) in &pool.segs[s_idx..] {
        if s >= qe {
            break;
        }
        let cs = s.max(qs);
        let ce = e.min(qe);
        if cs < ce {
            pts.push(cs);
            if ce > cs + 1 {
                pts.push(ce - 1);
            }
        }
        if s > qs && s < qe {
            pts.push(s - 1);
        }
        if e >= qs && e < qe {
            pts.push(e);
        }
    }
    pts.sort_unstable();
    pts.dedup();

    // Also include segment gap midpoints where coverage drops to zero
    let n_base = pts.len();
    let mut prev = qs;
    for idx in 0..n_base {
        let p = pts[idx];
        if p > prev + 1 {
            pts.push((prev + p) / 2);
        }
        prev = p;
    }
    if n_base < pts.len() {
        pts.sort_unstable();
        pts.dedup();
    }

    let mut min_c = f64::INFINITY;
    let mut candidates: Vec<(u32, f64)> = Vec::new();
    for &p in pts.iter() {
        if contains_closed(junc_closed_spans, p) {
            continue;
        }
        let c = pool.cov_at(p);
        if c < min_c - 1e-12 {
            min_c = c;
            candidates.clear();
            candidates.push((p, c));
        } else if c <= min_c + 1e-6 {
            candidates.push((p, c));
        }
    }
    if candidates.is_empty() {
        return None;
    }

    let mid_x = (qs + qe) / 2;
    let mut best: Option<(u32, f64)> = None;
    for (p, c) in candidates {
        if c > min_c + 1e-6 {
            continue;
        }
        let w_mean = pool.mean_cov(p.saturating_sub(20).max(x1), p.saturating_add(20).min(x2));
        let better = match best {
            None => true,
            Some((bp, bm)) => {
                w_mean < bm - 1e-9
                    || ((w_mean - bm).abs() <= 1e-9 && p.abs_diff(mid_x) < bp.abs_diff(mid_x))
            }
        };
        if better {
            best = Some((p, w_mean));
        }
    }
    best
}

fn emit_split_sub_loci(
    chrom_id: usize,
    start: u32,
    end: u32,
    strand: Strand,
    splits: &[u32],
    out: &mut Vec<PartitionedLocus>,
) {
    let mut cur = start;
    for &sp in splits {
        if sp > cur && sp < end {
            out.push(PartitionedLocus {
                chrom_id,
                start: cur,
                end: sp,
                strand,
            });
            cur = sp;
        }
    }
    if cur < end {
        out.push(PartitionedLocus {
            chrom_id,
            start: cur,
            end,
            strand,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sketch::{RnaTileBuilder, SketchStore};
    use crate::types::{AlignedRead, ChromRegistry, RawOrient, RnaCalibration};
    use smallvec::smallvec;

    fn mk_read(
        chrom_id: usize,
        start: u32,
        end: u32,
        blocks: Vec<(u32, u32)>,
        introns: Vec<(u32, u32)>,
        raw_orient: RawOrient,
    ) -> AlignedRead {
        let n_i = introns.len();
        AlignedRead {
            chrom_id,
            start,
            end,
            blocks: blocks.into_iter().collect(),
            introns: introns.into_iter().collect(),
            left_overhangs: smallvec![10; n_i],
            right_overhangs: smallvec![10; n_i],
            raw_orient,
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

    #[test]
    fn spliced_internal_junction_never_splits_while_true_tandem_fusion_splits() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut s0 = RnaTileBuilder::new(0);

        // (a) Multi-exon gene at [1000, 4000) Plus with internal splice junction (1800, 2400):
        //     Exon 1 [1000, 1800) cov=10, low pre-mRNA/exon-edge notch [1780, 1800) & [2400, 2420) cov=1,
        //     Exon 2 [2400, 4000) cov=10, plus a 10-bp coverage notch [3100, 3110) cov=1 inside Exon 2.
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                1000,
                1780,
                vec![(1000, 1780)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                2420,
                3100,
                vec![(2420, 3100)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                3110,
                4000,
                vec![(3110, 4000)],
                vec![],
                RawOrient::R1Rev,
            ));
        }
        s0.ingest_read(&mk_read(
            chr1,
            1750,
            2450,
            vec![(1750, 1800), (2400, 2450)],
            vec![(1800, 2400)],
            RawOrient::R1Rev,
        ));
        s0.ingest_read(&mk_read(
            chr1,
            3095,
            3115,
            vec![(3095, 3115)],
            vec![],
            RawOrient::R1Rev,
        ));

        // (b) True tandem fusion of two spliced genes at [10000, 14500) Plus:
        //     Gene A: [10000, 10500) --intron(10500,11000)-- [11000, 12000) (cov=10)
        //     Readthrough valley: [12000, 12300) (cov=1, zero spanning junctions)
        //     Gene B: [12300, 13000) --intron(13000,13500)-- [13500, 14500) (cov=10)
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                10000,
                10500,
                vec![(10000, 10500)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                11000,
                12000,
                vec![(11000, 12000)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                12300,
                13000,
                vec![(12300, 13000)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                13500,
                14500,
                vec![(13500, 14500)],
                vec![],
                RawOrient::R1Rev,
            ));
        }
        s0.ingest_read(&mk_read(
            chr1,
            10450,
            11050,
            vec![(10450, 10500), (11000, 11050)],
            vec![(10500, 11000)],
            RawOrient::R1Rev,
        ));
        s0.ingest_read(&mk_read(
            chr1,
            11990,
            12310,
            vec![(11990, 12310)],
            vec![],
            RawOrient::R1Rev,
        ));
        s0.ingest_read(&mk_read(
            chr1,
            12950,
            13550,
            vec![(12950, 13000), (13500, 13550)],
            vec![(13000, 13500)],
            RawOrient::R1Rev,
        ));

        // (c) Second tandem fusion at [20000, 22300) Plus tested via Condition 1 (p_split >= 0.65)
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                20000,
                20400,
                vec![(20000, 20400)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                20600,
                21000,
                vec![(20600, 21000)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                21200,
                22300,
                vec![(21200, 22300)],
                vec![],
                RawOrient::R1Rev,
            ));
        }
        s0.ingest_read(&mk_read(
            chr1,
            20350,
            20650,
            vec![(20350, 20400), (20600, 20650)],
            vec![(20400, 20600)],
            RawOrient::R1Rev,
        ));
        s0.ingest_read(&mk_read(
            chr1,
            20990,
            21210,
            vec![(20990, 21210)],
            vec![],
            RawOrient::R1Rev,
        ));

        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // High BoundaryNet peaks inside gene (a) across internal splice junction (1800, 2400)
        // and inside Exon 2, plus true fusion signals in (b) and (c).
        let boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 25_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 2500],
                p_tes_coarse: vec![0.0; 2500],
                p_ttz_coarse: vec![0.0; 2500],
                p_split_coarse: vec![0.0; 2500],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 2500],
                // In (a): TES=1600, TSS=2500 span junction (1800, 2400); TES=2900, TSS=3300 span narrow 10-bp notch
                // In (b): TES=12000, TSS=12300 span true 300-bp readthrough valley
                refined_tss: vec![(2500, 0.95), (3300, 0.95), (12300, 0.92)],
                refined_tes: vec![(1600, 0.95), (2900, 0.95), (12000, 0.92)],
                // In (a): p_split=0.95 at acceptor 2400 (junction edge) and at 3105 (10-bp notch, 50-bp valley mean > 0.25)
                // In (c): p_split=0.58 at 21100 (< 0.65 in spliced locus -> ignored), vs 0.80 at 21100 -> splits
                refined_split: vec![(2400, 0.95), (3105, 0.95), (21100, 0.80)],
            }),
            minus: None,
            ..Default::default()
        };

        let loci = partition_and_split_loci(&tg, &calib, &boundary);
        // Expected:
        // - (a) [1000, 4000) stays 1 intact locus (NOT split across junction or 10-bp notch!)
        // - (b) [10000, 14500) splits into [10000, ~12150) and [~12150, 14500)
        // - (c) [20000, 22300) splits into [20000, 21100) and [21100, 22300)
        assert_eq!(loci.len(), 5, "got loci: {loci:?}");
        assert_eq!(
            loci[0],
            PartitionedLocus {
                chrom_id: chr1,
                start: 1000,
                end: 4000,
                strand: Strand::Plus
            }
        );
        assert_eq!(loci[1].start, 10000);
        assert!(loci[1].end > 12000 && loci[1].end < 12300);
        assert_eq!(loci[2].start, loci[1].end);
        assert_eq!(loci[2].end, 14500);
        assert_eq!(
            loci[3],
            PartitionedLocus {
                chrom_id: chr1,
                start: 20000,
                end: 21100,
                strand: Strand::Plus
            }
        );
        assert_eq!(
            loci[4],
            PartitionedLocus {
                chrom_id: chr1,
                start: 21100,
                end: 22300,
                strand: Strand::Plus
            }
        );
    }

    #[test]
    fn chr_scale_partition_and_split_with_long_junction_is_fast() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 10_000_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut s0 = RnaTileBuilder::new(0);
        // 15,000 disjoint 300-bp loci spaced 600 bp apart + 5,000 junctions + 1 huge 9 Mb junction
        let n_loci = 15_000_u32;
        for i in 0..n_loci {
            let s = 1000 + i * 600;
            s0.ingest_read(&mk_read(
                chr1,
                s,
                s + 300,
                vec![(s, s + 300)],
                vec![],
                RawOrient::R1Rev,
            ));
            if i % 3 == 0 {
                s0.ingest_read(&mk_read(
                    chr1,
                    s + 50,
                    s + 250,
                    vec![(s + 50, s + 100), (s + 200, s + 250)],
                    vec![(s + 100, s + 200)],
                    RawOrient::R1Rev,
                ));
            }
        }
        // Long spanning junction near start (previously caused O(L * J) backward scan in JuncIndex)
        s0.ingest_read(&mk_read(
            chr1,
            900,
            9_500_100,
            vec![(900, 1000), (9_500_000, 9_500_100)],
            vec![(1000, 9_500_000)],
            RawOrient::R1Rev,
        ));
        s0.finish_into_store(&mut store).unwrap();

        let tile_indices: Vec<u32> = (0..5).collect();
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store
            .materialize_tile_group(chr1, &tile_indices, &calib)
            .unwrap();

        let mut refined_tss = Vec::new();
        let mut refined_tes = Vec::new();
        for i in (0..n_loci).step_by(5) {
            let s = 1000 + i * 600;
            refined_tes.push((s + 120, 0.85));
            refined_tss.push((s + 240, 0.85));
        }

        let boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: tg.start,
                end: tg.end,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 100],
                p_tes_coarse: vec![0.0; 100],
                p_ttz_coarse: vec![0.0; 100],
                p_split_coarse: vec![0.0; 100],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 100],
                refined_tss,
                refined_tes,
                refined_split: Vec::new(),
            }),
            minus: None,
            ..Default::default()
        };

        let t0 = std::time::Instant::now();
        let loci = partition_and_split_loci(&tg, &calib, &boundary);
        let elapsed = t0.elapsed();
        assert!(!loci.is_empty());
        assert!(
            elapsed.as_secs_f64() < 1.0,
            "partition_and_split_loci took {:?} on 15,000 loci + long junction (expected < 1s even in debug)",
            elapsed
        );
    }

    #[test]
    fn unstranded_tandem_and_convergent_genes_split_cleanly_while_introns_stay_intact() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 60_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut s0 = RnaTileBuilder::new(0);

        // (a) Unstranded tandem (+)/(+) spliced genes bridged by low 1-read valley [2000, 2300):
        //     Gene A: [1000, 1400) --intron(1400,1700)-- [1700, 2000) (cov=10)
        //     Valley: [2000, 2300) (cov=1, zero spanning junctions)
        //     Gene B: [2300, 2700) --intron(2700,3000)-- [3000, 3500) (cov=10)
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                1000,
                1400,
                vec![(1000, 1400)],
                vec![],
                RawOrient::R1Fwd,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                1700,
                2000,
                vec![(1700, 2000)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                2300,
                2700,
                vec![(2300, 2700)],
                vec![],
                RawOrient::R1Fwd,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                3000,
                3500,
                vec![(3000, 3500)],
                vec![],
                RawOrient::R1Rev,
            ));
        }
        s0.ingest_read(&mk_read(
            chr1,
            1350,
            1750,
            vec![(1350, 1400), (1700, 1750)],
            vec![(1400, 1700)],
            RawOrient::R1Fwd,
        ));
        s0.ingest_read(&mk_read(
            chr1,
            1990,
            2310,
            vec![(1990, 2310)],
            vec![],
            RawOrient::R1Fwd,
        ));
        s0.ingest_read(&mk_read(
            chr1,
            2650,
            3050,
            vec![(2650, 2700), (3000, 3050)],
            vec![(2700, 3000)],
            RawOrient::R1Rev,
        ));

        // (b) Unstranded convergent (+)/(-) genes across valley [12000, 12300):
        //     Gene C (+): [11000, 12000) (cov=10), TES+ at 12000
        //     Valley:     [12000, 12300) (cov=1)
        //     Gene D (-): [12300, 13300) (cov=10), TES- at 12300
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                11000,
                12000,
                vec![(11000, 12000)],
                vec![],
                RawOrient::R1Fwd,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                12300,
                13300,
                vec![(12300, 13300)],
                vec![],
                RawOrient::R1Rev,
            ));
        }
        s0.ingest_read(&mk_read(
            chr1,
            11990,
            12310,
            vec![(11990, 12310)],
            vec![],
            RawOrient::R1Fwd,
        ));

        // (c) Unstranded divergent (-)/(+) genes across valley [22000, 22300) split via Condition 2 (TSS-, TSS+)
        //     and tandem (-)/(-) genes across valley [32000, 32300) split via Condition 1 (p_split on Minus):
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                21000,
                22000,
                vec![(21000, 22000)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                22300,
                23300,
                vec![(22300, 23300)],
                vec![],
                RawOrient::R1Fwd,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                31000,
                32000,
                vec![(31000, 32000)],
                vec![],
                RawOrient::R1Rev,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                32200,
                33300,
                vec![(32200, 33300)],
                vec![],
                RawOrient::R1Fwd,
            ));
        }
        s0.ingest_read(&mk_read(
            chr1,
            21990,
            22310,
            vec![(21990, 22310)],
            vec![],
            RawOrient::R1Rev,
        ));
        s0.ingest_read(&mk_read(
            chr1,
            31990,
            32210,
            vec![(31990, 32210)],
            vec![],
            RawOrient::R1Fwd,
        ));

        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Unstranded,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let mut boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 40_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 4000],
                p_tes_coarse: vec![0.0; 4000],
                p_ttz_coarse: vec![0.0; 4000],
                p_split_coarse: vec![0.0; 4000],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 4000],
                // Tandem (+)/(+) TSS+ at 2300; divergent (-)/(+) TSS+ at 22300; false TSS inside (a) intron ignored
                refined_tss: vec![(1720, 0.95), (2300, 0.92), (22300, 0.91)],
                // Tandem (+)/(+) TES+ at 2000; convergent (+)/(-) TES+ at 12000; false TES inside (a) intron ignored
                refined_tes: vec![(1380, 0.95), (2000, 0.92), (12000, 0.91)],
                // False p_split inside unstranded intron (1400, 1700) must NOT split
                refined_split: vec![(1550, 0.95)],
            }),
            minus: Some(BoundaryStrandPreds {
                strand: Strand::Minus,
                start: 0,
                end: 40_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 4000],
                p_tes_coarse: vec![0.0; 4000],
                p_ttz_coarse: vec![0.0; 4000],
                p_split_coarse: vec![0.0; 4000],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 4000],
                // Divergent (-)/(+) TSS- at 22000
                refined_tss: vec![(22000, 0.91)],
                // Convergent (+)/(-) TES- at 12300
                refined_tes: vec![(12300, 0.91)],
                // Condition 1 p_split on Minus at 32100
                refined_split: vec![(32100, 0.85)],
            }),
            ..Default::default()
        };

        let loci = partition_and_split_loci_mut(&tg, &calib, &mut boundary);
        // Each of the 4 merged pairs must split into 2 Unstranded sub-loci (8 total),
        // with zero splits inside (1400, 1700) or (2700, 3000) introns.
        assert_eq!(
            loci.len(),
            8,
            "expected 8 split unstranded loci, got {loci:?}"
        );
        for loc in &loci {
            assert_eq!(loc.strand, Strand::Unstranded);
        }

        // Tandem (+)/(+)
        assert_eq!(loci[0].start, 1000);
        assert!(loci[0].end > 2000 && loci[0].end < 2300);
        assert_eq!(loci[1].start, loci[0].end);
        assert_eq!(loci[1].end, 3500);

        // Convergent (+)/(-)
        assert_eq!(loci[2].start, 11000);
        assert!(loci[2].end > 12000 && loci[2].end < 12300);
        assert_eq!(loci[3].start, loci[2].end);
        assert_eq!(loci[3].end, 13300);

        // Divergent (-)/(+)
        assert_eq!(loci[4].start, 21000);
        assert!(loci[4].end > 22000 && loci[4].end < 22300);
        assert_eq!(loci[5].start, loci[4].end);
        assert_eq!(loci[5].end, 23300);

        // Minus Condition 1 p_split
        assert_eq!(
            loci[6],
            PartitionedLocus {
                chrom_id: chr1,
                start: 31000,
                end: 32100,
                strand: Strand::Unstranded
            }
        );
        assert_eq!(
            loci[7],
            PartitionedLocus {
                chrom_id: chr1,
                start: 32100,
                end: 33300,
                strand: Strand::Unstranded
            }
        );

        // Split points must be propagated to BOTH split_points_plus and split_points_minus
        assert_eq!(boundary.split_points_plus.len(), 4);
        assert_eq!(boundary.split_points_plus, boundary.split_points_minus);
    }

    #[test]
    fn unstranded_long_1read_bridge_over_100kb_splits_while_uniform_locus_does_not() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 300_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut s0 = RnaTileBuilder::new(0);

        // (a) Two genes [1000, 3000) & [123_000, 125_000) (cov=10) joined by a 120 kb 1-read bridge [3000, 123_000) (cov=1)
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                1000,
                3000,
                vec![(1000, 3000)],
                vec![],
                RawOrient::R1Fwd,
            ));
            s0.ingest_read(&mk_read(
                chr1,
                123_000,
                125_000,
                vec![(123_000, 125_000)],
                vec![],
                RawOrient::R1Rev,
            ));
        }
        s0.ingest_read(&mk_read(
            chr1,
            2990,
            123_010,
            vec![(2990, 123_010)],
            vec![],
            RawOrient::R1Fwd,
        ));

        // (b) Uniform 120 kb unspliced region [150_000, 270_000) (cov=5) must NOT split
        for _ in 0..5 {
            s0.ingest_read(&mk_read(
                chr1,
                150_000,
                270_000,
                vec![(150_000, 270_000)],
                vec![],
                RawOrient::R1Fwd,
            ));
        }
        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Unstranded,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let mut boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 280_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 28_000],
                p_tes_coarse: vec![0.0; 28_000],
                p_ttz_coarse: vec![0.0; 28_000],
                p_split_coarse: vec![0.0; 28_000],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 28_000],
                refined_tss: vec![(1000, 0.9), (123_000, 0.9)],
                refined_tes: vec![(3000, 0.9), (125_000, 0.9)],
                refined_split: Vec::new(),
            }),
            minus: None,
            ..Default::default()
        };

        let loci = partition_and_split_loci_mut(&tg, &calib, &mut boundary);
        assert_eq!(
            loci.len(),
            3,
            "expected 2 split loci + 1 uniform locus, got {loci:?}"
        );
        assert_eq!(loci[0].start, 1000);
        assert!(loci[0].end > 3000 && loci[0].end < 123_000);
        assert_eq!(loci[1].start, loci[0].end);
        assert_eq!(loci[1].end, 125_000);
        assert_eq!(
            loci[2],
            PartitionedLocus {
                chrom_id: chr1,
                start: 150_000,
                end: 270_000,
                strand: Strand::Unstranded
            }
        );
        assert_eq!(boundary.split_points_plus, vec![loci[0].end]);
        assert_eq!(boundary.split_points_minus, vec![loci[0].end]);
    }

    #[test]
    fn valley_finder_applies_coarse_bin_margin_avoiding_upstream_exon_clip() {
        // Simulates a tandem minus-strand pair where coarse TSS center x1 = 162_415 sits 5 bp
        // inside upstream gene [160_000, 162_420), with 4-bp edge taper cov=1 at [162_415, 162_420)
        // and a readthrough bridge cov=2 across [162_420, 162_945).
        let rle: Vec<(u32, u32, f32)> = vec![
            (160_000, 162_415, 25.0),
            (162_415, 162_420, 1.0),
            (162_420, 162_945, 2.0),
            (162_945, 165_420, 25.0),
        ];
        let pool = PooledRle::build(160_000, 165_420, &[(rle, 1.0)], &[], &[], 1);
        let mut pts = Vec::new();
        let (vx, _) = find_min_cov_valley_pooled(162_415, 162_945, &[], &pool, &mut pts)
            .expect("expected valley in intergenic bridge");
        assert!(
            (162_425..=162_935).contains(&vx),
            "valley split {} clipped within coarse-bin margin of upstream/downstream gene boundary",
            vx
        );
    }

    #[test]
    fn single_exon_cond1_rejects_shallow_valley_or_missing_local_endpoints_and_splits_on_zero_gap()
    {
        let empty_juncs = JuncIndex::new(Vec::new());

        // 1. Single-exon Plus locus [1000, 3000) with a 0.15 * flank_min notch at [1975, 2025)
        //    and high p_split = 0.90 at 2000, WITH local TES/TSS >= 0.65 at 1950/2050?
        //    Wait: even with only outer endpoints (TSS=1000, TES=3000), a 0.15 valley MUST NOT split.
        let rle_shallow: Vec<(u32, u32, f32)> = vec![
            (1000, 1975, 10.0),
            (1975, 2025, 1.5), // 0.15 * 10.0
            (2025, 3000, 10.0),
        ];
        let preds_outer_only = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 5000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 500],
            p_tes_coarse: vec![0.0; 500],
            p_ttz_coarse: vec![0.0; 500],
            p_split_coarse: vec![0.0; 500],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 500],
            // Outer gene endpoints only (TSS at 1000, TES at 3000) — no internal fusion boundary
            refined_tss: vec![(1000, 0.95)],
            refined_tes: vec![(3000, 0.95)],
            refined_split: vec![(2000, 0.90)],
        };
        let splits_shallow = find_locus_splits(
            1000,
            3000,
            Strand::Plus,
            Some(&preds_outer_only),
            &empty_juncs,
            &[(rle_shallow.clone(), 1.0)],
            &[],
            &[],
            1,
        );
        assert!(
            splits_shallow.is_empty(),
            "shallow 0.15 valley without internal fusion pair must not split: {splits_shallow:?}"
        );

        // 2. Single-exon Plus locus with a 0.15 * flank_min notch even WITH internal TES=1950/TSS=2050
        //    Wait: Condition 1 itself rejects 0.15 * flank_min (requires < 0.10 or >= 150 bp zero-gap).
        //    Test Condition 1 directly when local TSS/TES are below Condition 2 threshold (only p_split=0.90)
        //    vs when outer endpoints sit within +-500 bp of pos (intact 400-bp single-exon gene [1000, 1400)):
        //    Outer TSS=1000 (0.95), outer TES=1400 (0.95), internal notch at 1200 cov=0.5 (0.05 * 10) ->
        //    TSS is on the left and TES is on the right (opposite of Plus fusion order!), so MUST NOT split!
        let rle_short_gene: Vec<(u32, u32, f32)> =
            vec![(1000, 1175, 10.0), (1175, 1225, 0.5), (1225, 1400, 10.0)];
        let preds_short_gene = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 3000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 300],
            p_tes_coarse: vec![0.0; 300],
            p_ttz_coarse: vec![0.0; 300],
            p_split_coarse: vec![0.0; 300],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 300],
            refined_tss: vec![(1000, 0.95)],
            refined_tes: vec![(1400, 0.95)],
            refined_split: vec![(1200, 0.90)],
        };
        let splits_short = find_locus_splits(
            1000,
            1400,
            Strand::Plus,
            Some(&preds_short_gene),
            &empty_juncs,
            &[(rle_short_gene, 1.0)],
            &[],
            &[],
            1,
        );
        assert!(
            splits_short.is_empty(),
            "outer endpoints of intact short single-exon gene must not satisfy fusion pair: {splits_short:?}"
        );

        // 3. Single-exon Plus locus with deep 0.05 * flank_min notch + local TES on left ONLY (no local TSS on right)
        //    and p_split = 0.90 -> MUST NOT split!
        let rle_deep: Vec<(u32, u32, f32)> =
            vec![(1000, 1975, 10.0), (1975, 2025, 0.5), (2025, 3000, 10.0)];
        let preds_missing_tss = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 5000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 500],
            p_tes_coarse: vec![0.0; 500],
            p_ttz_coarse: vec![0.0; 500],
            p_split_coarse: vec![0.0; 500],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 500],
            refined_tss: Vec::new(),
            refined_tes: vec![(1960, 0.85)],
            refined_split: vec![(2000, 0.90)],
        };
        let splits_missing_tss = find_locus_splits(
            1000,
            3000,
            Strand::Plus,
            Some(&preds_missing_tss),
            &empty_juncs,
            &[(rle_deep.clone(), 1.0)],
            &[],
            &[],
            1,
        );
        assert!(
            splits_missing_tss.is_empty(),
            "missing local TSS >= 0.65 must prevent single-exon Cond1 split: {splits_missing_tss:?}"
        );

        // 4. Single-exon Plus locus with local TES=2000 (0.85) + TSS=2010 (0.85) (so Cond2 across
        //    (2000, 2010) sees cov=10.0 and does NOT fire) and a 150-bp zero-coverage gap [2030, 2180)
        //    inside [1750, 2250] around pos=2000:
        //    - With p_split=0.60 (< 0.65), Cond1 MUST NOT split.
        //    - With p_split=0.85 (>= 0.65), Cond1 MUST split at 2000 via the >= 150 bp zero-gap branch
        //      even though bridge_mean([1975, 2025)) = 10.0 (>= 0.10 * flank_min).
        let rle_zero_gap_offset: Vec<(u32, u32, f32)> =
            vec![(1000, 2030, 10.0), (2180, 3000, 10.0)];
        let mut preds_gap = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 5000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 500],
            p_tes_coarse: vec![0.0; 500],
            p_ttz_coarse: vec![0.0; 500],
            p_split_coarse: vec![0.0; 500],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 500],
            refined_tss: vec![(2010, 0.85)],
            refined_tes: vec![(2000, 0.85)],
            refined_split: vec![(2000, 0.60)],
        };
        let splits_below_prob = find_locus_splits(
            1000,
            3000,
            Strand::Plus,
            Some(&preds_gap),
            &empty_juncs,
            &[(rle_zero_gap_offset.clone(), 1.0)],
            &[],
            &[],
            1,
        );
        assert!(
            splits_below_prob.is_empty(),
            "single-exon p_split=0.60 (< 0.65) must not split via Cond1: {splits_below_prob:?}"
        );

        preds_gap.refined_split = vec![(2000, 0.85)];
        let splits_gap = find_locus_splits(
            1000,
            3000,
            Strand::Plus,
            Some(&preds_gap),
            &empty_juncs,
            &[(rle_zero_gap_offset.clone(), 1.0)],
            &[],
            &[],
            1,
        );
        assert_eq!(
            splits_gap,
            vec![2000],
            "single-exon Plus locus with local TES/TSS >= 0.65 and >= 150 bp zero-coverage gap must split at 2000: {splits_gap:?}"
        );

        // 5. Same zero-gap test on Minus strand via coarse peaks (p_tss_coarse / p_tes_coarse >= 0.65)
        let mut preds_minus_coarse = BoundaryStrandPreds {
            strand: Strand::Minus,
            start: 0,
            end: 5000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 500],
            p_tes_coarse: vec![0.0; 500],
            p_ttz_coarse: vec![0.0; 500],
            p_split_coarse: vec![0.0; 500],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 500],
            refined_tss: Vec::new(),
            refined_tes: Vec::new(),
            refined_split: vec![(2000, 0.85)],
        };
        // Minus strand: TSS on left [1500, 2000] (bin 199 -> center 1995), TES on right [2000, 2500] (bin 201 -> center 2015)
        preds_minus_coarse.p_tss_coarse[199] = 0.70;
        preds_minus_coarse.p_tes_coarse[201] = 0.70;
        let splits_minus_gap = find_locus_splits(
            1000,
            3000,
            Strand::Minus,
            Some(&preds_minus_coarse),
            &empty_juncs,
            &[(rle_zero_gap_offset, 1.0)],
            &[],
            &[],
            1,
        );
        assert_eq!(
            splits_minus_gap,
            vec![2000],
            "single-exon Minus locus with coarse TSS/TES >= 0.65 and >= 150 bp zero-coverage gap must split at 2000: {splits_minus_gap:?}"
        );
    }

    #[test]
    fn unstranded_divergent_lncrna_110bp_away_does_not_attach_to_opposite_strand_mrna() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        // Sample 0 (Rf): Plus-strand mRNA starting at 10_000..12_000
        let mut s0 = RnaTileBuilder::new(0);
        for _ in 0..10 {
            s0.ingest_read(&mk_read(
                chr1,
                10_000,
                12_000,
                vec![(10_000, 10_500), (11_500, 12_000)],
                vec![(10_500, 11_500)],
                RawOrient::R1Rev,
            ));
        }
        s0.finish_into_store(&mut store).unwrap();

        // Sample 1 (Unstranded): Divergent lncRNA [9_000, 9_890), 110 bp upstream of Plus mRNA TSS 10_000.
        // With UNSTRANDED_NEIGHBOR_PAD = 50 (< 110 bp), it MUST stay Strand::Unstranded rather than
        // attaching to the Plus mRNA!
        let mut s1 = RnaTileBuilder::new(1);
        for _ in 0..5 {
            s1.ingest_read(&mk_read(
                chr1,
                9_000,
                9_890,
                vec![(9_000, 9_890)],
                vec![],
                RawOrient::R1Fwd,
            ));
        }
        s1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Unstranded,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let loci = partition_and_split_loci(&tg, &calib, &BoundaryOutput::default());
        assert_eq!(loci.len(), 2, "got loci: {loci:?}");
        assert_eq!(
            loci[0],
            PartitionedLocus {
                chrom_id: chr1,
                start: 9_000,
                end: 9_890,
                strand: Strand::Unstranded,
            }
        );
        assert_eq!(
            loci[1],
            PartitionedLocus {
                chrom_id: chr1,
                start: 10_000,
                end: 12_000,
                strand: Strand::Plus,
            }
        );
    }

    #[test]
    fn pe_bridged_and_continuous_high_cov_veto_protects_lncrna_while_splitting_tandem_fusion() {
        let empty_juncs = JuncIndex::new(Vec::new());
        // Single-exon 6 kb Plus locus [1000, 7000) with a deep 0.08x notch at 4000 (15x / 180x)
        // and strong opposing TES (3950) + TSS (4050) peaks >= 0.80.
        let rle_high_cov = vec![
            (1000, 3960, 180.0_f32),
            (3960, 4040, 15.0_f32),
            (4040, 7000, 180.0_f32),
        ];
        let preds = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 1000,
            end: 7000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 600],
            p_tes_coarse: vec![0.0; 600],
            p_split_coarse: vec![0.0; 600],
            p_ttz_coarse: vec![0.0; 600],
            state_probs_coarse: Vec::new(),
            refined_tss: vec![(4050, 0.85)],
            refined_tes: vec![(3950, 0.85)],
            refined_split: vec![(4000, 0.85)],
        };

        // 1. Continuous high-coverage SE (>=10x raw valley, >=0.05 ratio, no zero-gap): BOTH Cond1 and Cond2 VETOED!
        let splits_high_c1 = find_locus_splits_with_frags(
            1000,
            7000,
            Strand::Plus,
            Some(&preds),
            &empty_juncs,
            &[(rle_high_cov.clone(), 1.0)],
            &[],
            &[],
            &[],
            1,
        );
        assert!(
            splits_high_c1.is_empty(),
            "continuous >=15x unspliced lncRNA notch without zero-gap must NOT split via Cond1/Cond2: {splits_high_c1:?}"
        );

        let mut preds_cond2 = preds.clone();
        preds_cond2.refined_split.clear();
        let splits_high = find_locus_splits_with_frags(
            1000,
            7000,
            Strand::Plus,
            Some(&preds_cond2),
            &empty_juncs,
            &[(rle_high_cov.clone(), 1.0)],
            &[],
            &[],
            &[],
            1,
        );
        assert!(
            splits_high.is_empty(),
            "continuous >=15x unspliced lncRNA notch without zero-gap must NOT split via Cond2: {splits_high:?}"
        );

        // 2. Same locus with 1x valley (0.01 * 100x) and NO PE fragments: MUST split (tandem fusion)!
        let rle_fusion = vec![
            (1000, 3960, 100.0_f32),
            (3960, 4040, 1.0_f32),
            (4040, 7000, 100.0_f32),
        ];
        let splits_fusion = find_locus_splits_with_frags(
            1000,
            7000,
            Strand::Plus,
            Some(&preds),
            &empty_juncs,
            &[(rle_fusion.clone(), 1.0)],
            &[],
            &[],
            &[],
            1,
        );
        assert_eq!(
            splits_fusion,
            vec![4000],
            "true 1x tandem fusion without PE bridging must split cleanly: {splits_fusion:?}"
        );

        // 3. Same 1x coverage dip, now bridged by 8 stranded PE fragments across [3700, 4300): VETOED!
        let stranded_frags = vec![(3700, 4300, 8.0_f32)];
        let splits_pe_veto = find_locus_splits_with_frags(
            1000,
            7000,
            Strand::Plus,
            Some(&preds),
            &empty_juncs,
            &[(rle_fusion.clone(), 1.0)],
            &[],
            &[(stranded_frags, 1.0)],
            &[],
            1,
        );
        assert!(
            splits_pe_veto.is_empty(),
            "stranded PE fragments bridging valley without TTZ must veto split: {splits_pe_veto:?}"
        );

        // 4. Same PE-bridged dip WITH strong nascent TTZ cleavage (>= 0.50) and weak PE (4 < 0.50*20):
        //    cleavage overrides weak PE veto and splits!
        let mut preds_ttz = preds.clone();
        preds_ttz.p_ttz_coarse[300] = 0.80; // pos 4000
        let weak_pe = vec![
            (3700, 3980, 20.0_f32),
            (3980, 4020, 4.0_f32),
            (4020, 4300, 20.0_f32),
        ];
        let splits_ttz = find_locus_splits_with_frags(
            1000,
            7000,
            Strand::Plus,
            Some(&preds_ttz),
            &empty_juncs,
            &[(rle_fusion, 1.0)],
            &[],
            &[(weak_pe, 1.0)],
            &[],
            1,
        );
        assert_eq!(
            splits_ttz,
            vec![4000],
            "nascent TTZ cleavage must override weak PE bridging: {splits_ttz:?}"
        );
    }

    #[test]
    fn ultra_long_exon_to_exon_chimera_rejected_while_real_long_intron_preserved() {
        // Exon-to-exon chimera (d=10_000, a=85_000): continuous >=100x exon on BOTH sides of d & a.
        let rle_chimera: SampleRle = (vec![(9_500, 10_500, 500.0), (84_500, 85_500, 1000.0)], 1.0);
        assert!(is_ultra_long_exon_to_exon_chimera(
            &[rle_chimera],
            10_000,
            85_000,
            3.0
        ));

        // Real 75 kb intron (d=10_000, a=85_000): sharp coverage drop inside intron [10_000, 85_000).
        let rle_real_intron: SampleRle = (
            vec![
                (9_500, 10_000, 500.0),
                (10_000, 85_000, 2.0),
                (85_000, 85_500, 1000.0),
            ],
            1.0,
        );
        assert!(!is_ultra_long_exon_to_exon_chimera(
            &[rle_real_intron],
            10_000,
            85_000,
            3.0
        ));
    }

    #[test]
    fn spliced_multi_exon_tandem_fusion_always_splits_while_malat1_exitron_notch_stays_intact() {
        // Case A: Spliced multi-exon gene A [1000, 9000) with real spliced-out intron [1500, 3500)
        // (w=100, intron_cov=1 => PSI=0.99) and a 5.5 kb 3' UTR (>3 kb away from intron!) reading
        // through at 12% into tandem gene B [9100, 12000), EVEN WITH PE fragments bridging the gap.
        // Because the locus has real spliced-out introns (!is_predominantly_unspliced), exact v1.0
        // splitting MUST split it cleanly with ZERO PE/continuous veto!
        let spliced_juncs = JuncIndex::new(vec![(1500, 3500, 100.0_f32)]);
        let rle_tandem = vec![
            (1000, 1500, 100.0_f32),
            (1500, 3500, 1.0_f32),
            (3500, 8950, 100.0_f32),
            (8950, 9050, 12.0_f32), // 12% readthrough valley (< 25% v1.0 threshold)
            (9050, 12000, 100.0_f32),
        ];
        let pe_readthrough = vec![(8700, 9300, 20.0_f32)];
        let preds_tandem = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 1000,
            end: 12000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 1100],
            p_tes_coarse: vec![0.0; 1100],
            p_split_coarse: vec![0.0; 1100],
            p_ttz_coarse: vec![0.0; 1100],
            state_probs_coarse: Vec::new(),
            refined_tss: vec![(9050, 0.85)],
            refined_tes: vec![(8950, 0.85)],
            refined_split: vec![(9000, 0.85)],
        };
        let splits_tandem = find_locus_splits_with_frags(
            1000,
            12000,
            Strand::Plus,
            Some(&preds_tandem),
            &spliced_juncs,
            &[(rle_tandem, 1.0)],
            &[],
            &[(pe_readthrough, 1.0)],
            &[],
            1,
        );
        assert_eq!(
            splits_tandem,
            vec![9000],
            "spliced multi-exon tandem fusion (>3 kb from intron, even with PE readthrough) must split: {splits_tandem:?}"
        );

        // Case B: Predominantly unspliced 8 kb lncRNA (MALAT1-class) with:
        //   - a trace 5-read 5'-tip minor isoform intron (w=5, PSI=0.71, <2% of 5000x body),
        //   - retained cryptic exitrons (PSI ~ 0.07) within 500 bp of internal notches,
        //   - an internal ATTAAA notch at 5000 (80x / 1000x = 8%) AND
        //   - a narrow 40 bp homopolymer notch at 3500 (40x / 5000x = 0.8%, zero 1-bp gaps,
        //     200-bp window mean = 3200x >= 15% of 5000x),
        // with ZERO PE fragments (pure single-end library) and strong Cond1 + Cond2 peaks.
        // MUST NOT split at either notch!
        let exitron_juncs = JuncIndex::new(vec![
            (1050, 1850, 5.0_f32), // trace 5'-tip 800 bp isoform (w=5 << 2% of 5000x body)
            (3100, 3240, 350.0_f32), // PSI = 350 / (350 + 5000) = 0.065 (retained exitron)
            (5400, 5650, 120.0_f32), // PSI = 120 / (120 + 1000) = 0.107 (retained exitron)
        ]);
        let rle_malat1 = vec![
            (1000, 1050, 10.0_f32),
            (1050, 1850, 2.0_f32),
            (1850, 3480, 5000.0_f32),
            (3480, 3520, 40.0_f32), // narrow 40 bp homopolymer dip (still 40x continuous!)
            (3520, 4600, 5000.0_f32),
            (4600, 4970, 1000.0_f32),
            (4970, 5030, 80.0_f32), // internal ATTAAA notch (80x / 1000x = 8% >= 5%, >= 10x raw)
            (5030, 9000, 1000.0_f32),
        ];
        let preds_malat1 = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 1000,
            end: 9000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 800],
            p_tes_coarse: vec![0.0; 800],
            p_split_coarse: vec![0.0; 800],
            p_ttz_coarse: vec![0.0; 800],
            state_probs_coarse: Vec::new(),
            refined_tss: vec![(3530, 0.85), (5040, 0.85)],
            refined_tes: vec![(3470, 0.85), (4960, 0.85)],
            refined_split: vec![(3500, 0.90), (5000, 0.90)],
        };
        let splits_malat1 = find_locus_splits_with_frags(
            1000,
            9000,
            Strand::Plus,
            Some(&preds_malat1),
            &exitron_juncs,
            &[(rle_malat1, 1.0)],
            &[],
            &[],
            &[],
            1,
        );
        assert!(
            splits_malat1.is_empty(),
            "predominantly unspliced lncRNA with retained cryptic exitrons and continuous notches must NOT split: {splits_malat1:?}"
        );

        // Case C (#98 Blocker 1 regression): mixed unstranded (150x, no XS junction tags) +
        // stranded (10x) multi-exon gene pair. The stranded sample contributes w=6 across intron
        // [1500, 3500) while the attached unstranded polyA sample contributes 150x exon coverage
        // (so w / pool_flank = 6 / 160 = 3.75% < 5%, whereas w / strand_flank = 6 / 10 = 60%!).
        // Evaluating real_spliced_juncs on strand_only_pool MUST recognize the spliced gene and
        // split the tandem readthrough bridge at 9000 cleanly!
        let mixed_juncs = JuncIndex::new(vec![(1500, 3500, 6.0_f32)]);
        let str_rle = vec![
            (1000, 1500, 10.0_f32),
            (1500, 3500, 0.2_f32),
            (3500, 8950, 10.0_f32),
            (8950, 9050, 1.0_f32),
            (9050, 12000, 10.0_f32),
        ];
        let unstr_rle = vec![
            (1000, 1500, 150.0_f32),
            (1500, 3500, 0.5_f32),
            (3500, 8950, 150.0_f32),
            (8950, 9050, 15.0_f32),
            (9050, 12000, 150.0_f32),
        ];
        let splits_mixed = find_locus_splits_with_frags(
            1000,
            12000,
            Strand::Plus,
            Some(&preds_tandem),
            &mixed_juncs,
            &[(str_rle, 1.0)],
            &[(unstr_rle, 1.0)],
            &[],
            &[(1000, 12000)],
            2,
        );
        assert_eq!(
            splits_mixed,
            vec![9000],
            "mixed 150x unstranded + 10x stranded multi-exon tandem fusion must split cleanly: {splits_mixed:?}"
        );
    }
}
