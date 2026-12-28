//! 24-channel coarse (10-bp) and fine (1-bp) BoundaryNet feature extraction.

use crate::io::FastaStore;
use crate::types::{
    CohortCalibration, JunctionKey, JunctionStats, NascentResolution, Strand, StrandMode,
    TileGroup, COARSE_BIN_SIZE, FINE_HALF_WINDOW, FINE_WINDOW_LEN, NUM_BOUNDARY_CHANNELS,
};
use std::borrow::Cow;

const PAUSE_NEAR_BP: usize = 100;
const PAUSE_FAR_BP: usize = 2000;
const TERM_HALF_BP: usize = 1000;
const CONTRAST_EPS: f64 = 0.05;
const RNA_STEP_COARSE_W: usize = 20;
const RNA_STEP_FINE_W: usize = 200;
const RNA_STEP_CLAMP: f64 = 6.0;
const SAMPLE_DISSIM_COARSE_W: usize = 50;
const SAMPLE_DISSIM_FINE_W: usize = 200;
const SAMPLE_DISSIM_MIN_NORM: f64 = 1e-3;
const ACTIVE_REGION_PAD_BP: u32 = 1000;
const ANTI_CTX_RADIUS_BP: u32 = 3000;
const NASC_NEIGHBOR_MAX_DIST_BP: u32 = 200;

pub(crate) const BIN_FLAG_RNA_SENSE: u8 = 1 << 0;
pub(crate) const BIN_FLAG_RNA_JUNC: u8 = 1 << 1;
pub(crate) const BIN_FLAG_RNA_MULTI: u8 = 1 << 2;
pub(crate) const BIN_FLAG_NASC_SENSE: u8 = 1 << 3;
const BIN_FLAG_CUR_SAMPLE: u8 = 1 << 7;

/// Reusable scratch buffers for allocation-free coarse and fine feature extraction.
#[derive(Default)]
pub struct FeatureScratch {
    bin_widths: Vec<u32>,
    sum_sense_cov: Vec<f64>,
    max_sense_cov: Vec<f64>,
    sum_anti_cov: Vec<f64>,
    active_cnt: Vec<u32>,
    tmp_cov: Vec<f64>,
    tmp_anti: Vec<f64>,
    tmp_ev: Vec<f64>,
    dirty_ev: Vec<usize>,
    dirty_5p: Vec<usize>,
    dirty_3p: Vec<usize>,
    dirty_don: Vec<usize>,
    dirty_acc: Vec<usize>,
    sparse_sum_5p: Vec<f64>,
    sparse_max_5p: Vec<f64>,
    sparse_sum_3p: Vec<f64>,
    sparse_max_3p: Vec<f64>,
    sparse_sum_don: Vec<f64>,
    sparse_max_don: Vec<f64>,
    sparse_sum_acc: Vec<f64>,
    sparse_max_acc: Vec<f64>,
    norm_sense_all: Vec<f64>,
    dissim_pref: Vec<f64>,
    step_c: Vec<f32>,
    dissim_c: Vec<f32>,
    win_max_sense: Vec<f64>,
    win_norm_sense: Vec<f64>,
    sum_sense_ext: Vec<f64>,
    max_sense_nasc: Vec<f64>,
    sum_anti_nasc: Vec<f64>,
    tmp_ext: Vec<f64>,
    tmp_anti_nasc: Vec<f64>,
    mean_sense_ext: Vec<f64>,
    pref: Vec<f64>,
    pause_c: Vec<f32>,
    term_c: Vec<f32>,
    rna_cov_loc: Vec<f32>,
    nasc_sig_loc: Vec<f32>,
    seen_nasc: Vec<bool>,
    matched_nasc: Vec<usize>,
}

/// Pre-extracted cluster-level 1-bp RNA channels (`0..8` + `16..20`), per-sample normalized
/// sense coverage (for `Ch 20` & `Ch 21` window-local parity), and pre-sliced nascent slices
/// for overlapping fine windows in `[cluster_s_i, cluster_e_i)`.
type NascSliceOrRle<'a> = (Cow<'a, [(u32, f32)]>, &'a [(u32, u32, f32)]);

#[derive(Default)]
pub struct ClusterFineCache<'a> {
    rna_start_i: i64,
    rna_end_i: i64,
    /// Packed `12 * cluster_len`: slots `0..8` = Ch `0..8`, slots `8..12` = Ch `16..20`.
    rna_ch: Vec<f32>,
    /// Raw `max_s(sense_cov_s / norm_s)` over the cluster (`cluster_len` elements) for `Ch 20`.
    max_sense_cov: Vec<f64>,
    /// Per-sample normalized sense coverage (`n_rna * cluster_len`, populated when `n_rna > 1`) for `Ch 21`.
    norm_sense_per_sample: Vec<f64>,
    any_nasc_in_rna_span: bool,
    rna_cov_slices: Vec<&'a [(u32, u32, f32)]>,
    nasc_sense_10bp_slices: Vec<&'a [(u32, f32)]>,
    nasc_anti_10bp_slices: Vec<&'a [(u32, f32)]>,
    nasc_sense_1bp_slices: Vec<Cow<'a, [(u32, f32)]>>,
    nasc_anti_1bp_slices: Vec<Cow<'a, [(u32, f32)]>>,
    nasc_sense_rle_slices: Vec<&'a [(u32, u32, f32)]>,
    nasc_anti_rle_slices: Vec<&'a [(u32, u32, f32)]>,
}

impl<'a> ClusterFineCache<'a> {
    /// Clears all borrowed slice references so a thread-local cache can safely outlive a chunk.
    pub(crate) fn clear_borrowed_slices(&mut self) {
        self.rna_cov_slices.clear();
        self.nasc_sense_10bp_slices.clear();
        self.nasc_anti_10bp_slices.clear();
        self.nasc_sense_1bp_slices.clear();
        self.nasc_anti_1bp_slices.clear();
        self.nasc_sense_rle_slices.clear();
        self.nasc_anti_rle_slices.clear();
        self.any_nasc_in_rna_span = false;
    }
}

/// Pre-projected per-strand signals for a `TileGroup` so repeated coarse and fine
/// feature extractions avoid redundant RLE / read-end / junction projections.
pub struct BoundaryFeatureExtractor<'a> {
    tg: &'a TileGroup,
    calib: &'a CohortCalibration,
    strand: Strand,
    n_rna: usize,
    n_nasc: usize,
    rna_sense_cov: Vec<Vec<(u32, u32, f32)>>,
    rna_anti_cov: Vec<Vec<(u32, u32, f32)>>,
    rna_starts_5p: Vec<Vec<(u32, f32)>>,
    rna_ends_3p: Vec<Vec<(u32, f32)>>,
    rna_donors: Vec<Vec<(u32, f32)>>,
    rna_acceptors: Vec<Vec<(u32, f32)>>,
    nasc_sense_10bp: Vec<Vec<(u32, f32)>>,
    nasc_anti_10bp: Vec<Vec<(u32, f32)>>,
}

impl<'a> BoundaryFeatureExtractor<'a> {
    /// Constructs a cached feature extractor for `(tg, strand, calib)`.
    pub fn new(tg: &'a TileGroup, strand: Strand, calib: &'a CohortCalibration) -> Self {
        let n_rna = calib.num_rna();
        let n_nasc = calib.num_nascent();

        let mut rna_sense_cov = Vec::with_capacity(n_rna);
        let mut rna_anti_cov = Vec::with_capacity(n_rna);
        let mut rna_starts_5p = Vec::with_capacity(n_rna);
        let mut rna_ends_3p = Vec::with_capacity(n_rna);
        let mut rna_donors = Vec::with_capacity(n_rna);
        let mut rna_acceptors = Vec::with_capacity(n_rna);

        for s in 0..n_rna {
            let mode = calib
                .rna
                .get(s)
                .map(|c| c.strand_mode)
                .unwrap_or(StrandMode::Unstranded);
            let (sc, ac) = tg.rna_sense_antisense_cov(s, strand, calib);
            rna_sense_cov.push(sc);
            rna_anti_cov.push(ac);
            rna_starts_5p.push(tg.rna_resolved_starts_5p(s, strand, calib));
            rna_ends_3p.push(tg.rna_resolved_ends_3p(s, strand, calib));

            let juncs = tg.rna_resolved_junctions(s, calib);
            let (don, acc) = if juncs.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                project_junction_endpoints(&juncs, strand, mode)
            };
            rna_donors.push(don);
            rna_acceptors.push(acc);
        }

        let opp_strand = strand.flip();
        let mut nasc_sense_10bp = Vec::with_capacity(n_nasc);
        let mut nasc_anti_10bp = Vec::with_capacity(n_nasc);

        for m in 0..n_nasc {
            nasc_sense_10bp.push(tg.nascent_active_10bp(m, strand, calib));
            nasc_anti_10bp.push(tg.nascent_active_10bp(m, opp_strand, calib));
        }

        Self {
            tg,
            calib,
            strand,
            n_rna,
            n_nasc,
            rna_sense_cov,
            rna_anti_cov,
            rna_starts_5p,
            rna_ends_3p,
            rna_donors,
            rna_acceptors,
            nasc_sense_10bp,
            nasc_anti_10bp,
        }
    }

    #[inline]
    pub fn strand(&self) -> Strand {
        self.strand
    }

    #[inline]
    pub fn tile_group(&self) -> &'a TileGroup {
        self.tg
    }

    #[inline]
    fn mean_pre_mrna_ratio(&self) -> f32 {
        if self.n_rna == 0 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        for s in 0..self.n_rna {
            sum += self
                .calib
                .rna
                .get(s)
                .map(|c| c.pre_mrna_ratio as f64)
                .unwrap_or(0.02);
        }
        ((sum / (self.n_rna as f64)).clamp(0.0, 1.0)) as f32
    }

    #[inline]
    fn n_rna_log_scale(&self) -> f32 {
        if self.n_rna == 0 {
            return 0.0;
        }
        (((self.n_rna as f64).ln_1p() / 12.0_f64.ln_1p()).clamp(0.0, 1.5)) as f32
    }

    /// Returns `true` when `[start, end)` is dominated by total-RNA (random-hexamer) libraries
    /// rather than polyA-selected libraries: always `true` for pure total-RNA cohorts, `false`
    /// for pure polyA+ cohorts, and `total_norm_cov >= 0.5 * all_norm_cov` in mixed cohorts.
    pub fn is_total_rna_dominated(&self, start: u32, end: u32, min_pre_mrna_ratio: f32) -> bool {
        if self.n_rna == 0 || self.calib.rna.is_empty() {
            return false;
        }
        let n_cmp = self.n_rna.min(self.calib.rna.len());
        let mut any_total = false;
        let mut all_total = true;
        for rna in &self.calib.rna[..n_cmp] {
            if rna.pre_mrna_ratio >= min_pre_mrna_ratio {
                any_total = true;
            } else {
                all_total = false;
            }
        }
        if !any_total {
            return false;
        }
        if all_total || end <= start {
            return all_total;
        }
        let mut total_norm = 0.0_f64;
        let mut all_norm = 0.0_f64;
        for s in 0..n_cmp {
            let sum = sum_rle_in_range(&self.rna_sense_cov[s], start, end);
            if sum <= 0.0 {
                continue;
            }
            let norm = (self.calib.rna[s].norm_factor as f64).max(1e-3);
            let nw = sum / norm;
            all_norm += nw;
            if self.calib.rna[s].pre_mrna_ratio >= min_pre_mrna_ratio {
                total_norm += nw;
            }
        }
        all_norm > 0.0 && total_norm >= 0.5 * all_norm
    }

    /// Computes per-sample mean RNA coverage and per-track mean nascent signal over `[start, end)`
    /// and resolves `(has_nascent_locus, matched_nascent_tracks)`.
    pub fn resolve_nascent_locus_tracks(&self, start: u32, end: u32) -> (bool, Vec<usize>) {
        if self.n_nasc == 0 || end <= start {
            return (false, Vec::new());
        }

        let span = (end - start) as f64;
        let mut rna_cov = Vec::with_capacity(self.n_rna);
        for rle in &self.rna_sense_cov {
            let sum = sum_rle_in_range(rle, start, end);
            rna_cov.push((sum / span) as f32);
        }

        let mut nasc_sig = Vec::with_capacity(self.n_nasc);
        let n_bins = (end - start).div_ceil(COARSE_BIN_SIZE).max(1) as f64;
        for bins in &self.nasc_sense_10bp {
            let sum = sum_10bp_bins_in_range(bins, start, end);
            nasc_sig.push((sum / n_bins) as f32);
        }

        let mut seen = Vec::new();
        let mut matched = Vec::new();
        let has_nasc = self.resolve_nascent_tracks_from_signals(
            &rna_cov,
            |m| {
                let nc = &self.calib.nascent[m];
                nasc_sig[m] > nc.noise_floor
                    || has_local_nascent_cluster(&self.nasc_sense_10bp[m], start, end, nc)
            },
            &mut seen,
            &mut matched,
        );
        (has_nasc, matched)
    }

    fn resolve_nascent_tracks_from_signals(
        &self,
        rna_cov: &[f32],
        track_has_signal: impl Fn(usize) -> bool,
        seen: &mut Vec<bool>,
        matched: &mut Vec<usize>,
    ) -> bool {
        matched.clear();
        if self.n_nasc == 0 {
            return false;
        }

        if self.n_rna == 0 {
            if (0..self.n_nasc).any(&track_has_signal) {
                for m in 0..self.n_nasc {
                    matched.push(m);
                }
                return true;
            }
            return false;
        }

        let any_rna_active = self
            .calib
            .rna
            .iter()
            .enumerate()
            .any(|(s, rc)| rna_cov.get(s).copied().unwrap_or(0.0) > 2.0 * rc.mu_bg);

        if !any_rna_active {
            // Pure nascent-only region on this strand (e.g. divergent PROMPT, eRNA, antisense TU):
            // do not require sense-strand RNA activity; enable tracks with active nascent signal.
            for m in 0..self.n_nasc {
                if track_has_signal(m) {
                    matched.push(m);
                }
            }
            return !matched.is_empty();
        }

        // Sense-strand RNA is active: enforce partial-nascent sample-affinity matching so
        // unmatched cell-type RNA loci keep nascent channels gated off.
        seen.resize(self.n_nasc, false);
        seen[..self.n_nasc].fill(false);
        for (s, rc) in self.calib.rna.iter().enumerate() {
            if rna_cov.get(s).copied().unwrap_or(0.0) > 2.0 * rc.mu_bg {
                for (m, slot) in seen.iter_mut().enumerate().take(self.n_nasc) {
                    if !*slot && self.calib.affinity.is_matched(s, m) && track_has_signal(m) {
                        *slot = true;
                    }
                }
            }
        }
        for (m, &ok) in seen[..self.n_nasc].iter().enumerate() {
            if ok {
                matched.push(m);
            }
        }
        !matched.is_empty()
    }

    /// Finds active padded `[start, end)` sub-regions within `[tg.start, tg.end)` so silent
    /// intergenic deserts, distant opposite-strand ghost loci, and isolated single-fragment
    /// unspliced noise blips are skipped while retaining full flanking and divergent/convergent
    /// antisense context (`±3 kb` around sense cores).
    pub fn find_active_regions(&self) -> Vec<(u32, u32)> {
        let tg_start = self.tg.start;
        let tg_end = self.tg.end;
        if tg_start >= tg_end {
            return Vec::new();
        }

        // Coalesces consecutive overlapping padded intervals within each sorted slice on-the-fly
        // so millions of dense reads/points never materialize a huge temporary Vec.
        let pad_span = |a: u32, b: u32| -> Option<(u32, u32)> {
            let ps = a.saturating_sub(ACTIVE_REGION_PAD_BP).max(tg_start);
            let pe = b.saturating_add(ACTIVE_REGION_PAD_BP).min(tg_end);
            let aligned_s = ((ps / COARSE_BIN_SIZE) * COARSE_BIN_SIZE).max(tg_start);
            let aligned_e = (pe.div_ceil(COARSE_BIN_SIZE) * COARSE_BIN_SIZE).min(tg_end);
            if aligned_s < aligned_e {
                Some((aligned_s, aligned_e))
            } else {
                None
            }
        };

        let push_sorted = |out: &mut Vec<(u32, u32)>, slice_start_idx: usize, s: u32, e: u32| {
            if out.len() > slice_start_idx {
                let last = out.last_mut().unwrap();
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    return;
                }
            }
            out.push((s, e));
        };

        let mut padded: Vec<(u32, u32)> = Vec::new();
        let mut sense_cores: Vec<(u32, u32)> = Vec::new();

        for s in 0..self.n_rna {
            let mu_bg = self.calib.rna.get(s).map(|c| c.mu_bg).unwrap_or(0.05);
            let cov_thresh = (1.5 * mu_bg).max(0.25);

            let idx0 = padded.len();
            let c0 = sense_cores.len();
            for &(a, b, w) in &self.rna_sense_cov[s] {
                if w >= cov_thresh && a < b {
                    if let Some((ps, pe)) = pad_span(a, b) {
                        push_sorted(&mut padded, idx0, ps, pe);
                    }
                    push_sorted(&mut sense_cores, c0, a, b);
                }
            }
            let idx0 = padded.len();
            let c0 = sense_cores.len();
            for &(p, w) in &self.rna_starts_5p[s] {
                if w >= 1.0 {
                    if let Some((ps, pe)) = pad_span(p, p.saturating_add(1)) {
                        push_sorted(&mut padded, idx0, ps, pe);
                    }
                    push_sorted(&mut sense_cores, c0, p, p.saturating_add(1));
                }
            }
            let idx0 = padded.len();
            let c0 = sense_cores.len();
            for &(p, w) in &self.rna_ends_3p[s] {
                if w >= 1.0 {
                    if let Some((ps, pe)) = pad_span(p, p.saturating_add(1)) {
                        push_sorted(&mut padded, idx0, ps, pe);
                    }
                    push_sorted(&mut sense_cores, c0, p, p.saturating_add(1));
                }
            }
            let idx0 = padded.len();
            let c0 = sense_cores.len();
            for &(p, w) in &self.rna_donors[s] {
                if w >= 1.0 {
                    if let Some((ps, pe)) = pad_span(p, p.saturating_add(1)) {
                        push_sorted(&mut padded, idx0, ps, pe);
                    }
                    push_sorted(&mut sense_cores, c0, p, p.saturating_add(1));
                }
            }
            let idx0 = padded.len();
            let c0 = sense_cores.len();
            for &(p, w) in &self.rna_acceptors[s] {
                if w >= 1.0 {
                    if let Some((ps, pe)) = pad_span(p, p.saturating_add(1)) {
                        push_sorted(&mut padded, idx0, ps, pe);
                    }
                    push_sorted(&mut sense_cores, c0, p, p.saturating_add(1));
                }
            }
        }

        // Collect active sense and opposite-strand nascent bins so faint divergent PROMPT/eRNA
        // pairs near strong opposite-strand nascent genes keep full Ch 10 context; post-merge
        // filtering still drops pure-antisense deserts with zero sense signal.
        for m in 0..self.n_nasc {
            let (nf, uq, res) = self
                .calib
                .nascent
                .get(m)
                .map(|c| (c.noise_floor, c.active_uq_norm, c.resolution))
                .unwrap_or((0.01, 1.0, NascentResolution::SingleNt3Prime));
            let strong_thresh = (2.0 * nf).max(0.25 * uq);
            let nasc_thresh = match res {
                NascentResolution::FragmentBody => (2.0 * nf).max(0.16 * uq).max(0.5),
                NascentResolution::SingleNt3Prime => strong_thresh,
            };
            let push_nasc_bins = |bins: &[(u32, f32)],
                                  out: &mut Vec<(u32, u32)>,
                                  add_core: bool,
                                  cores: &mut Vec<(u32, u32)>| {
                let idx0 = out.len();
                let c0 = cores.len();
                for (i, &(b, v)) in bins.iter().enumerate() {
                    if v <= 0.0 {
                        continue;
                    }
                    let keep = match res {
                        NascentResolution::SingleNt3Prime => {
                            v >= nasc_thresh
                                || (i > 0
                                    && bins[i - 1].1 > 0.0
                                    && b.saturating_sub(bins[i - 1].0) <= NASC_NEIGHBOR_MAX_DIST_BP)
                                || (i + 1 < bins.len()
                                    && bins[i + 1].1 > 0.0
                                    && bins[i + 1].0.saturating_sub(b) <= NASC_NEIGHBOR_MAX_DIST_BP)
                        }
                        NascentResolution::FragmentBody => {
                            if v >= strong_thresh {
                                true
                            } else if v >= nasc_thresh {
                                let has_left = bins[..i]
                                    .iter()
                                    .rev()
                                    .take_while(|&&(jb, _)| {
                                        b.saturating_sub(jb) <= NASC_NEIGHBOR_MAX_DIST_BP
                                    })
                                    .any(|&(_, jv)| jv >= nasc_thresh);
                                let has_right = bins[i + 1..]
                                    .iter()
                                    .take_while(|&&(jb, _)| {
                                        jb.saturating_sub(b) <= NASC_NEIGHBOR_MAX_DIST_BP
                                    })
                                    .any(|&(_, jv)| jv >= nasc_thresh);
                                has_left || has_right
                            } else {
                                false
                            }
                        }
                    };
                    if !keep {
                        continue;
                    }
                    let be = b.saturating_add(COARSE_BIN_SIZE);
                    if let Some((ps, pe)) = pad_span(b, be) {
                        push_sorted(out, idx0, ps, pe);
                    }
                    if add_core {
                        push_sorted(cores, c0, b, be);
                    }
                }
            };
            push_nasc_bins(
                &self.nasc_sense_10bp[m],
                &mut padded,
                true,
                &mut sense_cores,
            );
            push_nasc_bins(
                &self.nasc_anti_10bp[m],
                &mut padded,
                false,
                &mut sense_cores,
            );
        }

        let mut merged_sc: Vec<(u32, u32)> = Vec::new();
        if !sense_cores.is_empty() {
            sense_cores.sort_unstable();
            merged_sc.reserve(sense_cores.len());
            for (s, e) in sense_cores {
                if let Some(last) = merged_sc.last_mut() {
                    if s <= last.1 {
                        last.1 = last.1.max(e);
                        continue;
                    }
                }
                merged_sc.push((s, e));
            }
        }

        if self.n_nasc > 0 {
            // In joint RNA+nascent cohorts, preserve full antisense RNA spans so antisense TUs
            // and divergent PROMPTs sitting inside opposite-strand genes retain exact coarse
            // active-region boundaries.
            for s in 0..self.n_rna {
                let mu_bg = self.calib.rna.get(s).map(|c| c.mu_bg).unwrap_or(0.05);
                let cov_thresh = (1.5 * mu_bg).max(0.25);
                let idx0 = padded.len();
                for &(a, b, w) in &self.rna_anti_cov[s] {
                    if w >= cov_thresh && a < b {
                        if let Some((ps, pe)) = pad_span(a, b) {
                            push_sorted(&mut padded, idx0, ps, pe);
                        }
                    }
                }
            }
        } else if !merged_sc.is_empty() {
            // In pure-RNA cohorts, preserve divergent TSS / convergent TES antisense Ch 2 context
            // within ±ANTI_CTX_RADIUS_BP of any sense core without evaluating distant
            // opposite-strand gene bodies.
            for s in 0..self.n_rna {
                let mu_bg = self.calib.rna.get(s).map(|c| c.mu_bg).unwrap_or(0.05);
                let cov_thresh = (1.5 * mu_bg).max(0.25);
                let idx0 = padded.len();
                let mut sc_idx = 0usize;
                for &(a, b, w) in &self.rna_anti_cov[s] {
                    if w < cov_thresh || a >= b {
                        continue;
                    }
                    while sc_idx < merged_sc.len()
                        && merged_sc[sc_idx].1.saturating_add(ANTI_CTX_RADIUS_BP) < a
                    {
                        sc_idx += 1;
                    }
                    if sc_idx < merged_sc.len() {
                        let (cs, ce) = merged_sc[sc_idx];
                        if cs.saturating_sub(ANTI_CTX_RADIUS_BP) <= b {
                            let ca = a.max(cs.saturating_sub(ANTI_CTX_RADIUS_BP));
                            let cb = b.min(ce.saturating_add(ANTI_CTX_RADIUS_BP));
                            if ca < cb {
                                if let Some((ps, pe)) = pad_span(ca, cb) {
                                    push_sorted(&mut padded, idx0, ps, pe);
                                }
                            }
                        }
                    }
                }
            }
        }

        if padded.is_empty() {
            return Vec::new();
        }

        padded.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(padded.len());
        for (s, e) in padded {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }

        // Post-merge standalone region filter: never splits or shifts any real gene's active
        // region boundary; skips disconnected pure-antisense ghosts and isolated <= 1 PE-fragment
        // unspliced noise blips.
        merged.retain(|&(rs, re)| self.is_standalone_region_worthy(rs, re));
        merged
    }

    fn is_standalone_region_worthy(&self, rs: u32, re: u32) -> bool {
        // Any sense nascent signal keeps the region unconditionally.
        for bins in self.nasc_sense_10bp.iter().take(self.n_nasc) {
            let sl = slice_points(bins, rs, re);
            if sl.iter().any(|&(_, v)| v > 0.0) {
                return true;
            }
        }
        // Any splice junction (including multimappers w > 0) keeps the region unconditionally.
        for s in 0..self.n_rna {
            if slice_points(&self.rna_donors[s], rs, re)
                .iter()
                .any(|&(_, w)| w > 0.0)
                || slice_points(&self.rna_acceptors[s], rs, re)
                    .iter()
                    .any(|&(_, w)| w > 0.0)
            {
                return true;
            }
        }
        // Check sense RNA coverage presence and peak depth across all samples.
        let mut any_sense = false;
        let mut max_single_w = 0.0_f32;
        for rle in self.rna_sense_cov.iter().take(self.n_rna) {
            for &(a, b, w) in slice_rle(rle, rs, re) {
                if w <= 0.0 || a >= b {
                    continue;
                }
                let ca = a.max(rs);
                let cb = b.min(re);
                if ca < cb {
                    any_sense = true;
                    max_single_w = max_single_w.max(w);
                    if max_single_w >= 3.0 {
                        return true;
                    }
                }
            }
        }
        if !any_sense {
            return false;
        }
        let mut sum_starts = 0.0_f32;
        let mut sum_ends = 0.0_f32;
        for s in 0..self.n_rna {
            for &(_, w) in slice_points(&self.rna_starts_5p[s], rs, re) {
                if w > 0.0 {
                    sum_starts += w;
                }
            }
            for &(_, w) in slice_points(&self.rna_ends_3p[s], rs, re) {
                if w > 0.0 {
                    sum_ends += w;
                }
            }
        }
        // Skip isolated <= 1 PE fragment (<= 2 read alignments, max depth <= 2x).
        !(sum_starts <= 2.0 && sum_ends <= 2.0 && max_single_w <= 2.0)
    }

    /// Populates a compact per-coarse-bin signal bitmask over `[chunk_s, chunk_s + chunk_len * 10)`
    /// for sense-gated and SNR-gated fine 1-bp window selection.
    pub(crate) fn fill_chunk_bin_flags(&self, chunk_s: u32, chunk_len: usize, out: &mut Vec<u8>) {
        out.resize(chunk_len, 0);
        out[..chunk_len].fill(0);
        if chunk_len == 0 {
            return;
        }
        let chunk_e = chunk_s.saturating_add((chunk_len as u32) * COARSE_BIN_SIZE);
        let multi_sample = self.n_rna > 1;

        for s in 0..self.n_rna {
            let rle = slice_rle(&self.rna_sense_cov[s], chunk_s, chunk_e);
            for &(a, b, w) in rle {
                if w <= 0.0 || a >= b {
                    continue;
                }
                let cs = a.max(chunk_s);
                let ce = b.min(chunk_e);
                if cs >= ce {
                    continue;
                }
                let b0 = ((cs - chunk_s) / COARSE_BIN_SIZE) as usize;
                let b1 = ((ce - chunk_s).div_ceil(COARSE_BIN_SIZE) as usize).min(chunk_len);
                let mask = if multi_sample {
                    if w >= 2.0 {
                        BIN_FLAG_CUR_SAMPLE | BIN_FLAG_RNA_MULTI
                    } else {
                        BIN_FLAG_CUR_SAMPLE
                    }
                } else if w >= 2.0 {
                    BIN_FLAG_RNA_SENSE | BIN_FLAG_RNA_MULTI
                } else {
                    BIN_FLAG_RNA_SENSE
                };
                for slot in &mut out[b0..b1] {
                    *slot |= mask;
                }
            }
            for pts in [&self.rna_starts_5p[s], &self.rna_ends_3p[s]] {
                let sl = slice_points(pts, chunk_s, chunk_e);
                for &(p, w) in sl {
                    if w >= 1.0 {
                        let b = ((p - chunk_s) / COARSE_BIN_SIZE) as usize;
                        if b < chunk_len {
                            out[b] |= if multi_sample {
                                BIN_FLAG_CUR_SAMPLE
                            } else {
                                BIN_FLAG_RNA_SENSE
                            };
                            if w >= 2.0 {
                                out[b] |= BIN_FLAG_RNA_MULTI;
                            }
                        }
                    }
                }
            }
            for pts in [&self.rna_donors[s], &self.rna_acceptors[s]] {
                let sl = slice_points(pts, chunk_s, chunk_e);
                for &(p, w) in sl {
                    if w > 0.0 {
                        let b = ((p - chunk_s) / COARSE_BIN_SIZE) as usize;
                        if b < chunk_len {
                            out[b] |= BIN_FLAG_RNA_SENSE | BIN_FLAG_RNA_JUNC;
                        }
                    }
                }
            }
            if multi_sample {
                for slot in &mut out[..chunk_len] {
                    let v = *slot;
                    if (v & BIN_FLAG_CUR_SAMPLE) != 0 {
                        let upgraded = if (v & BIN_FLAG_RNA_SENSE) != 0 {
                            BIN_FLAG_RNA_SENSE | BIN_FLAG_RNA_MULTI
                        } else {
                            BIN_FLAG_RNA_SENSE
                        };
                        *slot = (v & !BIN_FLAG_CUR_SAMPLE) | upgraded;
                    }
                }
            }
        }

        for bins in self.nasc_sense_10bp.iter().take(self.n_nasc) {
            let sl = slice_points(bins, chunk_s, chunk_e);
            for &(p, v) in sl {
                if v > 0.0 {
                    let b = ((p - chunk_s) / COARSE_BIN_SIZE) as usize;
                    if b < chunk_len {
                        out[b] |= BIN_FLAG_NASC_SENSE;
                    }
                }
            }
        }
    }

    /// Extracts coarse 10-bp features `[16, n_bins]` in genomic bin order over `[reg_start, reg_end)`.
    pub fn extract_coarse(&self, reg_start: u32, reg_end: u32) -> Vec<f32> {
        let (has_nasc, matched) = self.resolve_nascent_locus_tracks(reg_start, reg_end);
        self.extract_coarse_with_nascent_override(reg_start, reg_end, has_nasc, &matched)
    }

    /// Extracts coarse 10-bp features `[16, n_bins]` with explicit nascent gating & track indices
    /// (useful for exact parity verification in `training/` and `tests/`).
    pub fn extract_coarse_with_nascent_override(
        &self,
        reg_start: u32,
        reg_end: u32,
        has_nascent: bool,
        matched_tracks: &[usize],
    ) -> Vec<f32> {
        let mut scratch = FeatureScratch::default();
        let mut feats = Vec::new();
        self.extract_coarse_with_nascent_override_into(
            reg_start,
            reg_end,
            has_nascent,
            matched_tracks,
            &mut scratch,
            &mut feats,
        );
        feats
    }

    /// Allocation-reusing variant of `extract_coarse_with_nascent_override`.
    pub fn extract_coarse_with_nascent_override_into(
        &self,
        reg_start: u32,
        reg_end: u32,
        has_nascent: bool,
        matched_tracks: &[usize],
        scratch: &mut FeatureScratch,
        feats: &mut Vec<f32>,
    ) {
        if reg_start >= reg_end {
            feats.clear();
            return;
        }
        let n_bins = (reg_end - reg_start).div_ceil(COARSE_BIN_SIZE) as usize;
        feats.resize(NUM_BOUNDARY_CHANNELS * n_bins, 0.0);
        feats.fill(0.0);

        scratch.bin_widths.resize(n_bins, 0);
        for (b, w) in scratch.bin_widths[..n_bins].iter_mut().enumerate() {
            let bs = reg_start + (b as u32) * COARSE_BIN_SIZE;
            let be = (bs + COARSE_BIN_SIZE).min(reg_end);
            *w = be - bs;
        }

        // RNA channels 0..8, 13, and 16..24
        if self.n_rna > 0 {
            scratch.sum_sense_cov.resize(n_bins, 0.0);
            scratch.sum_sense_cov[..n_bins].fill(0.0);
            scratch.max_sense_cov.resize(n_bins, 0.0);
            scratch.max_sense_cov[..n_bins].fill(0.0);
            scratch.sum_anti_cov.resize(n_bins, 0.0);
            scratch.sum_anti_cov[..n_bins].fill(0.0);
            scratch.active_cnt.resize(n_bins, 0);
            scratch.active_cnt[..n_bins].fill(0);

            if scratch.sparse_sum_5p.len() < n_bins {
                scratch.sparse_sum_5p.resize(n_bins, 0.0);
                scratch.sparse_max_5p.resize(n_bins, 0.0);
                scratch.sparse_sum_3p.resize(n_bins, 0.0);
                scratch.sparse_max_3p.resize(n_bins, 0.0);
                scratch.sparse_sum_don.resize(n_bins, 0.0);
                scratch.sparse_max_don.resize(n_bins, 0.0);
                scratch.sparse_sum_acc.resize(n_bins, 0.0);
                scratch.sparse_max_acc.resize(n_bins, 0.0);
            }
            scratch.dirty_5p.clear();
            scratch.dirty_3p.clear();
            scratch.dirty_don.clear();
            scratch.dirty_acc.clear();

            scratch.tmp_cov.resize(n_bins, 0.0);
            scratch.tmp_cov[..n_bins].fill(0.0);
            scratch.tmp_anti.resize(n_bins, 0.0);
            scratch.tmp_anti[..n_bins].fill(0.0);
            scratch.tmp_ev.resize(n_bins, 0.0);
            scratch.tmp_ev[..n_bins].fill(0.0);
            if self.n_rna > 1 {
                scratch.norm_sense_all.resize(self.n_rna * n_bins, 0.0);
                scratch.norm_sense_all[..self.n_rna * n_bins].fill(0.0);
            }

            let sum_sense_cov = &mut scratch.sum_sense_cov[..n_bins];
            let max_sense_cov = &mut scratch.max_sense_cov[..n_bins];
            let sum_anti_cov = &mut scratch.sum_anti_cov[..n_bins];
            let active_cnt = &mut scratch.active_cnt[..n_bins];
            let tmp_cov = &mut scratch.tmp_cov[..n_bins];
            let tmp_anti = &mut scratch.tmp_anti[..n_bins];
            let tmp_ev = &mut scratch.tmp_ev[..n_bins];
            let dirty_ev = &mut scratch.dirty_ev;

            let n_rna_f = self.n_rna as f64;
            for s in 0..self.n_rna {
                let rc = &self.calib.rna[s];
                let norm_s = rc.norm_factor.max(1.0) as f64;
                let active_thresh = (2.0 * (rc.mu_bg as f64)).max(0.5);

                let (cov_lo, cov_hi) = accumulate_rle_bin_means_range(
                    &self.rna_sense_cov[s],
                    reg_start,
                    reg_end,
                    tmp_cov,
                );

                let anti_slice = slice_rle(&self.rna_anti_cov[s], reg_start, reg_end);
                if anti_slice.is_empty() {
                    if cov_lo < cov_hi {
                        if self.n_rna > 1 {
                            let ns_row = &mut scratch.norm_sense_all[s * n_bins..(s + 1) * n_bins];
                            for b in cov_lo..cov_hi {
                                let c = tmp_cov[b];
                                if c > active_thresh {
                                    active_cnt[b] += 1;
                                }
                                let cn = c / norm_s;
                                ns_row[b] = cn;
                                sum_sense_cov[b] += cn;
                                if cn > max_sense_cov[b] {
                                    max_sense_cov[b] = cn;
                                }
                            }
                        } else {
                            for b in cov_lo..cov_hi {
                                let c = tmp_cov[b];
                                if c > active_thresh {
                                    active_cnt[b] += 1;
                                }
                                let cn = c / norm_s;
                                sum_sense_cov[b] += cn;
                                if cn > max_sense_cov[b] {
                                    max_sense_cov[b] = cn;
                                }
                            }
                        }
                        tmp_cov[cov_lo..cov_hi].fill(0.0);
                    }
                } else {
                    let (a_lo, a_hi) =
                        accumulate_rle_bin_means_range(anti_slice, reg_start, reg_end, tmp_anti);
                    let scan_lo = cov_lo.min(a_lo);
                    let scan_hi = cov_hi.max(a_hi);
                    if scan_lo < scan_hi {
                        if self.n_rna > 1 {
                            let ns_row = &mut scratch.norm_sense_all[s * n_bins..(s + 1) * n_bins];
                            for b in scan_lo..scan_hi {
                                let c = tmp_cov[b];
                                if c > active_thresh {
                                    active_cnt[b] += 1;
                                }
                                let cn = c / norm_s;
                                ns_row[b] = cn;
                                sum_sense_cov[b] += cn;
                                if cn > max_sense_cov[b] {
                                    max_sense_cov[b] = cn;
                                }
                                sum_anti_cov[b] += tmp_anti[b] / norm_s;
                            }
                        } else {
                            for b in scan_lo..scan_hi {
                                let c = tmp_cov[b];
                                if c > active_thresh {
                                    active_cnt[b] += 1;
                                }
                                let cn = c / norm_s;
                                sum_sense_cov[b] += cn;
                                if cn > max_sense_cov[b] {
                                    max_sense_cov[b] = cn;
                                }
                                sum_anti_cov[b] += tmp_anti[b] / norm_s;
                            }
                        }
                    }
                    if cov_lo < cov_hi {
                        tmp_cov[cov_lo..cov_hi].fill(0.0);
                    }
                    if a_lo < a_hi {
                        tmp_anti[a_lo..a_hi].fill(0.0);
                    }
                }

                let mut accum_sparse_bins =
                    |pts: &[(u32, f32)],
                     sum_out: &mut [f64],
                     max_out: &mut [f64],
                     dirty_union: &mut Vec<usize>| {
                        if pts.is_empty() {
                            return;
                        }
                        let idx = pts.partition_point(|&(p, _)| p < reg_start);
                        dirty_ev.clear();
                        for &(p, w) in &pts[idx..] {
                            if p >= reg_end {
                                break;
                            }
                            let b = ((p - reg_start) / COARSE_BIN_SIZE) as usize;
                            if b < n_bins {
                                if tmp_ev[b] == 0.0 && w != 0.0 {
                                    dirty_ev.push(b);
                                }
                                tmp_ev[b] += w as f64;
                            }
                        }
                        for &b in dirty_ev.iter() {
                            let vn = tmp_ev[b] / norm_s;
                            tmp_ev[b] = 0.0;
                            if sum_out[b] == 0.0 && max_out[b] == 0.0 {
                                dirty_union.push(b);
                            }
                            sum_out[b] += vn;
                            if vn > max_out[b] {
                                max_out[b] = vn;
                            }
                        }
                    };
                accum_sparse_bins(
                    &self.rna_starts_5p[s],
                    &mut scratch.sparse_sum_5p[..n_bins],
                    &mut scratch.sparse_max_5p[..n_bins],
                    &mut scratch.dirty_5p,
                );
                accum_sparse_bins(
                    &self.rna_ends_3p[s],
                    &mut scratch.sparse_sum_3p[..n_bins],
                    &mut scratch.sparse_max_3p[..n_bins],
                    &mut scratch.dirty_3p,
                );
                accum_sparse_bins(
                    &self.rna_donors[s],
                    &mut scratch.sparse_sum_don[..n_bins],
                    &mut scratch.sparse_max_don[..n_bins],
                    &mut scratch.dirty_don,
                );
                accum_sparse_bins(
                    &self.rna_acceptors[s],
                    &mut scratch.sparse_sum_acc[..n_bins],
                    &mut scratch.sparse_max_acc[..n_bins],
                    &mut scratch.dirty_acc,
                );
            }

            compute_rna_cov_step_contrast_into(
                &scratch.max_sense_cov[..n_bins],
                self.strand,
                RNA_STEP_COARSE_W,
                &mut scratch.pref,
                &mut scratch.step_c,
            );
            compute_sample_profile_dissim_into(
                if self.n_rna > 1 {
                    &scratch.norm_sense_all[..self.n_rna * n_bins]
                } else {
                    &[]
                },
                self.n_rna,
                n_bins,
                SAMPLE_DISSIM_COARSE_W,
                &mut scratch.dissim_pref,
                &mut scratch.dissim_c,
            );

            let mean_pre_mrna = self.mean_pre_mrna_ratio();
            let n_rna_scale = self.n_rna_log_scale();

            for b in 0..n_bins {
                let sc = scratch.sum_sense_cov[b];
                if sc != 0.0 {
                    feats[b] = (sc / n_rna_f).ln_1p() as f32;
                }
                let mc = scratch.max_sense_cov[b];
                if mc != 0.0 {
                    feats[n_bins + b] = mc.ln_1p() as f32;
                }
                let ac = scratch.sum_anti_cov[b];
                if ac != 0.0 {
                    feats[2 * n_bins + b] = (ac / n_rna_f).ln_1p() as f32;
                }
                let act = scratch.active_cnt[b];
                if act != 0 {
                    feats[7 * n_bins + b] = (act as f32) / (self.n_rna as f32);
                }
            }
            for &b in &scratch.dirty_5p {
                let s5 = scratch.sparse_sum_5p[b];
                let m5 = scratch.sparse_max_5p[b];
                scratch.sparse_sum_5p[b] = 0.0;
                scratch.sparse_max_5p[b] = 0.0;
                if s5 != 0.0 {
                    feats[3 * n_bins + b] = (s5 / n_rna_f).ln_1p() as f32;
                }
                if m5 != 0.0 {
                    feats[16 * n_bins + b] = m5.ln_1p() as f32;
                }
            }
            for &b in &scratch.dirty_3p {
                let s3 = scratch.sparse_sum_3p[b];
                let m3 = scratch.sparse_max_3p[b];
                scratch.sparse_sum_3p[b] = 0.0;
                scratch.sparse_max_3p[b] = 0.0;
                if s3 != 0.0 {
                    feats[4 * n_bins + b] = (s3 / n_rna_f).ln_1p() as f32;
                }
                if m3 != 0.0 {
                    feats[17 * n_bins + b] = m3.ln_1p() as f32;
                }
            }
            for &b in &scratch.dirty_don {
                let sd = scratch.sparse_sum_don[b];
                let md = scratch.sparse_max_don[b];
                scratch.sparse_sum_don[b] = 0.0;
                scratch.sparse_max_don[b] = 0.0;
                if sd != 0.0 {
                    feats[5 * n_bins + b] = (sd / n_rna_f).ln_1p() as f32;
                }
                if md != 0.0 {
                    feats[18 * n_bins + b] = md.ln_1p() as f32;
                }
            }
            for &b in &scratch.dirty_acc {
                let sa = scratch.sparse_sum_acc[b];
                let ma = scratch.sparse_max_acc[b];
                scratch.sparse_sum_acc[b] = 0.0;
                scratch.sparse_max_acc[b] = 0.0;
                if sa != 0.0 {
                    feats[6 * n_bins + b] = (sa / n_rna_f).ln_1p() as f32;
                }
                if ma != 0.0 {
                    feats[19 * n_bins + b] = ma.ln_1p() as f32;
                }
            }
            feats[13 * n_bins..14 * n_bins].fill(1.0);
            feats[20 * n_bins..21 * n_bins].copy_from_slice(&scratch.step_c[..n_bins]);
            feats[21 * n_bins..22 * n_bins].copy_from_slice(&scratch.dissim_c[..n_bins]);
            feats[22 * n_bins..23 * n_bins].fill(mean_pre_mrna);
            feats[23 * n_bins..24 * n_bins].fill(n_rna_scale);
        }

        // Nascent channels 9..=13, 15, 16
        if has_nascent && !matched_tracks.is_empty() {
            let tg_start = self.tg.start;
            let tg_end = self.tg.end;
            // Extend contrast context by ±2000 bp within [tg_start, tg_end)
            let pad_left_bp = (TERM_HALF_BP as u32).max(PAUSE_FAR_BP as u32);
            let pad_right_bp = PAUSE_FAR_BP as u32;
            let ctx_start_raw = reg_start.saturating_sub(pad_left_bp).max(tg_start);
            let ctx_start = reg_start.saturating_sub(
                (reg_start - ctx_start_raw).div_ceil(COARSE_BIN_SIZE) * COARSE_BIN_SIZE,
            );
            let left_bins = ((reg_start - ctx_start) / COARSE_BIN_SIZE) as usize;
            let ctx_end = reg_end.saturating_add(pad_right_bp).min(tg_end);
            let right_bins = if ctx_end > reg_end {
                (ctx_end - reg_end).div_ceil(COARSE_BIN_SIZE) as usize
            } else {
                0
            };
            let ext_bins = left_bins + n_bins + right_bins;
            let ext_start = reg_start - (left_bins as u32) * COARSE_BIN_SIZE;
            let ext_end = ext_start + (ext_bins as u32) * COARSE_BIN_SIZE;

            scratch.sum_sense_ext.resize(ext_bins, 0.0);
            scratch.sum_sense_ext[..ext_bins].fill(0.0);
            scratch.max_sense_nasc.resize(n_bins, 0.0);
            scratch.max_sense_nasc[..n_bins].fill(0.0);
            scratch.sum_anti_nasc.resize(n_bins, 0.0);
            scratch.sum_anti_nasc[..n_bins].fill(0.0);

            scratch.tmp_ext.resize(ext_bins, 0.0);
            scratch.tmp_anti_nasc.resize(n_bins, 0.0);
            scratch.mean_sense_ext.resize(ext_bins, 0.0);

            let sum_sense_ext = &mut scratch.sum_sense_ext[..ext_bins];
            let max_sense = &mut scratch.max_sense_nasc[..n_bins];
            let sum_anti = &mut scratch.sum_anti_nasc[..n_bins];
            let tmp_ext = &mut scratch.tmp_ext[..ext_bins];
            let tmp_anti = &mut scratch.tmp_anti_nasc[..n_bins];
            let mean_sense_ext = &mut scratch.mean_sense_ext[..ext_bins];

            let mut any_single_nt = false;
            let m_f = matched_tracks.len() as f64;

            for &m in matched_tracks {
                let nc = &self.calib.nascent[m];
                if nc.resolution == NascentResolution::SingleNt3Prime {
                    any_single_nt = true;
                }
                let norm_m = nc.active_uq_norm.max(1e-3) as f64;

                tmp_ext.fill(0.0);
                accumulate_10bp_bins(&self.nasc_sense_10bp[m], ext_start, ext_end, tmp_ext);
                for i in 0..ext_bins {
                    sum_sense_ext[i] += tmp_ext[i] / norm_m;
                }
                for b in 0..n_bins {
                    let vn = tmp_ext[left_bins + b] / norm_m;
                    if vn > max_sense[b] {
                        max_sense[b] = vn;
                    }
                }

                tmp_anti.fill(0.0);
                accumulate_10bp_bins(&self.nasc_anti_10bp[m], reg_start, reg_end, tmp_anti);
                for b in 0..n_bins {
                    sum_anti[b] += tmp_anti[b] / norm_m;
                }
            }

            for i in 0..ext_bins {
                mean_sense_ext[i] = sum_sense_ext[i] / m_f;
            }

            compute_nascent_contrasts_into(
                mean_sense_ext,
                left_bins,
                n_bins,
                COARSE_BIN_SIZE as usize,
                self.strand,
                &mut scratch.pref,
                &mut scratch.pause_c,
                &mut scratch.term_c,
            );

            let single_nt_flag = if any_single_nt { 1.0_f32 } else { 0.0_f32 };
            for b in 0..n_bins {
                feats[8 * n_bins + b] = mean_sense_ext[left_bins + b].ln_1p() as f32;
                feats[9 * n_bins + b] = max_sense[b].ln_1p() as f32;
                feats[10 * n_bins + b] = (sum_anti[b] / m_f).ln_1p() as f32;
                feats[11 * n_bins + b] = scratch.pause_c[b];
                feats[12 * n_bins + b] = scratch.term_c[b];
                feats[14 * n_bins + b] = 1.0;
                feats[15 * n_bins + b] = single_nt_flag;
            }
        }
    }

    /// Pre-extracts cluster-wide 1-bp RNA channels (`0..8`) and nascent cluster slices
    /// covering `[rna_start_i, rna_end_i)` (clamped inside `[tg.start, tg.end)`) so
    /// overlapping fine windows avoid repeated RLE binary searches, allocations, and `ln_1p`.
    pub fn prepare_cluster_fine_cache<'b>(
        &'a self,
        rna_start_i: i64,
        rna_end_i: i64,
        scratch: &mut FeatureScratch,
        cache: &'b mut ClusterFineCache<'a>,
    ) {
        let tg_s_i = self.tg.start as i64;
        let tg_e_i = self.tg.end as i64;
        let cs_i = rna_start_i.max(tg_s_i);
        let ce_i = rna_end_i.min(tg_e_i);
        cache.rna_start_i = cs_i;
        cache.rna_end_i = ce_i;
        cache.rna_cov_slices.clear();
        cache.nasc_sense_10bp_slices.clear();
        cache.nasc_anti_10bp_slices.clear();
        cache.nasc_sense_1bp_slices.clear();
        cache.nasc_anti_1bp_slices.clear();
        cache.nasc_sense_rle_slices.clear();
        cache.nasc_anti_rle_slices.clear();
        cache.any_nasc_in_rna_span = false;

        if cs_i >= ce_i {
            cache.rna_ch.clear();
            cache.max_sense_cov.clear();
            cache.norm_sense_per_sample.clear();
            return;
        }
        let cs = cs_i as u32;
        let ce = ce_i as u32;
        let len = (ce - cs) as usize;

        if self.n_rna > 0 {
            cache.rna_ch.resize(12 * len, 0.0);
            cache.rna_ch[..12 * len].fill(0.0);
            cache.max_sense_cov.resize(len, 0.0);
            if self.n_rna > 1 {
                cache.norm_sense_per_sample.resize(self.n_rna * len, 0.0);
                cache.norm_sense_per_sample[..self.n_rna * len].fill(0.0);
            } else {
                cache.norm_sense_per_sample.clear();
            }

            scratch.sum_sense_cov.resize(len, 0.0);
            scratch.sum_sense_cov[..len].fill(0.0);
            scratch.max_sense_cov.resize(len, 0.0);
            scratch.max_sense_cov[..len].fill(0.0);
            scratch.sum_anti_cov.resize(len, 0.0);
            scratch.sum_anti_cov[..len].fill(0.0);
            scratch.active_cnt.resize(len, 0);
            scratch.active_cnt[..len].fill(0);

            if scratch.sparse_sum_5p.len() < len {
                scratch.sparse_sum_5p.resize(len, 0.0);
                scratch.sparse_max_5p.resize(len, 0.0);
                scratch.sparse_sum_3p.resize(len, 0.0);
                scratch.sparse_max_3p.resize(len, 0.0);
                scratch.sparse_sum_don.resize(len, 0.0);
                scratch.sparse_max_don.resize(len, 0.0);
                scratch.sparse_sum_acc.resize(len, 0.0);
                scratch.sparse_max_acc.resize(len, 0.0);
            }
            if scratch.tmp_ev.len() < len {
                scratch.tmp_ev.resize(len, 0.0);
            }
            scratch.dirty_5p.clear();
            scratch.dirty_3p.clear();
            scratch.dirty_don.clear();
            scratch.dirty_acc.clear();
            // Zero tmp_ev defensively across len only if any leftover non-zero from coarse; actually
            // coarse only uses sum_*/max_*, never tmp_ev, and sparse accum always cleans dirty_ev.
            scratch.tmp_ev[..len].fill(0.0);

            let sum_sense_cov = &mut scratch.sum_sense_cov[..len];
            let max_sense_cov = &mut scratch.max_sense_cov[..len];
            let sum_anti_cov = &mut scratch.sum_anti_cov[..len];
            let active_cnt = &mut scratch.active_cnt[..len];
            let tmp_ev = &mut scratch.tmp_ev[..len];
            let dirty_ev = &mut scratch.dirty_ev;

            let n_rna_f = self.n_rna as f64;
            for s in 0..self.n_rna {
                let rc = &self.calib.rna[s];
                let norm_s = rc.norm_factor.max(1.0) as f64;
                let active_thresh = (2.0 * (rc.mu_bg as f64)).max(0.5);

                let rle_s = slice_rle(&self.rna_sense_cov[s], cs, ce);
                cache.rna_cov_slices.push(rle_s);
                let sense_disjoint = rle_s.windows(2).all(|w| w[0].1 <= w[1].0);

                if sense_disjoint {
                    if self.n_rna > 1 {
                        let ns_row = &mut cache.norm_sense_per_sample[s * len..(s + 1) * len];
                        for &(rs, re, d) in rle_s {
                            if d == 0.0 {
                                continue;
                            }
                            let cs_r = rs.max(cs);
                            let ce_r = re.min(ce);
                            if cs_r >= ce_r {
                                continue;
                            }
                            let off0 = ((cs_r as i64) - cs_i) as usize;
                            let off1 = (((ce_r as i64) - cs_i) as usize).min(len);
                            let c = d as f64;
                            let cn = c / norm_s;
                            let is_act = c > active_thresh;
                            ns_row[off0..off1].fill(cn);
                            if is_act {
                                for a in &mut active_cnt[off0..off1] {
                                    *a += 1;
                                }
                            }
                            for i in off0..off1 {
                                sum_sense_cov[i] += cn;
                                if cn > max_sense_cov[i] {
                                    max_sense_cov[i] = cn;
                                }
                            }
                        }
                    } else {
                        for &(rs, re, d) in rle_s {
                            if d == 0.0 {
                                continue;
                            }
                            let cs_r = rs.max(cs);
                            let ce_r = re.min(ce);
                            if cs_r >= ce_r {
                                continue;
                            }
                            let off0 = ((cs_r as i64) - cs_i) as usize;
                            let off1 = (((ce_r as i64) - cs_i) as usize).min(len);
                            let c = d as f64;
                            let cn = c / norm_s;
                            if c > active_thresh {
                                for a in &mut active_cnt[off0..off1] {
                                    *a += 1;
                                }
                            }
                            for i in off0..off1 {
                                sum_sense_cov[i] += cn;
                                if cn > max_sense_cov[i] {
                                    max_sense_cov[i] = cn;
                                }
                            }
                        }
                    }
                } else {
                    scratch.tmp_cov.resize(len, 0.0);
                    let tmp_cov = &mut scratch.tmp_cov[..len];
                    tmp_cov.fill(0.0);
                    fill_rle_1bp(rle_s, cs_i, cs, ce, tmp_cov);
                    if self.n_rna > 1 {
                        let ns_row = &mut cache.norm_sense_per_sample[s * len..(s + 1) * len];
                        for i in 0..len {
                            let c = tmp_cov[i];
                            if c > active_thresh {
                                active_cnt[i] += 1;
                            }
                            let cn = c / norm_s;
                            ns_row[i] = cn;
                            sum_sense_cov[i] += cn;
                            if cn > max_sense_cov[i] {
                                max_sense_cov[i] = cn;
                            }
                        }
                    } else {
                        for i in 0..len {
                            let c = tmp_cov[i];
                            if c > active_thresh {
                                active_cnt[i] += 1;
                            }
                            let cn = c / norm_s;
                            sum_sense_cov[i] += cn;
                            if cn > max_sense_cov[i] {
                                max_sense_cov[i] = cn;
                            }
                        }
                    }
                }

                let anti_slice = slice_rle(&self.rna_anti_cov[s], cs, ce);
                if !anti_slice.is_empty() {
                    if anti_slice.windows(2).all(|w| w[0].1 <= w[1].0) {
                        for &(rs, re, d) in anti_slice {
                            if d == 0.0 {
                                continue;
                            }
                            let cs_r = rs.max(cs);
                            let ce_r = re.min(ce);
                            if cs_r >= ce_r {
                                continue;
                            }
                            let off0 = ((cs_r as i64) - cs_i) as usize;
                            let off1 = (((ce_r as i64) - cs_i) as usize).min(len);
                            let an = (d as f64) / norm_s;
                            for slot in &mut sum_anti_cov[off0..off1] {
                                *slot += an;
                            }
                        }
                    } else {
                        scratch.tmp_anti.resize(len, 0.0);
                        let tmp_anti = &mut scratch.tmp_anti[..len];
                        tmp_anti.fill(0.0);
                        fill_rle_1bp(anti_slice, cs_i, cs, ce, tmp_anti);
                        for i in 0..len {
                            sum_anti_cov[i] += tmp_anti[i] / norm_s;
                        }
                    }
                }

                let mut accum_sparse_1bp =
                    |pts: &[(u32, f32)],
                     sum_out: &mut [f64],
                     max_out: &mut [f64],
                     dirty_union: &mut Vec<usize>| {
                        if pts.is_empty() {
                            return;
                        }
                        let idx = pts.partition_point(|&(p, _)| p < cs);
                        dirty_ev.clear();
                        for &(p, w) in &pts[idx..] {
                            if p >= ce {
                                break;
                            }
                            let off = ((p as i64) - cs_i) as usize;
                            if off < len {
                                if tmp_ev[off] == 0.0 && w != 0.0 {
                                    dirty_ev.push(off);
                                }
                                tmp_ev[off] += w as f64;
                            }
                        }
                        for &off in dirty_ev.iter() {
                            let vn = tmp_ev[off] / norm_s;
                            tmp_ev[off] = 0.0;
                            if sum_out[off] == 0.0 && max_out[off] == 0.0 {
                                dirty_union.push(off);
                            }
                            sum_out[off] += vn;
                            if vn > max_out[off] {
                                max_out[off] = vn;
                            }
                        }
                    };
                accum_sparse_1bp(
                    &self.rna_starts_5p[s],
                    &mut scratch.sparse_sum_5p[..len],
                    &mut scratch.sparse_max_5p[..len],
                    &mut scratch.dirty_5p,
                );
                accum_sparse_1bp(
                    &self.rna_ends_3p[s],
                    &mut scratch.sparse_sum_3p[..len],
                    &mut scratch.sparse_max_3p[..len],
                    &mut scratch.dirty_3p,
                );
                accum_sparse_1bp(
                    &self.rna_donors[s],
                    &mut scratch.sparse_sum_don[..len],
                    &mut scratch.sparse_max_don[..len],
                    &mut scratch.dirty_don,
                );
                accum_sparse_1bp(
                    &self.rna_acceptors[s],
                    &mut scratch.sparse_sum_acc[..len],
                    &mut scratch.sparse_max_acc[..len],
                    &mut scratch.dirty_acc,
                );
            }

            cache.max_sense_cov[..len].copy_from_slice(max_sense_cov);
            for i in 0..len {
                let sc = sum_sense_cov[i];
                if sc != 0.0 {
                    cache.rna_ch[i] = (sc / n_rna_f).ln_1p() as f32;
                }
                let mc = max_sense_cov[i];
                if mc != 0.0 {
                    cache.rna_ch[len + i] = mc.ln_1p() as f32;
                }
                let ac = sum_anti_cov[i];
                if ac != 0.0 {
                    cache.rna_ch[2 * len + i] = (ac / n_rna_f).ln_1p() as f32;
                }
                let act = active_cnt[i];
                if act != 0 {
                    cache.rna_ch[7 * len + i] = (act as f32) / (self.n_rna as f32);
                }
            }
            for &off in &scratch.dirty_5p {
                let s5 = scratch.sparse_sum_5p[off];
                let m5 = scratch.sparse_max_5p[off];
                scratch.sparse_sum_5p[off] = 0.0;
                scratch.sparse_max_5p[off] = 0.0;
                if s5 != 0.0 {
                    cache.rna_ch[3 * len + off] = (s5 / n_rna_f).ln_1p() as f32;
                }
                if m5 != 0.0 {
                    cache.rna_ch[8 * len + off] = m5.ln_1p() as f32;
                }
            }
            for &off in &scratch.dirty_3p {
                let s3 = scratch.sparse_sum_3p[off];
                let m3 = scratch.sparse_max_3p[off];
                scratch.sparse_sum_3p[off] = 0.0;
                scratch.sparse_max_3p[off] = 0.0;
                if s3 != 0.0 {
                    cache.rna_ch[4 * len + off] = (s3 / n_rna_f).ln_1p() as f32;
                }
                if m3 != 0.0 {
                    cache.rna_ch[9 * len + off] = m3.ln_1p() as f32;
                }
            }
            for &off in &scratch.dirty_don {
                let sd = scratch.sparse_sum_don[off];
                let md = scratch.sparse_max_don[off];
                scratch.sparse_sum_don[off] = 0.0;
                scratch.sparse_max_don[off] = 0.0;
                if sd != 0.0 {
                    cache.rna_ch[5 * len + off] = (sd / n_rna_f).ln_1p() as f32;
                }
                if md != 0.0 {
                    cache.rna_ch[10 * len + off] = md.ln_1p() as f32;
                }
            }
            for &off in &scratch.dirty_acc {
                let sa = scratch.sparse_sum_acc[off];
                let ma = scratch.sparse_max_acc[off];
                scratch.sparse_sum_acc[off] = 0.0;
                scratch.sparse_max_acc[off] = 0.0;
                if sa != 0.0 {
                    cache.rna_ch[6 * len + off] = (sa / n_rna_f).ln_1p() as f32;
                }
                if ma != 0.0 {
                    cache.rna_ch[11 * len + off] = ma.ln_1p() as f32;
                }
            }
        } else {
            cache.rna_ch.clear();
            cache.max_sense_cov.clear();
            cache.norm_sense_per_sample.clear();
        }

        if self.n_nasc > 0 {
            let ext_cs = (cs_i - (PAUSE_FAR_BP as i64)).max(tg_s_i) as u32;
            let ext_ce = (ce_i + (PAUSE_FAR_BP as i64)).min(tg_e_i) as u32;
            let opp_strand = self.strand.flip();
            for m in 0..self.n_nasc {
                let s10 = slice_10bp_bins(&self.nasc_sense_10bp[m], ext_cs, ext_ce);
                let a10 = slice_10bp_bins(&self.nasc_anti_10bp[m], cs, ce);
                if !cache.any_nasc_in_rna_span && !slice_10bp_bins(s10, cs, ce).is_empty() {
                    cache.any_nasc_in_rna_span = true;
                }
                cache.nasc_sense_10bp_slices.push(s10);
                cache.nasc_anti_10bp_slices.push(a10);

                let (s1, sr): NascSliceOrRle<'a> =
                    match self.tg.nascent_active_1bp_slice(m, self.strand, self.calib) {
                        Some(sl) if !sl.is_empty() => {
                            (Cow::Borrowed(slice_points(sl, ext_cs, ext_ce)), &[])
                        }
                        _ => match self.tg.nascent_active_rle_slice(m, self.strand, self.calib) {
                            Some(rle) => (Cow::Borrowed(&[]), slice_rle(rle, ext_cs, ext_ce)),
                            None => (
                                Cow::Owned(self.tg.nascent_active_1bp(m, self.strand, self.calib)),
                                &[],
                            ),
                        },
                    };
                let (a1, ar): NascSliceOrRle<'a> = match self
                    .tg
                    .nascent_active_1bp_slice(m, opp_strand, self.calib)
                {
                    Some(sl) if !sl.is_empty() => (Cow::Borrowed(slice_points(sl, cs, ce)), &[]),
                    _ => match self.tg.nascent_active_rle_slice(m, opp_strand, self.calib) {
                        Some(rle) => (Cow::Borrowed(&[]), slice_rle(rle, cs, ce)),
                        None => (
                            Cow::Owned(self.tg.nascent_active_1bp(m, opp_strand, self.calib)),
                            &[],
                        ),
                    },
                };
                cache.nasc_sense_1bp_slices.push(s1);
                cache.nasc_anti_1bp_slices.push(a1);
                cache.nasc_sense_rle_slices.push(sr);
                cache.nasc_anti_rle_slices.push(ar);
            }
        }
    }

    /// Extracts 1-bp fine window features `[16, 513]` into `feats` using pre-extracted
    /// `ClusterFineCache` and reusable `FeatureScratch` (zero heap allocations).
    pub fn extract_fine_window_from_cluster_into(
        &self,
        center_pos: u32,
        cache: &ClusterFineCache<'a>,
        scratch: &mut FeatureScratch,
        feats: &mut Vec<f32>,
    ) {
        let len = FINE_WINDOW_LEN;
        feats.resize(NUM_BOUNDARY_CHANNELS * len, 0.0);
        feats.fill(0.0);

        let win_start_i = (center_pos as i64) - (FINE_HALF_WINDOW as i64);
        let win_end_i = win_start_i + (len as i64);
        let tg_s_i = self.tg.start as i64;
        let tg_e_i = self.tg.end as i64;

        let active_s_i = win_start_i.max(tg_s_i);
        let active_e_i = win_end_i.min(tg_e_i);
        let has_overlap = active_s_i < active_e_i;

        if self.n_rna > 0 {
            feats[13 * len..14 * len].fill(1.0);
            feats[22 * len..23 * len].fill(self.mean_pre_mrna_ratio());
            feats[23 * len..24 * len].fill(self.n_rna_log_scale());
            if has_overlap {
                let cluster_len = (cache.rna_end_i - cache.rna_start_i) as usize;
                let src_off = (active_s_i - cache.rna_start_i) as usize;
                let dst_off = (active_s_i - win_start_i) as usize;
                let copy_len = (active_e_i - active_s_i) as usize;
                for ch in 0..8 {
                    feats[ch * len + dst_off..ch * len + dst_off + copy_len].copy_from_slice(
                        &cache.rna_ch
                            [ch * cluster_len + src_off..ch * cluster_len + src_off + copy_len],
                    );
                }
                for k in 0..4 {
                    let ch_dst = 16 + k;
                    let ch_src = 8 + k;
                    feats[ch_dst * len + dst_off..ch_dst * len + dst_off + copy_len]
                        .copy_from_slice(
                            &cache.rna_ch[ch_src * cluster_len + src_off
                                ..ch_src * cluster_len + src_off + copy_len],
                        );
                }

                // Ch 20: window-local rna_cov_step_contrast (zero-padded outside [0..len))
                scratch.win_max_sense.resize(len, 0.0);
                scratch.win_max_sense[..len].fill(0.0);
                scratch.win_max_sense[dst_off..dst_off + copy_len]
                    .copy_from_slice(&cache.max_sense_cov[src_off..src_off + copy_len]);
                compute_rna_cov_step_contrast_into(
                    &scratch.win_max_sense[..len],
                    self.strand,
                    RNA_STEP_FINE_W,
                    &mut scratch.pref,
                    &mut scratch.step_c,
                );
                feats[20 * len..21 * len].copy_from_slice(&scratch.step_c[..len]);

                // Ch 21: window-local sample_profile_dissim (zero-padded outside [0..len))
                if self.n_rna > 1 {
                    scratch.win_norm_sense.resize(self.n_rna * len, 0.0);
                    scratch.win_norm_sense[..self.n_rna * len].fill(0.0);
                    for s in 0..self.n_rna {
                        let dst_s = s * len + dst_off;
                        let src_s = s * cluster_len + src_off;
                        scratch.win_norm_sense[dst_s..dst_s + copy_len]
                            .copy_from_slice(&cache.norm_sense_per_sample[src_s..src_s + copy_len]);
                    }
                    compute_sample_profile_dissim_into(
                        &scratch.win_norm_sense[..self.n_rna * len],
                        self.n_rna,
                        len,
                        SAMPLE_DISSIM_FINE_W,
                        &mut scratch.dissim_pref,
                        &mut scratch.dissim_c,
                    );
                    feats[21 * len..22 * len].copy_from_slice(&scratch.dissim_c[..len]);
                }
            }
        }

        if has_overlap && cache.any_nasc_in_rna_span {
            let act_s = active_s_i as u32;
            let act_e = active_e_i as u32;
            let has_nascent = self.resolve_nascent_locus_tracks_from_slices(
                act_s,
                act_e,
                &cache.rna_cov_slices,
                &cache.nasc_sense_10bp_slices,
                scratch,
            );
            if has_nascent && !scratch.matched_nasc.is_empty() {
                let pad = PAUSE_FAR_BP as i64;
                let ext_start_i = win_start_i - pad;
                let ext_end_i = win_end_i + pad;
                let ext_len = (ext_end_i - ext_start_i) as usize;
                let left_pad = (win_start_i - ext_start_i) as usize;
                let ext_act_s = ext_start_i.max(tg_s_i) as u32;
                let ext_act_e = ext_end_i.min(tg_e_i) as u32;

                scratch.sum_sense_ext.resize(ext_len, 0.0);
                scratch.sum_sense_ext[..ext_len].fill(0.0);
                scratch.max_sense_nasc.resize(len, 0.0);
                scratch.max_sense_nasc[..len].fill(0.0);
                scratch.sum_anti_nasc.resize(len, 0.0);
                scratch.sum_anti_nasc[..len].fill(0.0);
                scratch.tmp_ext.resize(ext_len, 0.0);
                scratch.tmp_anti_nasc.resize(len, 0.0);
                scratch.mean_sense_ext.resize(ext_len, 0.0);

                let sum_sense_ext = &mut scratch.sum_sense_ext[..ext_len];
                let max_sense = &mut scratch.max_sense_nasc[..len];
                let sum_anti = &mut scratch.sum_anti_nasc[..len];
                let tmp_ext = &mut scratch.tmp_ext[..ext_len];
                let tmp_anti = &mut scratch.tmp_anti_nasc[..len];
                let mean_sense_ext = &mut scratch.mean_sense_ext[..ext_len];

                let mut any_single_nt = false;
                let m_f = scratch.matched_nasc.len() as f64;

                tmp_ext[..ext_len].fill(0.0);
                tmp_anti[..len].fill(0.0);
                for &m in &scratch.matched_nasc {
                    let nc = &self.calib.nascent[m];
                    if nc.resolution == NascentResolution::SingleNt3Prime {
                        any_single_nt = true;
                    }
                    let norm_m = nc.active_uq_norm.max(1e-3) as f64;

                    if ext_act_s < ext_act_e {
                        let (lo, hi) = fill_nascent_rle_or_1bp_with_10bp_fallback(
                            cache.nasc_sense_rle_slices[m],
                            &cache.nasc_sense_1bp_slices[m],
                            cache.nasc_sense_10bp_slices[m],
                            ext_start_i,
                            ext_act_s,
                            ext_act_e,
                            tmp_ext,
                        );
                        if lo < hi {
                            for i in lo..hi {
                                sum_sense_ext[i] += tmp_ext[i] / norm_m;
                            }
                            let m_lo = lo.max(left_pad);
                            let m_hi = hi.min(left_pad + len);
                            if m_lo < m_hi {
                                for (&val, slot) in tmp_ext[m_lo..m_hi]
                                    .iter()
                                    .zip(max_sense[(m_lo - left_pad)..(m_hi - left_pad)].iter_mut())
                                {
                                    let vn = val / norm_m;
                                    if vn > *slot {
                                        *slot = vn;
                                    }
                                }
                            }
                            tmp_ext[lo..hi].fill(0.0);
                        }
                    }

                    let (alo, ahi) = fill_nascent_rle_or_1bp_with_10bp_fallback(
                        cache.nasc_anti_rle_slices[m],
                        &cache.nasc_anti_1bp_slices[m],
                        cache.nasc_anti_10bp_slices[m],
                        win_start_i,
                        act_s,
                        act_e,
                        tmp_anti,
                    );
                    if alo < ahi {
                        for i in alo..ahi {
                            sum_anti[i] += tmp_anti[i] / norm_m;
                        }
                        tmp_anti[alo..ahi].fill(0.0);
                    }
                }

                for i in 0..ext_len {
                    mean_sense_ext[i] = sum_sense_ext[i] / m_f;
                }

                compute_nascent_contrasts_into(
                    mean_sense_ext,
                    left_pad,
                    len,
                    1,
                    self.strand,
                    &mut scratch.pref,
                    &mut scratch.pause_c,
                    &mut scratch.term_c,
                );

                let single_nt_flag = if any_single_nt { 1.0_f32 } else { 0.0_f32 };
                for i in 0..len {
                    feats[8 * len + i] = mean_sense_ext[left_pad + i].ln_1p() as f32;
                    feats[9 * len + i] = max_sense[i].ln_1p() as f32;
                    feats[10 * len + i] = (sum_anti[i] / m_f).ln_1p() as f32;
                    feats[11 * len + i] = scratch.pause_c[i];
                    feats[12 * len + i] = scratch.term_c[i];
                    feats[14 * len + i] = 1.0;
                    feats[15 * len + i] = single_nt_flag;
                }
            }
        }
    }

    fn resolve_nascent_locus_tracks_from_slices(
        &self,
        start: u32,
        end: u32,
        rna_cov_slices: &[&[(u32, u32, f32)]],
        nasc_sense_10bp_slices: &[&[(u32, f32)]],
        scratch: &mut FeatureScratch,
    ) -> bool {
        if self.n_nasc == 0 || end <= start {
            scratch.matched_nasc.clear();
            return false;
        }
        let span = (end - start) as f64;
        scratch.rna_cov_loc.clear();
        for &rle in rna_cov_slices {
            let sum = sum_rle_in_range(rle, start, end);
            scratch.rna_cov_loc.push((sum / span) as f32);
        }

        scratch.nasc_sig_loc.clear();
        let n_bins = (end - start).div_ceil(COARSE_BIN_SIZE).max(1) as f64;
        for &bins in nasc_sense_10bp_slices {
            let sum = sum_10bp_bins_in_range(bins, start, end);
            scratch.nasc_sig_loc.push((sum / n_bins) as f32);
        }

        self.resolve_nascent_tracks_from_signals(
            &scratch.rna_cov_loc,
            |m| {
                let nc = &self.calib.nascent[m];
                scratch.nasc_sig_loc[m] > nc.noise_floor
                    || has_local_nascent_cluster(nasc_sense_10bp_slices[m], start, end, nc)
            },
            &mut scratch.seen_nasc,
            &mut scratch.matched_nasc,
        )
    }

    /// Extracts 1-bp fine window features `[16, 513]` centered at `center_pos`.
    pub fn extract_fine_window(&self, center_pos: u32) -> Vec<f32> {
        let win_start_i = (center_pos as i64) - (FINE_HALF_WINDOW as i64);
        let win_end_i = win_start_i + (FINE_WINDOW_LEN as i64);
        let q_start = win_start_i.max(self.tg.start as i64) as u32;
        let q_end = win_end_i.min(self.tg.end as i64).max(0) as u32;
        let (has_nasc, matched) = if q_start < q_end {
            self.resolve_nascent_locus_tracks(q_start, q_end)
        } else {
            (false, Vec::new())
        };
        self.extract_fine_window_with_nascent_override(center_pos, has_nasc, &matched)
    }

    /// Extracts 1-bp fine window features `[16, 513]` with explicit nascent gating.
    pub fn extract_fine_window_with_nascent_override(
        &self,
        center_pos: u32,
        has_nascent: bool,
        matched_tracks: &[usize],
    ) -> Vec<f32> {
        let len = FINE_WINDOW_LEN;
        let mut feats = vec![0.0_f32; NUM_BOUNDARY_CHANNELS * len];

        let win_start_i = (center_pos as i64) - (FINE_HALF_WINDOW as i64);
        let win_end_i = win_start_i + (len as i64);
        let tg_s_i = self.tg.start as i64;
        let tg_e_i = self.tg.end as i64;

        let active_s_i = win_start_i.max(tg_s_i);
        let active_e_i = win_end_i.min(tg_e_i);
        let has_overlap = active_s_i < active_e_i;

        if self.n_rna > 0 && has_overlap {
            let active_s = active_s_i as u32;
            let active_e = active_e_i as u32;

            let mut sum_sense_cov = vec![0.0_f64; len];
            let mut max_sense_cov = vec![0.0_f64; len];
            let mut sum_anti_cov = vec![0.0_f64; len];
            let mut sum_5p = vec![0.0_f64; len];
            let mut max_5p = vec![0.0_f64; len];
            let mut sum_3p = vec![0.0_f64; len];
            let mut max_3p = vec![0.0_f64; len];
            let mut sum_don = vec![0.0_f64; len];
            let mut max_don = vec![0.0_f64; len];
            let mut sum_acc = vec![0.0_f64; len];
            let mut max_acc = vec![0.0_f64; len];
            let mut active_cnt = vec![0_u32; len];
            let mut norm_sense_all = if self.n_rna > 1 {
                vec![0.0_f64; self.n_rna * len]
            } else {
                Vec::new()
            };

            let mut tmp_cov = vec![0.0_f64; len];
            let mut tmp_anti = vec![0.0_f64; len];
            let mut tmp_ev = vec![0.0_f64; len];

            let n_rna_f = self.n_rna as f64;
            for s in 0..self.n_rna {
                let rc = &self.calib.rna[s];
                let norm_s = rc.norm_factor.max(1.0) as f64;
                let active_thresh = (2.0 * (rc.mu_bg as f64)).max(0.5);

                tmp_cov.fill(0.0);
                fill_rle_1bp(
                    &self.rna_sense_cov[s],
                    win_start_i,
                    active_s,
                    active_e,
                    &mut tmp_cov,
                );
                tmp_anti.fill(0.0);
                fill_rle_1bp(
                    &self.rna_anti_cov[s],
                    win_start_i,
                    active_s,
                    active_e,
                    &mut tmp_anti,
                );

                for i in 0..len {
                    let c = tmp_cov[i];
                    if c > active_thresh {
                        active_cnt[i] += 1;
                    }
                    let cn = c / norm_s;
                    if self.n_rna > 1 {
                        norm_sense_all[s * len + i] = cn;
                    }
                    sum_sense_cov[i] += cn;
                    if cn > max_sense_cov[i] {
                        max_sense_cov[i] = cn;
                    }
                    sum_anti_cov[i] += tmp_anti[i] / norm_s;
                }

                tmp_ev.fill(0.0);
                fill_points_1bp(
                    &self.rna_starts_5p[s],
                    win_start_i,
                    active_s,
                    active_e,
                    &mut tmp_ev,
                );
                for i in 0..len {
                    let vn = tmp_ev[i] / norm_s;
                    sum_5p[i] += vn;
                    if vn > max_5p[i] {
                        max_5p[i] = vn;
                    }
                }

                tmp_ev.fill(0.0);
                fill_points_1bp(
                    &self.rna_ends_3p[s],
                    win_start_i,
                    active_s,
                    active_e,
                    &mut tmp_ev,
                );
                for i in 0..len {
                    let vn = tmp_ev[i] / norm_s;
                    sum_3p[i] += vn;
                    if vn > max_3p[i] {
                        max_3p[i] = vn;
                    }
                }

                tmp_ev.fill(0.0);
                fill_points_1bp(
                    &self.rna_donors[s],
                    win_start_i,
                    active_s,
                    active_e,
                    &mut tmp_ev,
                );
                for i in 0..len {
                    let vn = tmp_ev[i] / norm_s;
                    sum_don[i] += vn;
                    if vn > max_don[i] {
                        max_don[i] = vn;
                    }
                }

                tmp_ev.fill(0.0);
                fill_points_1bp(
                    &self.rna_acceptors[s],
                    win_start_i,
                    active_s,
                    active_e,
                    &mut tmp_ev,
                );
                for i in 0..len {
                    let vn = tmp_ev[i] / norm_s;
                    sum_acc[i] += vn;
                    if vn > max_acc[i] {
                        max_acc[i] = vn;
                    }
                }
            }

            let mut pref = Vec::new();
            let mut step_c = Vec::new();
            compute_rna_cov_step_contrast_into(
                &max_sense_cov,
                self.strand,
                RNA_STEP_FINE_W,
                &mut pref,
                &mut step_c,
            );
            let mut dissim_pref = Vec::new();
            let mut dissim_c = Vec::new();
            compute_sample_profile_dissim_into(
                &norm_sense_all,
                self.n_rna,
                len,
                SAMPLE_DISSIM_FINE_W,
                &mut dissim_pref,
                &mut dissim_c,
            );
            let mean_pre_mrna = self.mean_pre_mrna_ratio();
            let n_rna_scale = self.n_rna_log_scale();

            for i in 0..len {
                feats[i] = (sum_sense_cov[i] / n_rna_f).ln_1p() as f32;
                feats[len + i] = max_sense_cov[i].ln_1p() as f32;
                feats[2 * len + i] = (sum_anti_cov[i] / n_rna_f).ln_1p() as f32;
                feats[3 * len + i] = (sum_5p[i] / n_rna_f).ln_1p() as f32;
                feats[4 * len + i] = (sum_3p[i] / n_rna_f).ln_1p() as f32;
                feats[5 * len + i] = (sum_don[i] / n_rna_f).ln_1p() as f32;
                feats[6 * len + i] = (sum_acc[i] / n_rna_f).ln_1p() as f32;
                feats[7 * len + i] = (active_cnt[i] as f32) / (self.n_rna as f32);
                feats[13 * len + i] = 1.0;
                feats[16 * len + i] = max_5p[i].ln_1p() as f32;
                feats[17 * len + i] = max_3p[i].ln_1p() as f32;
                feats[18 * len + i] = max_don[i].ln_1p() as f32;
                feats[19 * len + i] = max_acc[i].ln_1p() as f32;
                feats[20 * len + i] = step_c[i];
                feats[21 * len + i] = dissim_c[i];
                feats[22 * len + i] = mean_pre_mrna;
                feats[23 * len + i] = n_rna_scale;
            }
        } else if self.n_rna > 0 {
            let mean_pre_mrna = self.mean_pre_mrna_ratio();
            let n_rna_scale = self.n_rna_log_scale();
            feats[13 * len..14 * len].fill(1.0);
            feats[22 * len..23 * len].fill(mean_pre_mrna);
            feats[23 * len..24 * len].fill(n_rna_scale);
        }

        if has_nascent && !matched_tracks.is_empty() && has_overlap {
            let pad = PAUSE_FAR_BP as i64;
            let ext_start_i = win_start_i - pad;
            let ext_end_i = win_end_i + pad;
            let ext_len = (ext_end_i - ext_start_i) as usize;
            let left_pad = (win_start_i - ext_start_i) as usize;

            let ext_act_s = ext_start_i.max(tg_s_i) as u32;
            let ext_act_e = ext_end_i.min(tg_e_i) as u32;
            let act_s = active_s_i as u32;
            let act_e = active_e_i as u32;

            let mut sum_sense_ext = vec![0.0_f64; ext_len];
            let mut max_sense = vec![0.0_f64; len];
            let mut sum_anti = vec![0.0_f64; len];

            let mut tmp_ext = vec![0.0_f64; ext_len];
            let mut tmp_anti = vec![0.0_f64; len];
            let mut any_single_nt = false;
            let m_f = matched_tracks.len() as f64;

            for &m in matched_tracks {
                let nc = &self.calib.nascent[m];
                if nc.resolution == NascentResolution::SingleNt3Prime {
                    any_single_nt = true;
                }
                let norm_m = nc.active_uq_norm.max(1e-3) as f64;

                tmp_ext.fill(0.0);
                if ext_act_s < ext_act_e {
                    let (sense_1bp, sense_rle): NascSliceOrRle<'_> = match self
                        .tg
                        .nascent_active_1bp_slice(m, self.strand, self.calib)
                    {
                        Some(sl) if !sl.is_empty() => (Cow::Borrowed(sl), &[]),
                        _ => match self.tg.nascent_active_rle_slice(m, self.strand, self.calib) {
                            Some(rle) => (Cow::Borrowed(&[]), rle),
                            None => (
                                Cow::Owned(self.tg.nascent_active_1bp(m, self.strand, self.calib)),
                                &[],
                            ),
                        },
                    };
                    fill_nascent_rle_or_1bp_with_10bp_fallback(
                        sense_rle,
                        &sense_1bp,
                        &self.nasc_sense_10bp[m],
                        ext_start_i,
                        ext_act_s,
                        ext_act_e,
                        &mut tmp_ext,
                    );
                }
                for i in 0..ext_len {
                    sum_sense_ext[i] += tmp_ext[i] / norm_m;
                }
                for i in 0..len {
                    let vn = tmp_ext[left_pad + i] / norm_m;
                    if vn > max_sense[i] {
                        max_sense[i] = vn;
                    }
                }

                tmp_anti.fill(0.0);
                let opp_strand = self.strand.flip();
                let (anti_1bp, anti_rle): NascSliceOrRle<'_> =
                    match self.tg.nascent_active_1bp_slice(m, opp_strand, self.calib) {
                        Some(sl) if !sl.is_empty() => (Cow::Borrowed(sl), &[]),
                        _ => match self.tg.nascent_active_rle_slice(m, opp_strand, self.calib) {
                            Some(rle) => (Cow::Borrowed(&[]), rle),
                            None => (
                                Cow::Owned(self.tg.nascent_active_1bp(m, opp_strand, self.calib)),
                                &[],
                            ),
                        },
                    };
                fill_nascent_rle_or_1bp_with_10bp_fallback(
                    anti_rle,
                    &anti_1bp,
                    &self.nasc_anti_10bp[m],
                    win_start_i,
                    act_s,
                    act_e,
                    &mut tmp_anti,
                );
                for i in 0..len {
                    sum_anti[i] += tmp_anti[i] / norm_m;
                }
            }

            let mut mean_sense_ext = vec![0.0_f64; ext_len];
            for i in 0..ext_len {
                mean_sense_ext[i] = sum_sense_ext[i] / m_f;
            }

            let (pause_c, term_c) =
                compute_nascent_contrasts(&mean_sense_ext, left_pad, len, 1, self.strand);

            let single_nt_flag = if any_single_nt { 1.0_f32 } else { 0.0_f32 };
            for i in 0..len {
                feats[8 * len + i] = mean_sense_ext[left_pad + i].ln_1p() as f32;
                feats[9 * len + i] = max_sense[i].ln_1p() as f32;
                feats[10 * len + i] = (sum_anti[i] / m_f).ln_1p() as f32;
                feats[11 * len + i] = pause_c[i];
                feats[12 * len + i] = term_c[i];
                feats[14 * len + i] = 1.0;
                feats[15 * len + i] = single_nt_flag;
            }
        }

        feats
    }

    /// Reference to optional FASTA helper signature compatibility (unused in NN features, zero leakage).
    #[allow(dead_code)]
    pub(crate) fn _assert_zero_sequence_leakage(_fasta: Option<&FastaStore>) {}
}

/// Convenience function extracting 16-channel coarse 10-bp features `[16, n_bins]`
/// over `[reg_start, reg_end)` on `strand`.
pub fn extract_coarse_features(
    tg: &TileGroup,
    reg_start: u32,
    reg_end: u32,
    strand: Strand,
    calib: &CohortCalibration,
) -> Vec<f32> {
    BoundaryFeatureExtractor::new(tg, strand, calib).extract_coarse(reg_start, reg_end)
}

/// Convenience function extracting 16-channel 1-bp fine window features `[16, 513]`
/// centered at `center_pos` on `strand`.
pub fn extract_fine_window_features(
    tg: &TileGroup,
    center_pos: u32,
    strand: Strand,
    calib: &CohortCalibration,
) -> Vec<f32> {
    BoundaryFeatureExtractor::new(tg, strand, calib).extract_fine_window(center_pos)
}

/// Reverses the spatial/time axis of a `[16, len]` channel-major feature tensor
/// so `Strand::Minus` enters `BoundaryNet` in canonical `5' -> 3'` orientation.
pub fn reverse_features_time_axis(feats: &[f32], len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; NUM_BOUNDARY_CHANNELS * len];
    for c in 0..NUM_BOUNDARY_CHANNELS {
        let src = &feats[c * len..(c + 1) * len];
        let dst = &mut out[c * len..(c + 1) * len];
        for i in 0..len {
            dst[i] = src[len - 1 - i];
        }
    }
    out
}

/// In-place variant of `reverse_features_time_axis` (zero allocations).
pub fn reverse_features_time_axis_inplace(feats: &mut [f32], len: usize) {
    if len <= 1 {
        return;
    }
    for c in 0..NUM_BOUNDARY_CHANNELS {
        feats[c * len..(c + 1) * len].reverse();
    }
}

fn slice_rle(rle: &[(u32, u32, f32)], start: u32, end: u32) -> &[(u32, u32, f32)] {
    if rle.is_empty() || start >= end {
        return &[];
    }
    let lo = rle.partition_point(|&(_, e, _)| e <= start);
    let hi = lo + rle[lo..].partition_point(|&(s, _, _)| s < end);
    &rle[lo..hi]
}

fn slice_points(pts: &[(u32, f32)], start: u32, end: u32) -> &[(u32, f32)] {
    if pts.is_empty() || start >= end {
        return &[];
    }
    let lo = pts.partition_point(|&(p, _)| p < start);
    let hi = lo + pts[lo..].partition_point(|&(p, _)| p < end);
    &pts[lo..hi]
}

fn slice_10bp_bins(bins: &[(u32, f32)], start: u32, end: u32) -> &[(u32, f32)] {
    if bins.is_empty() || start >= end {
        return &[];
    }
    let first_bin = (start / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
    let lo = bins.partition_point(|&(b, _)| b < first_bin);
    let hi = lo + bins[lo..].partition_point(|&(b, _)| b < end);
    &bins[lo..hi]
}

type JunctionEndpointPair = (Vec<(u32, f32)>, Vec<(u32, f32)>);

/// Projects `JunctionKey`s into biological `(donor_positions, acceptor_positions)` sorted and aggregated.
fn project_junction_endpoints(
    juncs: &[(JunctionKey, JunctionStats)],
    target_strand: Strand,
    mode: StrandMode,
) -> JunctionEndpointPair {
    let mut donors: Vec<(u32, f32)> = Vec::new();
    let mut acceptors: Vec<(u32, f32)> = Vec::new();

    for (jk, stats) in juncs {
        let w = stats.total_weight();
        if w <= 0.0 || !w.is_finite() {
            continue;
        }
        let matches_strand = match target_strand {
            Strand::Unstranded => true,
            Strand::Plus | Strand::Minus => {
                jk.strand == target_strand
                    || (mode == StrandMode::Unstranded && jk.strand == Strand::Unstranded)
            }
        };
        if !matches_strand {
            continue;
        }
        let (d_pos, a_pos) = match target_strand {
            Strand::Minus => (jk.acceptor, jk.donor),
            Strand::Plus | Strand::Unstranded => (jk.donor, jk.acceptor),
        };
        donors.push((d_pos, w));
        acceptors.push((a_pos, w));
    }

    aggregate_sorted_points(&mut donors);
    aggregate_sorted_points(&mut acceptors);
    (donors, acceptors)
}

fn aggregate_sorted_points(pts: &mut Vec<(u32, f32)>) {
    if pts.is_empty() {
        return;
    }
    pts.sort_unstable_by_key(|&(p, _)| p);
    let mut write = 0usize;
    for read in 0..pts.len() {
        let (p, w) = pts[read];
        if write > 0 && pts[write - 1].0 == p {
            pts[write - 1].1 += w;
        } else {
            pts[write] = (p, w);
            write += 1;
        }
    }
    pts.truncate(write);
}

/// Computes `Ch 20` (`rna_cov_step_contrast`): `clamp(log((dn_mean + 0.05) / (up_mean + 0.05)), -6, 6)`
/// on `max_s(sense_cov_s / norm_s)` in 5'->3' order with window width `w` (`20` coarse / `200` fine).
fn compute_rna_cov_step_contrast_into(
    max_norm_sense: &[f64],
    strand: Strand,
    w: usize,
    pref: &mut Vec<f64>,
    out: &mut Vec<f32>,
) {
    let len = max_norm_sense.len();
    out.resize(len, 0.0);
    if len == 0 {
        return;
    }
    pref.clear();
    pref.reserve(len + 1);
    pref.push(0.0_f64);
    let mut acc = 0.0_f64;
    if strand == Strand::Minus {
        for &v in max_norm_sense.iter().rev() {
            acc += v;
            pref.push(acc);
        }
    } else {
        for &v in max_norm_sense {
            acc += v;
            pref.push(acc);
        }
    }

    let wi = w.max(1) as isize;
    let wf = wi as f64;
    let mean_win = |a: isize, b: isize| -> f64 {
        let ca = a.clamp(0, len as isize) as usize;
        let cb = b.clamp(0, len as isize) as usize;
        if cb <= ca {
            0.0
        } else {
            (pref[cb] - pref[ca]) / wf
        }
    };

    for (i, slot) in out.iter_mut().enumerate().take(len) {
        let x = if strand == Strand::Minus {
            (len - 1 - i) as isize
        } else {
            i as isize
        };
        let up_mean = mean_win(x - wi, x);
        let dn_mean = mean_win(x, x + wi);
        if up_mean == dn_mean {
            *slot = 0.0;
        } else {
            let val = ((dn_mean + CONTRAST_EPS) / (up_mean + CONTRAST_EPS))
                .ln()
                .clamp(-RNA_STEP_CLAMP, RNA_STEP_CLAMP);
            *slot = val as f32;
        }
    }
}

/// Computes `Ch 21` (`sample_profile_dissim`): cross-sample cosine dissimilarity
/// `1.0 - cos(v_left, v_right)` clamped to `[0.0, 1.0]` over `[t - w, t)` vs `[t, t + w)`.
fn compute_sample_profile_dissim_into(
    norm_sense_all: &[f64],
    n_rna: usize,
    len: usize,
    w: usize,
    pref_all: &mut Vec<f64>,
    out: &mut Vec<f32>,
) {
    out.resize(len, 0.0);
    out[..len].fill(0.0);
    if n_rna <= 1 || len == 0 || w == 0 {
        return;
    }
    let stride = len + 1;
    pref_all.resize(n_rna * stride, 0.0);
    for s in 0..n_rna {
        let src = &norm_sense_all[s * len..(s + 1) * len];
        let pref = &mut pref_all[s * stride..(s + 1) * stride];
        pref[0] = 0.0;
        let mut acc = 0.0_f64;
        for t in 0..len {
            acc += src[t];
            pref[t + 1] = acc;
        }
    }
    let wf = w as f64;
    for (t, slot) in out.iter_mut().enumerate().take(len) {
        let lo = t.saturating_sub(w);
        let hi = (t + w).min(len);
        let mut dot = 0.0_f64;
        let mut nl2 = 0.0_f64;
        let mut nr2 = 0.0_f64;
        for s in 0..n_rna {
            let pref = &pref_all[s * stride..(s + 1) * stride];
            let vl = (pref[t] - pref[lo]) / wf;
            let vr = (pref[hi] - pref[t]) / wf;
            dot += vl * vr;
            nl2 += vl * vl;
            nr2 += vr * vr;
        }
        let nl = nl2.sqrt();
        let nr = nr2.sqrt();
        if nl < SAMPLE_DISSIM_MIN_NORM || nr < SAMPLE_DISSIM_MIN_NORM {
            *slot = 0.0;
        } else {
            let cos = (dot / (nl * nr)).clamp(-1.0, 1.0);
            *slot = (1.0 - cos).clamp(0.0, 1.0) as f32;
        }
    }
}

/// Computes `local_pause_contrast` and `termination_contrast` in O(L) via prefix sums.
fn compute_nascent_contrasts(
    ext_mean_norm: &[f64],
    offset: usize,
    len: usize,
    bp_per_step: usize,
    strand: Strand,
) -> (Vec<f32>, Vec<f32>) {
    let mut pref = Vec::new();
    let mut pause_out = Vec::new();
    let mut term_out = Vec::new();
    compute_nascent_contrasts_into(
        ext_mean_norm,
        offset,
        len,
        bp_per_step,
        strand,
        &mut pref,
        &mut pause_out,
        &mut term_out,
    );
    (pause_out, term_out)
}

#[allow(clippy::too_many_arguments)]
fn compute_nascent_contrasts_into(
    ext_mean_norm: &[f64],
    offset: usize,
    len: usize,
    bp_per_step: usize,
    strand: Strand,
    pref: &mut Vec<f64>,
    pause_out: &mut Vec<f32>,
    term_out: &mut Vec<f32>,
) {
    let ext_len = ext_mean_norm.len();
    pref.clear();
    pref.reserve(ext_len + 1);
    pref.push(0.0_f64);
    let mut acc = 0.0_f64;
    if strand == Strand::Minus {
        for &v in ext_mean_norm.iter().rev() {
            acc += v;
            pref.push(acc);
        }
    } else {
        for &v in ext_mean_norm {
            acc += v;
            pref.push(acc);
        }
    }

    let w_100 = (PAUSE_NEAR_BP / bp_per_step).max(1) as isize;
    let w_2000 = (PAUSE_FAR_BP / bp_per_step).max(2) as isize;
    let w_1000 = (TERM_HALF_BP / bp_per_step).max(1) as isize;

    let mean_win = |a: isize, b: isize| -> f64 {
        let width = (b - a) as f64;
        if width <= 0.0 {
            return 0.0;
        }
        let ca = a.clamp(0, ext_len as isize) as usize;
        let cb = b.clamp(0, ext_len as isize) as usize;
        if cb <= ca {
            return 0.0;
        }
        (pref[cb] - pref[ca]) / width
    };

    pause_out.resize(len, 0.0);
    term_out.resize(len, 0.0);

    for i in 0..len {
        let x = if strand == Strand::Minus {
            (ext_len - 1 - (offset + i)) as isize
        } else {
            (offset + i) as isize
        };

        let near_m = mean_win(x, x + w_100);
        let far_m = mean_win(x + w_100, x + w_2000);
        pause_out[i] = (((near_m + CONTRAST_EPS) / (far_m + CONTRAST_EPS)).ln()) as f32;

        let up_m = mean_win(x - w_1000, x);
        let dn_m = mean_win(x, x + w_1000);
        term_out[i] = (((up_m + CONTRAST_EPS) / (dn_m + CONTRAST_EPS)).ln()) as f32;
    }
}

#[inline]
pub(crate) fn sum_rle_in_range(rle: &[(u32, u32, f32)], start: u32, end: u32) -> f64 {
    if rle.is_empty() || start >= end {
        return 0.0;
    }
    let idx = rle.partition_point(|&(_, e, _)| e <= start);
    let mut sum = 0.0_f64;
    for &(s, e, d) in &rle[idx..] {
        if s >= end {
            break;
        }
        let ov = e.min(end) - s.max(start);
        sum += (ov as f64) * (d as f64);
    }
    sum
}

#[inline]
pub(crate) fn sum_10bp_bins_in_range(bins: &[(u32, f32)], start: u32, end: u32) -> f64 {
    if bins.is_empty() || start >= end {
        return 0.0;
    }
    let first_bin = (start / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
    let idx = bins.partition_point(|&(b, _)| b < first_bin);
    let mut sum = 0.0_f64;
    for &(b, v) in &bins[idx..] {
        if b >= end {
            break;
        }
        let be = b.saturating_add(COARSE_BIN_SIZE);
        let ov = be.min(end).saturating_sub(b.max(start));
        if ov > 0 {
            sum += (v as f64) * (ov as f64) / (COARSE_BIN_SIZE as f64);
        }
    }
    sum
}

fn accumulate_rle_bin_means_range(
    rle: &[(u32, u32, f32)],
    reg_start: u32,
    reg_end: u32,
    out_bins: &mut [f64],
) -> (usize, usize) {
    let n_bins = out_bins.len();
    if rle.is_empty() || reg_start >= reg_end || n_bins == 0 {
        return (n_bins, 0);
    }
    let mut min_b = n_bins;
    let mut max_b_excl = 0usize;
    let idx = rle.partition_point(|&(_, e, _)| e <= reg_start);
    for &(s, e, d) in &rle[idx..] {
        if s >= reg_end {
            break;
        }
        let cs = s.max(reg_start);
        let ce = e.min(reg_end);
        if cs >= ce {
            continue;
        }
        let b0 = ((cs - reg_start) / COARSE_BIN_SIZE) as usize;
        let b1 = (((ce - 1) - reg_start) / COARSE_BIN_SIZE) as usize;
        let b_end = b1.min(n_bins - 1);
        if b0 > b_end {
            continue;
        }
        if b0 < min_b {
            min_b = b0;
        }
        if b_end + 1 > max_b_excl {
            max_b_excl = b_end + 1;
        }
        let df = d as f64;
        if b0 + 1 < b_end {
            // Handle edge bins b0 and b_end separately, interior bins have full width
            for b in [b0, b_end] {
                let bs = reg_start + (b as u32) * COARSE_BIN_SIZE;
                let be = (bs + COARSE_BIN_SIZE).min(reg_end);
                let ov = ce.min(be) - cs.max(bs);
                let width = (be - bs) as f64;
                out_bins[b] += df * (ov as f64) / width;
            }
            for slot in &mut out_bins[(b0 + 1)..b_end] {
                *slot += df;
            }
        } else {
            for (b_off, slot) in out_bins[b0..=b_end].iter_mut().enumerate() {
                let b = b0 + b_off;
                let bs = reg_start + (b as u32) * COARSE_BIN_SIZE;
                let be = (bs + COARSE_BIN_SIZE).min(reg_end);
                let ov = ce.min(be) - cs.max(bs);
                let width = (be - bs) as f64;
                *slot += df * (ov as f64) / width;
            }
        }
    }
    (min_b, max_b_excl)
}

fn accumulate_10bp_bins(bins: &[(u32, f32)], reg_start: u32, reg_end: u32, out_bins: &mut [f64]) {
    if bins.is_empty() || reg_start >= reg_end || out_bins.is_empty() {
        return;
    }
    let first_bin = (reg_start / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
    let idx = bins.partition_point(|&(b, _)| b < first_bin);
    let n_bins = out_bins.len();
    for &(b, v) in &bins[idx..] {
        if b >= reg_end {
            break;
        }
        let cs = b.max(reg_start);
        let ce = b.saturating_add(COARSE_BIN_SIZE).min(reg_end);
        if cs >= ce {
            continue;
        }
        let bin0 = ((cs - reg_start) / COARSE_BIN_SIZE) as usize;
        let bin1 = (((ce - 1) - reg_start) / COARSE_BIN_SIZE) as usize;
        let bin_end = bin1.min(n_bins - 1);
        for (b_off, slot) in out_bins[bin0..=bin_end].iter_mut().enumerate() {
            let out_b = bin0 + b_off;
            let bs = reg_start + (out_b as u32) * COARSE_BIN_SIZE;
            let be = (bs + COARSE_BIN_SIZE).min(reg_end);
            let ov = ce.min(be) - cs.max(bs);
            let width = (be - bs) as f64;
            *slot += (v as f64) * (ov as f64) / width;
        }
    }
}

const LOCAL_NASCENT_CLUSTER_BP: u32 = 500;
const LOCAL_NASCENT_CLUSTER_BINS: f64 = (LOCAL_NASCENT_CLUSTER_BP / COARSE_BIN_SIZE) as f64;
const LOCAL_NASCENT_MIN_NONZERO_BINS: usize = 3;

/// Returns true when sparse sorted 10-bp `bins` contain a localized nascent cluster inside
/// `[start, end)` (at least 3 non-zero bins within a 500-bp sliding window whose mean exceeds
/// `max(2 * noise_floor, frac * active_uq_norm)` where `frac` is `0.08` for `SingleNt3Prime` and
/// `0.04` for `FragmentBody`), preventing wide active-region dilution from hiding short divergent
/// PROMPTs/eRNAs while rejecting isolated background spikes.
fn has_local_nascent_cluster(
    bins: &[(u32, f32)],
    start: u32,
    end: u32,
    nc: &crate::types::NascentCalibration,
) -> bool {
    if bins.is_empty() || end <= start {
        return false;
    }
    let first_bin = (start / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
    let lo = bins.partition_point(|&(b, _)| b < first_bin);
    if lo >= bins.len() {
        return false;
    }

    let uq_frac = match nc.resolution {
        NascentResolution::FragmentBody => 0.04,
        NascentResolution::SingleNt3Prime => 0.08,
    };
    let thresh_sum = ((2.0 * nc.noise_floor).max(uq_frac * nc.active_uq_norm) as f64)
        * LOCAL_NASCENT_CLUSTER_BINS;

    let mut left = lo;
    let mut win_sum = 0.0_f64;
    let mut win_nonzero = 0usize;

    for right in lo..bins.len() {
        let (br, vr) = bins[right];
        if br >= end {
            break;
        }
        if vr <= 0.0 {
            continue;
        }
        win_sum += vr as f64;
        win_nonzero += 1;

        while left <= right && br.saturating_sub(bins[left].0) >= LOCAL_NASCENT_CLUSTER_BP {
            if bins[left].1 > 0.0 {
                win_sum -= bins[left].1 as f64;
                win_nonzero -= 1;
            }
            left += 1;
        }

        if win_nonzero >= LOCAL_NASCENT_MIN_NONZERO_BINS && win_sum >= thresh_sum {
            return true;
        }
    }
    false
}

fn fill_rle_1bp(
    rle: &[(u32, u32, f32)],
    win_start_i: i64,
    act_s: u32,
    act_e: u32,
    out: &mut [f64],
) {
    if rle.is_empty() || act_s >= act_e {
        return;
    }
    let idx = rle.partition_point(|&(_, e, _)| e <= act_s);
    for &(s, e, d) in &rle[idx..] {
        if s >= act_e {
            break;
        }
        let cs = s.max(act_s);
        let ce = e.min(act_e);
        if cs < ce {
            let off0 = ((cs as i64) - win_start_i) as usize;
            let off1 = (((ce as i64) - win_start_i) as usize).min(out.len());
            if off0 < off1 {
                let df = d as f64;
                for slot in &mut out[off0..off1] {
                    *slot += df;
                }
            }
        }
    }
}

fn fill_points_1bp(pts: &[(u32, f32)], win_start_i: i64, act_s: u32, act_e: u32, out: &mut [f64]) {
    if pts.is_empty() || act_s >= act_e {
        return;
    }
    let idx = pts.partition_point(|&(p, _)| p < act_s);
    for &(p, w) in &pts[idx..] {
        if p >= act_e {
            break;
        }
        let off = ((p as i64) - win_start_i) as usize;
        if off < out.len() {
            out[off] += w as f64;
        }
    }
}

fn fill_nascent_rle_or_1bp_with_10bp_fallback(
    rle_1bp: &[(u32, u32, f32)],
    pts_1bp: &[(u32, f32)],
    bins_10bp: &[(u32, f32)],
    win_start_i: i64,
    act_s: u32,
    act_e: u32,
    out: &mut [f64],
) -> (usize, usize) {
    let n = out.len();
    if act_s >= act_e || n == 0 {
        return (n, 0);
    }
    let mut lo = n;
    let mut hi = 0usize;
    let mut any_1bp = false;
    if !pts_1bp.is_empty() {
        let idx = pts_1bp.partition_point(|&(p, _)| p < act_s);
        for &(p, v) in &pts_1bp[idx..] {
            if p >= act_e {
                break;
            }
            any_1bp = true;
            let off = ((p as i64) - win_start_i) as usize;
            if off < n {
                out[off] += v as f64;
                if off < lo {
                    lo = off;
                }
                if off + 1 > hi {
                    hi = off + 1;
                }
            }
        }
    } else if !rle_1bp.is_empty() {
        let idx = rle_1bp.partition_point(|&(_, e, _)| e <= act_s);
        for &(s, e, v) in &rle_1bp[idx..] {
            if s >= act_e {
                break;
            }
            any_1bp = true;
            let cs = s.max(act_s);
            let ce = e.min(act_e);
            let off0 = ((cs as i64) - win_start_i) as usize;
            let off1 = (((ce as i64) - win_start_i) as usize).min(n);
            if off0 < off1 {
                let vf = v as f64;
                for slot in &mut out[off0..off1] {
                    *slot += vf;
                }
                if off0 < lo {
                    lo = off0;
                }
                if off1 > hi {
                    hi = off1;
                }
            }
        }
    }

    if !bins_10bp.is_empty() {
        let first_bin = (act_s / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
        let idx = bins_10bp.partition_point(|&(b, _)| b < first_bin);
        for &(b, v) in &bins_10bp[idx..] {
            if b >= act_e {
                break;
            }
            if v <= 0.0 {
                continue;
            }
            let cs = b.max(act_s);
            let ce = b.saturating_add(COARSE_BIN_SIZE).min(act_e);
            if cs >= ce {
                continue;
            }
            let off0 = ((cs as i64) - win_start_i) as usize;
            let off1 = (((ce as i64) - win_start_i) as usize).min(n);
            if off0 >= off1 {
                continue;
            }
            if any_1bp && out[off0..off1].iter().any(|&v| v > 0.0) {
                continue;
            }
            let vf = v as f64;
            for slot in &mut out[off0..off1] {
                *slot = vf;
            }
            if off0 < lo {
                lo = off0;
            }
            if off1 > hi {
                hi = off1;
            }
        }
    }
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sketch::{NascentTileBuilder, RnaTileBuilder, SketchStore};
    use crate::types::{
        AlignedRead, ChromRegistry, NascentCalibration, NascentPolarity, NascentResolution,
        RawOrient, RnaCalibration, SampleAffinityMatrix,
    };

    fn mk_rna_read(chrom_id: usize, start: u32, end: u32, orient: RawOrient) -> AlignedRead {
        AlignedRead {
            chrom_id,
            start,
            end,
            blocks: vec![(start, end)].into(),
            introns: Vec::new().into(),
            left_overhangs: Vec::new().into(),
            right_overhangs: Vec::new().into(),
            raw_orient: orient,
            is_paired: true,
            is_proper_pair: true,
            mate_chrom_id: Some(chrom_id),
            mate_start: Some(start),
            tlen: (end - start) as i32,
            nh: 1,
            is_secondary: false,
            mapq: 60,
            mismatches: 0,
            xs_strand: None,
            ..Default::default()
        }
    }

    #[test]
    fn joint_mode_resolves_nascent_only_prompt_in_wide_region_while_protecting_unmatched_rna_locus()
    {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 200_000);
        let mut store = SketchStore::new(2, 1).unwrap();
        store.register_chrom_lengths(&reg);

        // Sample 0 (cellA, matched to nascent 0): active Plus gene at [64_000, 66_780)
        let mut rna_a = RnaTileBuilder::new(0);
        for p in (64_000..66_700).step_by(20) {
            rna_a.ingest_read(&mk_rna_read(chr1, p, p + 80, RawOrient::R1Rev));
        }
        rna_a.finish_into_store(&mut store).unwrap();

        // Sample 1 (cellB, UNMATCHED): active Plus gene at [100_000, 104_000)
        let mut rna_b = RnaTileBuilder::new(1);
        for p in (100_000..103_900).step_by(20) {
            rna_b.ingest_read(&mk_rna_read(chr1, p, p + 80, RawOrient::R1Rev));
        }
        rna_b.finish_into_store(&mut store).unwrap();

        // Nascent 0 (cellA):
        // - Divergent PROMPT on Minus [63_350, 63_900) inside a wide 35 kb Minus region [52_330, 87_780)
        //   whose region-wide mean is diluted below noise_floor!
        // - Plus signal at [100_000, 104_000) to verify unmatched cellB RNA locus stays gated OFF
        // - Only 2 stray 1-bp background hits in silent Minus region [130_000, 165_000)
        let mut nasc0 = NascentTileBuilder::new(0);
        for p in (63_350..63_900).step_by(20) {
            nasc0.ingest_nascent_track_interval(chr1, Strand::Minus, p, p + 1, 1.5);
        }
        for p in (100_000..104_000).step_by(50) {
            nasc0.ingest_nascent_track_interval(chr1, Strand::Plus, p, p + 1, 2.0);
        }
        nasc0.ingest_nascent_track_interval(chr1, Strand::Minus, 140_000, 140_001, 1.0);
        nasc0.ingest_nascent_track_interval(chr1, Strand::Minus, 140_080, 140_081, 1.0);
        nasc0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "cellA".into(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            sample_name: "cellB".into(),
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            norm_factor: 1.0,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "pro_cellA".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            noise_floor: 0.015,
            active_uq_norm: 0.20,
            total_signal: 500.0,
        });
        let mut aff = SampleAffinityMatrix::new(2, 1);
        aff.affinity[0][0] = 0.90;
        aff.matched[0][0] = true;
        aff.affinity[1][0] = -0.20;
        aff.matched[1][0] = false;
        calib.affinity = aff;

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // 1. Wide 35 kb Minus region with nascent-only PROMPT (no Minus RNA): MUST enable nascent!
        let ext_minus = BoundaryFeatureExtractor::new(&tg, Strand::Minus, &calib);
        let (has_prompt, tracks_prompt) = ext_minus.resolve_nascent_locus_tracks(52_330, 87_780);
        assert!(
            has_prompt && tracks_prompt == vec![0],
            "expected nascent-only PROMPT inside wide region to resolve has_nasc=true, got ({}, {:?})",
            has_prompt,
            tracks_prompt
        );

        // Slice-based fine-window gating path must agree
        let mut scratch = FeatureScratch::default();
        let rna_slices: Vec<&[(u32, u32, f32)]> = ext_minus
            .rna_sense_cov
            .iter()
            .map(|v| v.as_slice())
            .collect();
        let nasc_slices: Vec<&[(u32, f32)]> = ext_minus
            .nasc_sense_10bp
            .iter()
            .map(|v| v.as_slice())
            .collect();
        let has_prompt_slice = ext_minus.resolve_nascent_locus_tracks_from_slices(
            63_300,
            63_813,
            &rna_slices,
            &nasc_slices,
            &mut scratch,
        );
        assert!(
            has_prompt_slice && scratch.matched_nasc == vec![0],
            "expected slice path to enable nascent for nascent-only PROMPT fine window"
        );

        // 2. Silent Minus region with only 2 stray background hits: MUST remain gated OFF!
        let (has_bg, tracks_bg) = ext_minus.resolve_nascent_locus_tracks(130_000, 165_000);
        assert!(
            !has_bg && tracks_bg.is_empty(),
            "2 isolated background hits must NOT enable nascent, got ({}, {:?})",
            has_bg,
            tracks_bg
        );

        // 3. Unmatched cellB-only Plus RNA locus: MUST stay gated OFF!
        let ext_plus = BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib);
        let (has_cb, tracks_cb) = ext_plus.resolve_nascent_locus_tracks(99_000, 105_000);
        assert!(
            !has_cb && tracks_cb.is_empty(),
            "unmatched cellB-only RNA locus must keep nascent gated OFF, got ({}, {:?})",
            has_cb,
            tracks_cb
        );
    }

    #[test]
    fn boundary_24ch_new_channels_and_cluster_cache_exact_parity() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 40_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Sample 0 (polyA+): active Plus gene A at [10_000, 10_600) with splice (10_200, 10_400)
        let mut s0 = RnaTileBuilder::new(0);
        for _ in 0..6 {
            let mut r = mk_rna_read(chr1, 10_000, 10_600, RawOrient::R1Rev);
            r.blocks = vec![(10_000, 10_200), (10_400, 10_600)].into();
            r.introns = vec![(10_200, 10_400)].into();
            r.left_overhangs = vec![20].into();
            r.right_overhangs = vec![20].into();
            s0.ingest_read(&r);
        }
        s0.finish_into_store(&mut store).unwrap();

        // Sample 1 (total-RNA): orthogonal Plus gene B immediately downstream at [10_600, 12_200)
        let mut s1 = RnaTileBuilder::new(1);
        for _ in 0..8 {
            s1.ingest_read(&mk_rna_read(chr1, 10_600, 12_200, RawOrient::R1Rev));
        }
        s1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "s0".into(),
            strand_mode: StrandMode::Rf,
            norm_factor: 2.0,
            mu_bg: 0.05,
            pre_mrna_ratio: 0.02,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            sample_name: "s1".into(),
            strand_mode: StrandMode::Rf,
            norm_factor: 4.0,
            mu_bg: 0.05,
            pre_mrna_ratio: 0.18,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let ext = BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib);
        let reg_s = 9_500u32;
        let reg_e = 12_700u32;
        let n_bins = ((reg_e - reg_s) / COARSE_BIN_SIZE) as usize;
        let feats = ext.extract_coarse(reg_s, reg_e);
        assert_eq!(feats.len(), 24 * n_bins);

        // Ch 16 (rna_5p_max): at bin 10_000 -> sample 0 has 6/2=3.0 (vs mean=1.5)
        let b_10000 = ((10_000 - reg_s) / COARSE_BIN_SIZE) as usize;
        assert!((feats[3 * n_bins + b_10000] - 1.5_f32.ln_1p()).abs() < 1e-5);
        assert!((feats[16 * n_bins + b_10000] - 3.0_f32.ln_1p()).abs() < 1e-5);

        // Ch 17 (rna_3p_max): at bin 12_190 (pos 12_199) -> sample 1 has 8/4=2.0
        let b_12190 = ((12_190 - reg_s) / COARSE_BIN_SIZE) as usize;
        assert!((feats[17 * n_bins + b_12190] - 2.0_f32.ln_1p()).abs() < 1e-5);

        // Ch 18 (rna_donor_max) at 10_200 & Ch 19 (rna_acceptor_max) at 10_400: 6/2=3.0
        let b_10200 = ((10_200 - reg_s) / COARSE_BIN_SIZE) as usize;
        let b_10400 = ((10_400 - reg_s) / COARSE_BIN_SIZE) as usize;
        assert!((feats[18 * n_bins + b_10200] - 3.0_f32.ln_1p()).abs() < 1e-5);
        assert!((feats[19 * n_bins + b_10400] - 3.0_f32.ln_1p()).abs() < 1e-5);

        // Ch 20 (rna_cov_step_contrast): strongly positive at TSS 10_000, strongly negative at TES 12_200
        let b_12200 = ((12_200 - reg_s) / COARSE_BIN_SIZE) as usize;
        assert!(
            feats[20 * n_bins + b_10000] > 3.0,
            "got {}",
            feats[20 * n_bins + b_10000]
        );
        assert!(
            feats[20 * n_bins + b_12200] < -2.5,
            "got {}",
            feats[20 * n_bins + b_12200]
        );

        // Ch 21 (sample_profile_dissim): orthogonal sample profiles across boundary 10_600 -> ~1.0!
        let b_10600 = ((10_600 - reg_s) / COARSE_BIN_SIZE) as usize;
        assert!(
            (feats[21 * n_bins + b_10600] - 1.0).abs() < 1e-5,
            "orthogonal profiles at 10_600 must give dissim=1.0, got {}",
            feats[21 * n_bins + b_10600]
        );
        // Inside sample 1 uniform body [10_600, 12_200) at 11_400 (>500 bp from both edges) -> 0.0!
        let b_11400 = ((11_400 - reg_s) / COARSE_BIN_SIZE) as usize;
        assert!(
            feats[21 * n_bins + b_11400].abs() < 1e-5,
            "uniform sample profile must give dissim=0.0, got {}",
            feats[21 * n_bins + b_11400]
        );

        // Ch 22 (mean_pre_mrna_ratio) = mean(0.02, 0.18) = 0.10
        assert!((feats[22 * n_bins + b_10000] - 0.10).abs() < 1e-6);
        // Ch 23 (n_rna_log_scale) = ln_1p(2) / ln_1p(12)
        let expected_scale = (2.0_f64.ln_1p() / 12.0_f64.ln_1p()) as f32;
        assert!((feats[23 * n_bins + b_10000] - expected_scale).abs() < 1e-6);

        // Verify cluster fine cache matches direct fine window extraction to < 1e-6 across Plus & Minus
        for strand in [Strand::Plus, Strand::Minus] {
            let ext_s = BoundaryFeatureExtractor::new(&tg, strand, &calib);
            let mut scratch = FeatureScratch::default();
            let mut cache = ClusterFineCache::default();
            let centers = [10_005_u32, 10_200, 10_600, 11_195];
            let cs_i = (centers[0] as i64) - (FINE_HALF_WINDOW as i64);
            let ce_i = (centers[3] as i64) - (FINE_HALF_WINDOW as i64) + (FINE_WINDOW_LEN as i64);
            ext_s.prepare_cluster_fine_cache(cs_i, ce_i, &mut scratch, &mut cache);
            let mut cached = Vec::new();
            for &c in &centers {
                let direct = ext_s.extract_fine_window_with_nascent_override(c, false, &[]);
                ext_s.extract_fine_window_from_cluster_into(c, &cache, &mut scratch, &mut cached);
                let max_d = direct
                    .iter()
                    .zip(cached.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_d < 1e-6,
                    "cluster fine cache mismatch at c={c} strand={strand:?}: max_diff={max_d}"
                );
            }
            // At fine boundary 10_600 on Plus, Ch 21 (sample_profile_dissim) at center index 256 == 1.0!
            if strand == Strand::Plus {
                let f10600 = ext_s.extract_fine_window(10_600);
                assert!(
                    (f10600[21 * FINE_WINDOW_LEN + 256] - 1.0).abs() < 1e-5,
                    "fine Ch 21 at 10_600 got {}",
                    f10600[21 * FINE_WINDOW_LEN + 256]
                );
            }
        }
    }
}
