use crate::calibrate::rna::{pack_bin_key, unpack_bin_key, CalibGeneLocus, RnaCalibSummary};
use crate::io::TrackInterval;
use crate::types::{
    AlignedRead, ChromRegistry, FastHashMap, NascentCalibration, NascentPolarity,
    NascentResolution, NascentTileSketch, RawOrient, Strand, COARSE_BIN_SIZE,
};
use std::sync::Arc;

const NASC_BIN_BP: u32 = 10;
const ROLLING_WIN_LEN: usize = 2048;
const MAX_PEAK_SAMPLES: usize = 200;
const MAX_BG_SAMPLE_BINS_PER_STRAND: usize = 250_000;
const INITIAL_BG_STRIDE_SHIFT: u32 = 4; // 1-in-16 spatial stride
const MAX_BG_STRIDE_SHIFT: u32 = 20;

pub type RnaTargetIntervalsByChrom = Arc<Vec<Vec<(u32, u32)>>>;

/// Bounded-memory, spatially uniform, 100% deterministic background 10-bp bin sampler.
///
/// Instead of truncating downstream chromosomes when `cap_per_strand` is reached, doubles
/// the spatial stride (`16 -> 32 -> 64 -> ...`) and retains only bins satisfying
/// `(bin_idx & ((1 << stride_shift) - 1)) == 0` across BOTH strands, guaranteeing uniform
/// genome-wide representation across all chromosomes and exact effective stride accounting.
#[derive(Clone, Debug)]
struct StrideBgPair {
    fwd: FastHashMap<u64, f32>,
    rev: FastHashMap<u64, f32>,
    stride_shift: u32,
    cap_per_strand: usize,
}

impl StrideBgPair {
    fn new(cap_per_strand: usize) -> Self {
        Self {
            fwd: FastHashMap::default(),
            rev: FastHashMap::default(),
            stride_shift: INITIAL_BG_STRIDE_SHIFT,
            cap_per_strand: cap_per_strand.max(1),
        }
    }

    #[inline]
    fn stride(&self) -> u64 {
        1u64 << self.stride_shift
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.fwd.is_empty() && self.rev.is_empty()
    }

    #[inline]
    fn observe_bin(&mut self, is_fwd: bool, chrom_id: usize, b: u32, add_val: f32) {
        if add_val <= 0.0 || !add_val.is_finite() {
            return;
        }
        let mut mask = (1u32 << self.stride_shift) - 1;
        if (b & mask) != 0 {
            return;
        }
        let key = pack_bin_key(chrom_id, b);
        {
            let map = if is_fwd { &mut self.fwd } else { &mut self.rev };
            if let Some(slot) = map.get_mut(&key) {
                *slot += add_val;
                return;
            }
            if map.len() < self.cap_per_strand {
                map.insert(key, add_val);
                return;
            }
        }
        // Capacity reached: double deterministic power-of-2 stride across both strands
        while self.stride_shift < MAX_BG_STRIDE_SHIFT {
            self.stride_shift += 1;
            mask = (1u32 << self.stride_shift) - 1;
            self.fwd.retain(|&k, _| (unpack_bin_key(k).1 & mask) == 0);
            self.rev.retain(|&k, _| (unpack_bin_key(k).1 & mask) == 0);
            let len_now = if is_fwd {
                self.fwd.len()
            } else {
                self.rev.len()
            };
            if len_now < self.cap_per_strand {
                break;
            }
        }
        if (b & mask) == 0 {
            let map = if is_fwd { &mut self.fwd } else { &mut self.rev };
            if map.len() < self.cap_per_strand || map.contains_key(&key) {
                *map.entry(key).or_insert(0.0) += add_val;
            }
        }
    }

    fn observe_span(&mut self, is_fwd: bool, chrom_id: usize, start: u32, end: u32, weight: f32) {
        if end <= start || weight <= 0.0 || !weight.is_finite() {
            return;
        }
        let b0 = start / NASC_BIN_BP;
        let b1 = (end - 1) / NASC_BIN_BP;
        let stride0 = 1u32 << self.stride_shift;
        let rem = b0 & (stride0 - 1);
        let mut b = if rem == 0 {
            b0
        } else {
            match b0.checked_add(stride0 - rem) {
                Some(v) => v,
                None => return,
            }
        };
        while b <= b1 {
            let ws = b * NASC_BIN_BP;
            let we = ws.saturating_add(NASC_BIN_BP);
            let ov = end.min(we).saturating_sub(start.max(ws));
            if ov > 0 {
                let add_val = (ov as f32) * weight / (NASC_BIN_BP as f32);
                self.observe_bin(is_fwd, chrom_id, b, add_val);
            }
            let step = 1u32 << self.stride_shift;
            let next_rem = b & (step - 1);
            let delta = if next_rem == 0 { step } else { step - next_rem };
            match b.checked_add(delta) {
                Some(nb) => b = nb,
                None => break,
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn into_oriented(self, flip: bool) -> (Vec<(u64, f32)>, Vec<(u64, f32)>, u64) {
        let stride = self.stride();
        let fwd_vec: Vec<(u64, f32)> = self.fwd.into_iter().collect();
        let rev_vec: Vec<(u64, f32)> = self.rev.into_iter().collect();
        if flip {
            (rev_vec, fwd_vec, stride)
        } else {
            (fwd_vec, rev_vec, stride)
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Peak1bpStats {
    autocorr_sum: f64,
    kurtosis_sum: f64,
    count: usize,
}

impl Peak1bpStats {
    fn observe_window(&mut self, buf: &[f32]) {
        if self.count >= MAX_PEAK_SAMPLES {
            return;
        }
        let n = buf.len();
        if n < 16 {
            return;
        }
        let sum: f64 = buf.iter().map(|&x| x as f64).sum();
        if sum <= 0.0 {
            return;
        }
        let mean = sum / (n as f64);
        let mut m2 = 0.0f64;
        let mut m4 = 0.0f64;
        for &v in buf {
            let d = (v as f64) - mean;
            let d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        let var = m2 / (n as f64);
        if var <= 1e-12 {
            return;
        }
        let kurt = (m4 / (n as f64)) / (var * var);

        let mut cov1 = 0.0f64;
        for w in buf.windows(2) {
            cov1 += ((w[0] as f64) - mean) * ((w[1] as f64) - mean);
        }
        let autocorr = (cov1 / ((n - 1) as f64)) / var;

        self.autocorr_sum += autocorr;
        self.kurtosis_sum += kurt;
        self.count += 1;
    }

    fn mean_autocorr(&self) -> f64 {
        if self.count == 0 {
            0.5
        } else {
            self.autocorr_sum / (self.count as f64)
        }
    }

    fn mean_kurtosis(&self) -> f64 {
        if self.count == 0 {
            3.0
        } else {
            self.kurtosis_sum / (self.count as f64)
        }
    }
}

struct Rolling1bpWindow {
    chrom_id: usize,
    win_start: u32,
    buf_a: Vec<f32>, // read 5p (or track signal)
    buf_b: Vec<f32>, // read 3p
    buf_body: Vec<f32>,
    has_signal: bool,
}

impl Rolling1bpWindow {
    fn new() -> Self {
        Self {
            chrom_id: usize::MAX,
            win_start: 0,
            buf_a: vec![0.0; ROLLING_WIN_LEN],
            buf_b: vec![0.0; ROLLING_WIN_LEN],
            buf_body: vec![0.0; ROLLING_WIN_LEN],
            has_signal: false,
        }
    }

    fn flush_into(
        &mut self,
        stats_a: &mut Peak1bpStats,
        stats_b: &mut Peak1bpStats,
        stats_body: &mut Peak1bpStats,
    ) {
        if self.has_signal {
            stats_a.observe_window(&self.buf_a);
            stats_b.observe_window(&self.buf_b);
            stats_body.observe_window(&self.buf_body);
            self.buf_a.fill(0.0);
            self.buf_b.fill(0.0);
            self.buf_body.fill(0.0);
            self.has_signal = false;
        }
    }

    fn ensure_pos(
        &mut self,
        chrom_id: usize,
        pos: u32,
        stats_a: &mut Peak1bpStats,
        stats_b: &mut Peak1bpStats,
        stats_body: &mut Peak1bpStats,
    ) {
        let aligned_win = (pos / ROLLING_WIN_LEN as u32) * (ROLLING_WIN_LEN as u32);
        if self.chrom_id != chrom_id || self.win_start != aligned_win {
            self.flush_into(stats_a, stats_b, stats_body);
            self.chrom_id = chrom_id;
            self.win_start = aligned_win;
        }
    }
}

/// Per-sample nascent Pass-1 summary retained transiently until `compute_sample_affinity` completes.
#[derive(Clone, Debug)]
pub struct NascentCalibSummary {
    pub calibration: NascentCalibration,
    /// Polarity-resolved 10-bp plus-strand bin means.
    plus_10bp_sorted: Vec<(u64, f32)>,
    /// Polarity-resolved 10-bp minus-strand bin means.
    minus_10bp_sorted: Vec<(u64, f32)>,
}

impl NascentCalibSummary {
    /// Query mean sense nascent signal over `[start, end)` on `(chrom_id, strand)`.
    pub fn query_sense_signal(&self, chrom_id: usize, start: u32, end: u32, strand: Strand) -> f32 {
        if end <= start {
            return 0.0;
        }
        match strand {
            Strand::Plus => query_10bp_mean(&self.plus_10bp_sorted, chrom_id, start, end),
            Strand::Minus => query_10bp_mean(&self.minus_10bp_sorted, chrom_id, start, end),
            Strand::Unstranded => {
                let p = query_10bp_mean(&self.plus_10bp_sorted, chrom_id, start, end);
                let m = query_10bp_mean(&self.minus_10bp_sorted, chrom_id, start, end);
                p + m
            }
        }
    }

    /// Release dense 10-bp bins after cohort affinity computation.
    pub fn clear_dense_bins(&mut self) {
        self.plus_10bp_sorted.clear();
        self.plus_10bp_sorted.shrink_to_fit();
        self.minus_10bp_sorted.clear();
        self.minus_10bp_sorted.shrink_to_fit();
    }
}

/// Single-pass streaming nascent calibration accumulator (BAM/CRAM or paired BigWig/bedGraph).
pub struct NascentCalibAccumulator {
    sample_name: String,
    is_paired_track: bool,
    total_signal: f64,
    point_total_signal: f64,
    // Optional merged RNA target intervals per chrom_id for bounded-memory Pass-1 calibration
    rna_targets: Option<RnaTargetIntervalsByChrom>,
    defer_rna_targets: bool,
    // Body 10-bp bin means:
    // For BAM/CRAM: fwd = R1Fwd | R2Rev, rev = R1Rev | R2Fwd
    // For PairedTrack: fwd = Plus, rev = Minus
    fwd_10bp: FastHashMap<u64, f32>,
    rev_10bp: FastHashMap<u64, f32>,
    // 1-nt endpoint 10-bp bin means (endpoint sum / 10, matching Pass-2 NascentTileSketch::resolved_signal_10bp):
    // fwd_5p = read.start on fwd; fwd_3p = read.end - 1 on fwd
    // rev_5p = read.end - 1 on rev; rev_3p = read.start on rev
    fwd_5p_10bp: FastHashMap<u64, f32>,
    rev_5p_10bp: FastHashMap<u64, f32>,
    fwd_3p_10bp: FastHashMap<u64, f32>,
    rev_3p_10bp: FastHashMap<u64, f32>,
    // Uniform adaptive-stride background bin samplers across all genomic tiles (independent of rna_targets)
    bg_body: StrideBgPair,
    bg_5p: StrideBgPair,
    bg_3p: StrideBgPair,
    // Track interval-width statistics (PairedTrack)
    width1_signal: f64,
    multi_bp_signal: f64,
    // Rolling 1-bp statistics for autocorrelation & kurtosis
    rolling_fwd: Rolling1bpWindow,
    rolling_rev: Rolling1bpWindow,
    stats_5p: Peak1bpStats,
    stats_3p: Peak1bpStats,
    stats_body: Peak1bpStats,
}

impl NascentCalibAccumulator {
    pub fn new(sample_name: impl Into<String>, is_paired_track: bool) -> Self {
        Self {
            sample_name: sample_name.into(),
            is_paired_track,
            total_signal: 0.0,
            point_total_signal: 0.0,
            rna_targets: None,
            defer_rna_targets: false,
            fwd_10bp: FastHashMap::default(),
            rev_10bp: FastHashMap::default(),
            fwd_5p_10bp: FastHashMap::default(),
            rev_5p_10bp: FastHashMap::default(),
            fwd_3p_10bp: FastHashMap::default(),
            rev_3p_10bp: FastHashMap::default(),
            bg_body: StrideBgPair::new(MAX_BG_SAMPLE_BINS_PER_STRAND),
            bg_5p: StrideBgPair::new(MAX_BG_SAMPLE_BINS_PER_STRAND),
            bg_3p: StrideBgPair::new(MAX_BG_SAMPLE_BINS_PER_STRAND),
            width1_signal: 0.0,
            multi_bp_signal: 0.0,
            rolling_fwd: Rolling1bpWindow::new(),
            rolling_rev: Rolling1bpWindow::new(),
            stats_5p: Peak1bpStats::default(),
            stats_3p: Peak1bpStats::default(),
            stats_body: Peak1bpStats::default(),
        }
    }

    /// Construct a deferred-target nascent accumulator for concurrent Pass-1 streaming alongside
    /// RNA inputs: retains only bounded-memory background samples during streaming, then ingests
    /// RNA target intervals later from `SketchStore` once RNA calibration finishes.
    pub fn new_deferred_rna_targets(sample_name: impl Into<String>, is_paired_track: bool) -> Self {
        let mut acc = Self::new(sample_name, is_paired_track);
        acc.defer_rna_targets = true;
        acc
    }

    /// Attach finalized merged RNA target intervals after concurrent Pass-1 streaming completes.
    pub fn set_rna_targets(&mut self, targets: Option<RnaTargetIntervalsByChrom>) {
        self.rna_targets = targets;
        self.defer_rna_targets = false;
    }

    /// Construct a bounded-memory nascent accumulator guided by RNA calibration loci.
    ///
    /// Retains full 10-bp resolution inside `rna_summaries` target loci (`+-500 bp`),
    /// plus a bounded adaptive-stride background sample (`<= 250,000` bins/strand) for
    /// `active_uq_norm` and `noise_floor` estimation without truncating downstream chromosomes.
    pub fn new_with_rna_targets(
        sample_name: impl Into<String>,
        is_paired_track: bool,
        rna_summaries: &[RnaCalibSummary],
    ) -> Self {
        Self {
            sample_name: sample_name.into(),
            is_paired_track,
            total_signal: 0.0,
            point_total_signal: 0.0,
            rna_targets: build_merged_rna_targets(rna_summaries).map(Arc::new),
            defer_rna_targets: false,
            fwd_10bp: FastHashMap::default(),
            rev_10bp: FastHashMap::default(),
            fwd_5p_10bp: FastHashMap::default(),
            rev_5p_10bp: FastHashMap::default(),
            fwd_3p_10bp: FastHashMap::default(),
            rev_3p_10bp: FastHashMap::default(),
            bg_body: StrideBgPair::new(MAX_BG_SAMPLE_BINS_PER_STRAND),
            bg_5p: StrideBgPair::new(MAX_BG_SAMPLE_BINS_PER_STRAND),
            bg_3p: StrideBgPair::new(MAX_BG_SAMPLE_BINS_PER_STRAND),
            width1_signal: 0.0,
            multi_bp_signal: 0.0,
            rolling_fwd: Rolling1bpWindow::new(),
            rolling_rev: Rolling1bpWindow::new(),
            stats_5p: Peak1bpStats::default(),
            stats_3p: Peak1bpStats::default(),
            stats_body: Peak1bpStats::default(),
        }
    }

    #[cfg(test)]
    fn with_bg_cap_for_test(mut self, cap_per_strand: usize) -> Self {
        self.bg_body = StrideBgPair::new(cap_per_strand);
        self.bg_5p = StrideBgPair::new(cap_per_strand);
        self.bg_3p = StrideBgPair::new(cap_per_strand);
        self
    }

    #[inline]
    fn observe_span_10bp(
        &mut self,
        is_fwd: bool,
        chrom_id: usize,
        start: u32,
        end: u32,
        weight: f32,
    ) {
        if self.defer_rna_targets {
            self.bg_body
                .observe_span(is_fwd, chrom_id, start, end, weight);
            return;
        }
        let b0 = start / NASC_BIN_BP;
        let b1 = (end - 1) / NASC_BIN_BP;

        if let Some(targets_by_chrom) = &self.rna_targets {
            // Spatially uniform adaptive-stride background sample across ALL chromosomes
            self.bg_body
                .observe_span(is_fwd, chrom_id, start, end, weight);

            let overlaps_target = targets_by_chrom
                .get(chrom_id)
                .map(|intervals| span_overlaps_targets(intervals, start, end))
                .unwrap_or(false);

            if overlaps_target {
                let map = if is_fwd {
                    &mut self.fwd_10bp
                } else {
                    &mut self.rev_10bp
                };
                let intervals = &targets_by_chrom[chrom_id];
                for b in b0..=b1 {
                    let ws = b * NASC_BIN_BP;
                    let we = ws.saturating_add(NASC_BIN_BP);
                    if span_overlaps_targets(intervals, ws, we) {
                        let ov = end.min(we).saturating_sub(start.max(ws));
                        if ov > 0 {
                            let key = pack_bin_key(chrom_id, b);
                            *map.entry(key).or_insert(0.0) +=
                                (ov as f32) * weight / (NASC_BIN_BP as f32);
                        }
                    }
                }
            }
        } else {
            let map = if is_fwd {
                &mut self.fwd_10bp
            } else {
                &mut self.rev_10bp
            };
            for b in b0..=b1 {
                let ws = b * NASC_BIN_BP;
                let we = ws.saturating_add(NASC_BIN_BP);
                let ov = end.min(we).saturating_sub(start.max(ws));
                if ov > 0 {
                    let key = pack_bin_key(chrom_id, b);
                    *map.entry(key).or_insert(0.0) += (ov as f32) * weight / (NASC_BIN_BP as f32);
                }
            }
        }
    }

    #[inline]
    fn observe_point_10bp(
        &mut self,
        is_5p: bool,
        is_fwd: bool,
        chrom_id: usize,
        pos: u32,
        weight: f32,
    ) {
        let b = pos / NASC_BIN_BP;
        let add_val = weight / (NASC_BIN_BP as f32);

        if let Some(targets_by_chrom) = &self.rna_targets {
            if is_5p {
                self.bg_5p.observe_bin(is_fwd, chrom_id, b, add_val);
            } else {
                self.bg_3p.observe_bin(is_fwd, chrom_id, b, add_val);
            }

            let ws = b * NASC_BIN_BP;
            let we = ws.saturating_add(NASC_BIN_BP);
            let overlaps_target = targets_by_chrom
                .get(chrom_id)
                .map(|intervals| span_overlaps_targets(intervals, ws, we))
                .unwrap_or(false);
            if overlaps_target {
                let map = match (is_5p, is_fwd) {
                    (true, true) => &mut self.fwd_5p_10bp,
                    (true, false) => &mut self.rev_5p_10bp,
                    (false, true) => &mut self.fwd_3p_10bp,
                    (false, false) => &mut self.rev_3p_10bp,
                };
                *map.entry(pack_bin_key(chrom_id, b)).or_insert(0.0) += add_val;
            }
        } else {
            let map = match (is_5p, is_fwd) {
                (true, true) => &mut self.fwd_5p_10bp,
                (true, false) => &mut self.rev_5p_10bp,
                (false, true) => &mut self.fwd_3p_10bp,
                (false, false) => &mut self.rev_3p_10bp,
            };
            *map.entry(pack_bin_key(chrom_id, b)).or_insert(0.0) += add_val;
        }
    }

    /// Observe only global signal totals & rolling 1-bp kurtosis/autocorr stats from a BAM read;
    /// 10-bp bin calibration maps are ingested per finalized tile via `observe_finalized_tile`.
    pub fn observe_read_stats_only(&mut self, read: &AlignedRead) {
        let w = read.weight();
        if w <= 0.0 || !w.is_finite() || read.end <= read.start {
            return;
        }
        let is_fwd = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R2Rev);

        for &(bs, be) in &read.blocks {
            if be <= bs {
                continue;
            }
            self.total_signal += ((be - bs) as f64) * (w as f64);
        }
        self.point_total_signal += w as f64;

        if self.stats_body.count < MAX_PEAK_SAMPLES {
            let right_base = read.end - 1;
            let (read_5p, read_3p) = match read.raw_orient {
                RawOrient::R1Fwd | RawOrient::R2Fwd => (read.start, right_base),
                RawOrient::R1Rev | RawOrient::R2Rev => (right_base, read.start),
            };
            let rolling = if is_fwd {
                &mut self.rolling_fwd
            } else {
                &mut self.rolling_rev
            };
            rolling.ensure_pos(
                read.chrom_id,
                read.start,
                &mut self.stats_5p,
                &mut self.stats_3p,
                &mut self.stats_body,
            );
            let ws = rolling.win_start;
            let we = ws + ROLLING_WIN_LEN as u32;
            if read_5p >= ws && read_5p < we {
                rolling.buf_a[(read_5p - ws) as usize] += w;
                rolling.has_signal = true;
            }
            if read_3p >= ws && read_3p < we {
                rolling.buf_b[(read_3p - ws) as usize] += w;
                rolling.has_signal = true;
            }
            for &(bs, be) in &read.blocks {
                let s = bs.max(ws);
                let e = be.min(we);
                for p in s..e {
                    rolling.buf_body[(p - ws) as usize] += w;
                    rolling.has_signal = true;
                }
            }
        }
    }

    /// Ingest only bounded-memory background samples from a finalized `NascentTileSketch`
    /// while RNA calibration runs concurrently in Pass 1.
    pub fn observe_finalized_tile_bg_only(&mut self, chrom_id: usize, sketch: &NascentTileSketch) {
        let pt_scale = 1.0_f32 / (COARSE_BIN_SIZE as f32);
        observe_tile_bins_bg_only(
            &sketch.plus_body_10bp,
            1.0,
            true,
            chrom_id,
            &mut self.bg_body,
        );
        observe_tile_bins_bg_only(
            &sketch.minus_body_10bp,
            1.0,
            false,
            chrom_id,
            &mut self.bg_body,
        );
        observe_tile_bins_bg_only(
            &sketch.plus_5p_10bp,
            pt_scale,
            true,
            chrom_id,
            &mut self.bg_5p,
        );
        observe_tile_bins_bg_only(
            &sketch.minus_5p_10bp,
            pt_scale,
            false,
            chrom_id,
            &mut self.bg_5p,
        );
        observe_tile_bins_bg_only(
            &sketch.plus_3p_10bp,
            pt_scale,
            true,
            chrom_id,
            &mut self.bg_3p,
        );
        observe_tile_bins_bg_only(
            &sketch.minus_3p_10bp,
            pt_scale,
            false,
            chrom_id,
            &mut self.bg_3p,
        );
    }

    /// Ingest only the RNA-target-overlapping 10-bp bins (or all bins if `rna_targets` is `None`)
    /// from a finalized `NascentTileSketch` after concurrent Pass-1 streaming completes.
    pub fn observe_finalized_tile_targets_only(
        &mut self,
        chrom_id: usize,
        sketch: &NascentTileSketch,
        rna_targets: Option<&[Vec<(u32, u32)>]>,
    ) {
        let pt_scale = 1.0_f32 / (COARSE_BIN_SIZE as f32);
        observe_tile_bins_targets_only(
            &sketch.plus_body_10bp,
            1.0,
            chrom_id,
            rna_targets,
            &mut self.fwd_10bp,
        );
        observe_tile_bins_targets_only(
            &sketch.minus_body_10bp,
            1.0,
            chrom_id,
            rna_targets,
            &mut self.rev_10bp,
        );
        observe_tile_bins_targets_only(
            &sketch.plus_5p_10bp,
            pt_scale,
            chrom_id,
            rna_targets,
            &mut self.fwd_5p_10bp,
        );
        observe_tile_bins_targets_only(
            &sketch.minus_5p_10bp,
            pt_scale,
            chrom_id,
            rna_targets,
            &mut self.rev_5p_10bp,
        );
        observe_tile_bins_targets_only(
            &sketch.plus_3p_10bp,
            pt_scale,
            chrom_id,
            rna_targets,
            &mut self.fwd_3p_10bp,
        );
        observe_tile_bins_targets_only(
            &sketch.minus_3p_10bp,
            pt_scale,
            chrom_id,
            rna_targets,
            &mut self.rev_3p_10bp,
        );
    }

    /// Ingest pre-aggregated sorted 10-bp bins from a finalized `NascentTileSketch`
    /// (avoiding duplicate per-read 10-bp HashMap hashing during Pass-1 BAM streaming).
    pub fn observe_finalized_tile(&mut self, chrom_id: usize, sketch: &NascentTileSketch) {
        let pt_scale = 1.0_f32 / (COARSE_BIN_SIZE as f32);
        let targets = self.rna_targets.as_deref().map(Vec::as_slice);
        observe_tile_bins_10bp(
            &sketch.plus_body_10bp,
            1.0,
            true,
            chrom_id,
            targets,
            &mut self.bg_body,
            &mut self.fwd_10bp,
        );
        observe_tile_bins_10bp(
            &sketch.minus_body_10bp,
            1.0,
            false,
            chrom_id,
            targets,
            &mut self.bg_body,
            &mut self.rev_10bp,
        );
        observe_tile_bins_10bp(
            &sketch.plus_5p_10bp,
            pt_scale,
            true,
            chrom_id,
            targets,
            &mut self.bg_5p,
            &mut self.fwd_5p_10bp,
        );
        observe_tile_bins_10bp(
            &sketch.minus_5p_10bp,
            pt_scale,
            false,
            chrom_id,
            targets,
            &mut self.bg_5p,
            &mut self.rev_5p_10bp,
        );
        observe_tile_bins_10bp(
            &sketch.plus_3p_10bp,
            pt_scale,
            true,
            chrom_id,
            targets,
            &mut self.bg_3p,
            &mut self.fwd_3p_10bp,
        );
        observe_tile_bins_10bp(
            &sketch.minus_3p_10bp,
            pt_scale,
            false,
            chrom_id,
            targets,
            &mut self.bg_3p,
            &mut self.rev_3p_10bp,
        );
    }

    /// Observe one primary alignment from a nascent BAM/CRAM.
    pub fn observe_read(&mut self, read: &AlignedRead) {
        let w = read.weight();
        if w <= 0.0 || !w.is_finite() || read.end <= read.start {
            return;
        }
        let is_fwd = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R2Rev);

        for &(bs, be) in &read.blocks {
            if be <= bs {
                continue;
            }
            self.total_signal += ((be - bs) as f64) * (w as f64);
            self.observe_span_10bp(is_fwd, read.chrom_id, bs, be, w);
        }

        // Track 1-nt 5'-end and 3'-end 10-bp bin means matching NascentTileBuilder::ingest_nascent_bam_read
        // and NascentTileSketch::resolved_signal_10bp (endpoint sum / 10).
        let right_base = read.end - 1;
        let (pt_5p, pt_3p) = if is_fwd {
            (read.start, right_base)
        } else {
            (right_base, read.start)
        };
        self.point_total_signal += w as f64;
        self.observe_point_10bp(true, is_fwd, read.chrom_id, pt_5p, w);
        self.observe_point_10bp(false, is_fwd, read.chrom_id, pt_3p, w);

        // Update 1-bp rolling window for peak kurtosis & lag-1 autocorrelation
        if self.stats_body.count < MAX_PEAK_SAMPLES {
            let (read_5p, read_3p) = match read.raw_orient {
                RawOrient::R1Fwd | RawOrient::R2Fwd => (read.start, right_base),
                RawOrient::R1Rev | RawOrient::R2Rev => (right_base, read.start),
            };
            let rolling = if is_fwd {
                &mut self.rolling_fwd
            } else {
                &mut self.rolling_rev
            };
            rolling.ensure_pos(
                read.chrom_id,
                read.start,
                &mut self.stats_5p,
                &mut self.stats_3p,
                &mut self.stats_body,
            );
            let ws = rolling.win_start;
            let we = ws + ROLLING_WIN_LEN as u32;
            if read_5p >= ws && read_5p < we {
                rolling.buf_a[(read_5p - ws) as usize] += w;
                rolling.has_signal = true;
            }
            if read_3p >= ws && read_3p < we {
                rolling.buf_b[(read_3p - ws) as usize] += w;
                rolling.has_signal = true;
            }
            for &(bs, be) in &read.blocks {
                let s = bs.max(ws);
                let e = be.min(we);
                for p in s..e {
                    rolling.buf_body[(p - ws) as usize] += w;
                    rolling.has_signal = true;
                }
            }
        }
    }

    /// Observe one interval from a `<plus>,<minus>` BigWig/bedGraph track.
    pub fn observe_track_interval(&mut self, interval: &TrackInterval) {
        if interval.end <= interval.start || interval.value <= 0.0 || !interval.value.is_finite() {
            return;
        }
        let val = interval.value.abs();
        let len = interval.end - interval.start;
        self.total_signal += (len as f64) * (val as f64);

        if len == 1 {
            self.width1_signal += val as f64;
        } else {
            self.multi_bp_signal += (len as f64) * (val as f64);
        }

        let is_plus = interval.strand != Strand::Minus;
        self.observe_span_10bp(
            is_plus,
            interval.chrom_id,
            interval.start,
            interval.end,
            val,
        );

        if self.stats_body.count < MAX_PEAK_SAMPLES {
            let rolling = if is_plus {
                &mut self.rolling_fwd
            } else {
                &mut self.rolling_rev
            };
            rolling.ensure_pos(
                interval.chrom_id,
                interval.start,
                &mut self.stats_5p,
                &mut self.stats_3p,
                &mut self.stats_body,
            );
            let ws = rolling.win_start;
            let we = ws + ROLLING_WIN_LEN as u32;
            let s = interval.start.max(ws);
            let e = interval.end.min(we);
            for p in s..e {
                let idx = (p - ws) as usize;
                rolling.buf_body[idx] += val;
                rolling.buf_a[idx] += val;
                rolling.buf_b[idx] += val;
                rolling.has_signal = true;
            }
        }
    }

    /// Finalize nascent calibration given optional RNA calibration summaries.
    pub fn finalize(
        mut self,
        rna_summaries: &[RnaCalibSummary],
        chrom_registry: &ChromRegistry,
    ) -> NascentCalibSummary {
        self.rolling_fwd
            .flush_into(&mut self.stats_5p, &mut self.stats_3p, &mut self.stats_body);
        self.rolling_rev
            .flush_into(&mut self.stats_5p, &mut self.stats_3p, &mut self.stats_body);

        let mut fwd_sorted: Vec<(u64, f32)> =
            std::mem::take(&mut self.fwd_10bp).into_iter().collect();
        fwd_sorted.sort_unstable_by_key(|&(k, _)| k);
        let mut rev_sorted: Vec<(u64, f32)> =
            std::mem::take(&mut self.rev_10bp).into_iter().collect();
        rev_sorted.sort_unstable_by_key(|&(k, _)| k);

        let polarity = if self.is_paired_track {
            NascentPolarity::PairedTrack
        } else if !rna_summaries.is_empty() {
            infer_polarity_vs_rna(&fwd_sorted, &rev_sorted, rna_summaries)
        } else {
            infer_polarity_nascent_only(&fwd_sorted, &rev_sorted)
        };

        let resolution = if self.is_paired_track {
            let tot_w = self.width1_signal + self.multi_bp_signal;
            let width1_frac = if tot_w > 0.0 {
                self.width1_signal / tot_w
            } else {
                0.0
            };
            let autocorr = self.stats_body.mean_autocorr();
            let kurt = self.stats_body.mean_kurtosis();
            if width1_frac > 0.6 || (autocorr < 0.25 && kurt > 6.0) {
                NascentResolution::SingleNt3Prime
            } else {
                NascentResolution::FragmentBody
            }
        } else {
            let (stats_rna_3p, stats_rna_5p) = match polarity {
                NascentPolarity::Sense | NascentPolarity::PairedTrack => {
                    (&self.stats_3p, &self.stats_5p)
                }
                NascentPolarity::AntisenseR1 => (&self.stats_5p, &self.stats_3p),
            };
            let kurt_3p = stats_rna_3p.mean_kurtosis();
            let kurt_5p = stats_rna_5p.mean_kurtosis();
            let kurt_body = self.stats_body.mean_kurtosis();
            let ac_3p = stats_rna_3p.mean_autocorr();
            let ac_body = self.stats_body.mean_autocorr();
            if (kurt_3p > kurt_5p * 1.15 && kurt_3p > kurt_body * 1.3 && ac_3p < 0.45)
                || (ac_body < 0.35 && kurt_body > 6.0)
            {
                NascentResolution::SingleNt3Prime
            } else {
                NascentResolution::FragmentBody
            }
        };

        // Select the exact Pass-2-consistent 10-bp bin representation (B1 fix):
        // - BAM/CRAM + SingleNt3Prime:
        //     Sense       => plus = fwd_3p/10, minus = rev_3p/10
        //     AntisenseR1 => plus = rev_5p/10, minus = fwd_5p/10
        // - FragmentBody or PairedTrack:
        //     Sense/PairedTrack => plus = fwd_body, minus = rev_body
        //     AntisenseR1       => plus = rev_body, minus = fwd_body
        let use_single_nt_bam =
            !self.is_paired_track && resolution == NascentResolution::SingleNt3Prime;
        let flip_polarity = polarity == NascentPolarity::AntisenseR1;

        let (plus_10bp_sorted, minus_10bp_sorted, selected_bg) = if use_single_nt_bam {
            let (raw_plus, raw_minus, bg_pair) = if flip_polarity {
                (
                    std::mem::take(&mut self.rev_5p_10bp),
                    std::mem::take(&mut self.fwd_5p_10bp),
                    self.bg_5p,
                )
            } else {
                (
                    std::mem::take(&mut self.fwd_3p_10bp),
                    std::mem::take(&mut self.rev_3p_10bp),
                    self.bg_3p,
                )
            };
            let mut p_sorted: Vec<(u64, f32)> = raw_plus.into_iter().collect();
            p_sorted.sort_unstable_by_key(|&(k, _)| k);
            let mut m_sorted: Vec<(u64, f32)> = raw_minus.into_iter().collect();
            m_sorted.sort_unstable_by_key(|&(k, _)| k);
            (p_sorted, m_sorted, bg_pair)
        } else {
            let (p_sorted, m_sorted) = if flip_polarity {
                (rev_sorted, fwd_sorted)
            } else {
                (fwd_sorted, rev_sorted)
            };
            (p_sorted, m_sorted, self.bg_body)
        };

        let (noise_floor, active_uq_norm) = if self.rna_targets.is_some() && !selected_bg.is_empty()
        {
            let (bg_plus, bg_minus, eff_stride) = selected_bg.into_oriented(flip_polarity);
            compute_nascent_depth_stats_with_stride(&bg_plus, &bg_minus, chrom_registry, eff_stride)
        } else {
            compute_nascent_depth_stats_with_stride(
                &plus_10bp_sorted,
                &minus_10bp_sorted,
                chrom_registry,
                1,
            )
        };

        let resolved_total_signal = if use_single_nt_bam && self.point_total_signal > 0.0 {
            self.point_total_signal
        } else {
            self.total_signal
        };

        let calibration = NascentCalibration {
            sample_name: self.sample_name,
            polarity,
            resolution,
            noise_floor,
            active_uq_norm,
            total_signal: resolved_total_signal,
        };

        NascentCalibSummary {
            calibration,
            plus_10bp_sorted,
            minus_10bp_sorted,
        }
    }
}

fn observe_tile_bins_bg_only(
    bins: &[(u32, f32)],
    scale: f32,
    is_fwd: bool,
    chrom_id: usize,
    bg: &mut StrideBgPair,
) {
    for &(pos, raw_v) in bins {
        let val = raw_v * scale;
        if val <= 0.0 || !val.is_finite() {
            continue;
        }
        let b = pos / NASC_BIN_BP;
        bg.observe_bin(is_fwd, chrom_id, b, val);
    }
}

fn observe_tile_bins_targets_only(
    bins: &[(u32, f32)],
    scale: f32,
    chrom_id: usize,
    rna_targets: Option<&[Vec<(u32, u32)>]>,
    dst: &mut FastHashMap<u64, f32>,
) {
    if bins.is_empty() {
        return;
    }
    if let Some(targets_by_chrom) = rna_targets {
        let intervals = targets_by_chrom
            .get(chrom_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        if intervals.is_empty() {
            return;
        }
        let mut t_idx = intervals.partition_point(|&(_, e)| e <= bins[0].0);
        for &(pos, raw_v) in bins {
            let val = raw_v * scale;
            if val <= 0.0 || !val.is_finite() {
                continue;
            }
            while t_idx < intervals.len() && intervals[t_idx].1 <= pos {
                t_idx += 1;
            }
            if t_idx < intervals.len() && intervals[t_idx].0 < pos.saturating_add(NASC_BIN_BP) {
                let b = pos / NASC_BIN_BP;
                *dst.entry(pack_bin_key(chrom_id, b)).or_insert(0.0) += val;
            }
        }
    } else {
        for &(pos, raw_v) in bins {
            let val = raw_v * scale;
            if val <= 0.0 || !val.is_finite() {
                continue;
            }
            let b = pos / NASC_BIN_BP;
            *dst.entry(pack_bin_key(chrom_id, b)).or_insert(0.0) += val;
        }
    }
}

fn observe_tile_bins_10bp(
    bins: &[(u32, f32)],
    scale: f32,
    is_fwd: bool,
    chrom_id: usize,
    rna_targets: Option<&[Vec<(u32, u32)>]>,
    bg: &mut StrideBgPair,
    dst: &mut FastHashMap<u64, f32>,
) {
    if bins.is_empty() {
        return;
    }
    if let Some(targets_by_chrom) = rna_targets {
        let intervals = targets_by_chrom
            .get(chrom_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let mut t_idx = if !intervals.is_empty() {
            intervals.partition_point(|&(_, e)| e <= bins[0].0)
        } else {
            0
        };
        for &(pos, raw_v) in bins {
            let val = raw_v * scale;
            if val <= 0.0 || !val.is_finite() {
                continue;
            }
            let b = pos / NASC_BIN_BP;
            bg.observe_bin(is_fwd, chrom_id, b, val);
            while t_idx < intervals.len() && intervals[t_idx].1 <= pos {
                t_idx += 1;
            }
            if t_idx < intervals.len() && intervals[t_idx].0 < pos.saturating_add(NASC_BIN_BP) {
                *dst.entry(pack_bin_key(chrom_id, b)).or_insert(0.0) += val;
            }
        }
    } else {
        for &(pos, raw_v) in bins {
            let val = raw_v * scale;
            if val <= 0.0 || !val.is_finite() {
                continue;
            }
            let b = pos / NASC_BIN_BP;
            *dst.entry(pack_bin_key(chrom_id, b)).or_insert(0.0) += val;
        }
    }
}

fn infer_polarity_vs_rna(
    fwd_10bp: &[(u64, f32)],
    rev_10bp: &[(u64, f32)],
    rna_summaries: &[RnaCalibSummary],
) -> NascentPolarity {
    // Collect top 500 stranded spliced RNA loci across cohort
    let mut stranded_loci: Vec<&CalibGeneLocus> = Vec::new();
    for rs in rna_summaries {
        for l in &rs.top_loci {
            if l.strand == Strand::Plus || l.strand == Strand::Minus {
                stranded_loci.push(l);
            }
        }
    }
    stranded_loci.sort_by(|a, b| {
        b.junc_support
            .total_cmp(&a.junc_support)
            .then_with(|| a.chrom_id.cmp(&b.chrom_id))
            .then_with(|| a.start.cmp(&b.start))
    });
    stranded_loci.truncate(500);

    if stranded_loci.is_empty() {
        return infer_polarity_nascent_only(fwd_10bp, rev_10bp);
    }

    let mut sense_sum = 0.0f64;
    let mut anti_sum = 0.0f64;
    let mut rna_signs: Vec<f64> = Vec::with_capacity(stranded_loci.len());
    let mut nasc_diffs: Vec<f64> = Vec::with_capacity(stranded_loci.len());

    for l in stranded_loci {
        let f_sig = query_10bp_mean(fwd_10bp, l.chrom_id, l.start, l.end) as f64;
        let r_sig = query_10bp_mean(rev_10bp, l.chrom_id, l.start, l.end) as f64;
        if f_sig + r_sig <= 0.0 {
            continue;
        }
        match l.strand {
            Strand::Plus => {
                sense_sum += f_sig;
                anti_sum += r_sig;
                rna_signs.push(1.0);
                nasc_diffs.push(f_sig - r_sig);
            }
            Strand::Minus => {
                sense_sum += r_sig;
                anti_sum += f_sig;
                rna_signs.push(-1.0);
                nasc_diffs.push(f_sig - r_sig);
            }
            Strand::Unstranded => {}
        }
    }

    if rna_signs.is_empty() {
        return infer_polarity_nascent_only(fwd_10bp, rev_10bp);
    }

    // Dot-product cross-correlation between RNA strand sign and (fwd - rev) nascent signal
    let cross_corr: f64 = rna_signs
        .iter()
        .zip(nasc_diffs.iter())
        .map(|(s, d)| s * d)
        .sum();

    if cross_corr >= 0.0 && sense_sum >= anti_sum {
        NascentPolarity::Sense
    } else {
        NascentPolarity::AntisenseR1
    }
}

fn infer_polarity_nascent_only(
    fwd_10bp: &[(u64, f32)],
    rev_10bp: &[(u64, f32)],
) -> NascentPolarity {
    // Exploit Pol II pause-peak [+20, +2000] vs [-2000, -20] asymmetry + divergent upstream signal LLR.
    // Select only prominent local pause peaks so flat/TES gene-body bins on long (>= 5 kb) TUs
    // do not overwhelm true promoter-proximal pause peaks.
    #[derive(Clone, Copy)]
    struct PeakCand {
        chrom_id: usize,
        pos: u32,
        val: f32,
        is_rev: bool,
    }

    let collect_spaced_peaks = |same_bins: &[(u64, f32)], is_rev: bool| -> Vec<PeakCand> {
        if same_bins.is_empty() {
            return Vec::new();
        }
        let mut sorted_by_val: Vec<(u64, f32)> = same_bins.to_vec();
        sorted_by_val.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut chosen: Vec<PeakCand> = Vec::with_capacity(150);
        for (k, val) in sorted_by_val {
            if val <= 0.0 {
                break;
            }
            let (cid, b) = unpack_bin_key(k);
            let pos = b * NASC_BIN_BP;
            let too_close = chosen
                .iter()
                .any(|c| c.chrom_id == cid && c.pos.abs_diff(pos) < 500);
            if too_close {
                continue;
            }
            chosen.push(PeakCand {
                chrom_id: cid,
                pos,
                val,
                is_rev,
            });
            if chosen.len() >= 150 {
                break;
            }
        }
        chosen
    };

    let mut all_peaks = collect_spaced_peaks(fwd_10bp, false);
    all_peaks.extend(collect_spaced_peaks(rev_10bp, true));
    if all_peaks.is_empty() {
        return NascentPolarity::Sense;
    }

    all_peaks.sort_by(|a, b| {
        b.val
            .total_cmp(&a.val)
            .then_with(|| a.chrom_id.cmp(&b.chrom_id))
            .then_with(|| a.pos.cmp(&b.pos))
    });

    // Compute robust reference peak height (skipping up to 3 extreme chrM/rRNA outliers when enough peaks exist)
    let skip = (all_peaks.len() / 10).min(3);
    let win_end = (skip + 20).min(all_peaks.len());
    let mut ref_vals: Vec<f32> = all_peaks[skip..win_end].iter().map(|p| p.val).collect();
    let ref_mid = ref_vals.len() / 2;
    let (_, top_ref_mut, _) = ref_vals.select_nth_unstable_by(ref_mid, |a, b| a.total_cmp(b));
    let top_ref = *top_ref_mut;

    let mut non_zero_vals: Vec<f32> = fwd_10bp
        .iter()
        .chain(rev_10bp.iter())
        .filter_map(|&(_, v)| if v > 0.0 { Some(v) } else { None })
        .collect();
    let median_nonzero = if non_zero_vals.is_empty() {
        0.0
    } else {
        let mid = non_zero_vals.len() / 2;
        let (_, m, _) = non_zero_vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        *m
    };

    let height_thresh = (top_ref * 0.15).max(median_nonzero * 2.5);

    let mut prominent_peaks: Vec<PeakCand> = all_peaks
        .iter()
        .copied()
        .filter(|p| {
            if p.val < height_thresh {
                return false;
            }
            let same_bins = if p.is_rev { rev_10bp } else { fwd_10bp };
            let left_flank = query_10bp_mean(
                same_bins,
                p.chrom_id,
                p.pos.saturating_sub(600),
                p.pos.saturating_sub(100),
            );
            let right_flank = query_10bp_mean(
                same_bins,
                p.chrom_id,
                p.pos.saturating_add(100),
                p.pos.saturating_add(600),
            );
            p.val >= 1.8 * left_flank.max(right_flank)
        })
        .collect();

    if prominent_peaks.len() < 3 {
        prominent_peaks = all_peaks
            .into_iter()
            .filter(|p| p.val >= top_ref * 0.35)
            .collect();
    }

    let mut llr_sense_vs_anti = 0.0f64;
    for p in prominent_peaks {
        let (same_bins, opp_bins) = if p.is_rev {
            (rev_10bp, fwd_10bp)
        } else {
            (fwd_10bp, rev_10bp)
        };

        // Downstream elongation body vs upstream on same strand
        let right_same = query_10bp_sum(
            same_bins,
            p.chrom_id,
            p.pos.saturating_add(20),
            p.pos.saturating_add(2000),
        ) as f64;
        let left_same = query_10bp_sum(
            same_bins,
            p.chrom_id,
            p.pos.saturating_sub(2000),
            p.pos.saturating_sub(20),
        ) as f64;

        // Divergent opposite-strand signal upstream of TSS
        let left_opp = query_10bp_sum(
            opp_bins,
            p.chrom_id,
            p.pos.saturating_sub(1000),
            p.pos.saturating_sub(20),
        ) as f64;
        let right_opp = query_10bp_sum(
            opp_bins,
            p.chrom_id,
            p.pos.saturating_add(20),
            p.pos.saturating_add(1000),
        ) as f64;

        let (s_evidence, a_evidence) = if !p.is_rev {
            (right_same + left_opp, left_same + right_opp)
        } else {
            (left_same + right_opp, right_same + left_opp)
        };
        let tot = s_evidence + a_evidence;
        if tot > 0.0 {
            let log_ratio = ((s_evidence + 1.0) / (a_evidence + 1.0)).ln();
            llr_sense_vs_anti += log_ratio * (1.0 + tot).ln();
        }
    }

    if llr_sense_vs_anti >= 0.0 {
        NascentPolarity::Sense
    } else {
        NascentPolarity::AntisenseR1
    }
}

fn compute_nascent_depth_stats_with_stride(
    plus_10bp: &[(u64, f32)],
    minus_10bp: &[(u64, f32)],
    chrom_registry: &ChromRegistry,
    stride: u64,
) -> (f32, f32) {
    let mut non_zero: Vec<f32> = Vec::with_capacity(plus_10bp.len() + minus_10bp.len());
    for &(_, v) in plus_10bp {
        if v > 0.0 {
            non_zero.push(v);
        }
    }
    for &(_, v) in minus_10bp {
        if v > 0.0 {
            non_zero.push(v);
        }
    }

    if non_zero.is_empty() {
        return (0.01, 1.0);
    }

    non_zero.sort_unstable_by(|a, b| a.total_cmp(b));
    let uq_idx = ((non_zero.len() as f64) * 0.75).floor() as usize;
    let active_uq_norm = non_zero[uq_idx.min(non_zero.len() - 1)].max(1e-3);

    let total_bins: u64 = chrom_registry
        .chroms
        .iter()
        .map(|(_, len)| ((*len as u64) / (NASC_BIN_BP as u64)).max(1))
        .sum();
    let sampled_non_zero = (non_zero.len() as u64).saturating_mul(stride.max(1));
    let total_strand_bins = (total_bins * 2).max(sampled_non_zero);
    let active_frac = ((sampled_non_zero as f64) / (total_strand_bins.max(1) as f64)).min(1.0);

    let q25_idx = ((non_zero.len() as f64) * 0.25).floor() as usize;
    let low_bin = non_zero[q25_idx.min(non_zero.len() - 1)];

    // Scale noise floor by occupied genome fraction so sparse single-nt tracks have realistic bg
    let raw_noise = if active_frac < 0.2 {
        low_bin * (active_frac as f32).max(0.02)
    } else {
        low_bin * 0.25
    };
    let noise_floor = raw_noise.clamp(1e-4, (0.25 * active_uq_norm).max(1e-4));

    (noise_floor, active_uq_norm)
}

pub(crate) fn query_10bp_mean(bins: &[(u64, f32)], chrom_id: usize, start: u32, end: u32) -> f32 {
    if end <= start || bins.is_empty() {
        return 0.0;
    }
    let b0 = start / NASC_BIN_BP;
    let b1 = (end - 1) / NASC_BIN_BP;
    let n_bins = (b1 - b0 + 1) as f32;
    query_10bp_sum(bins, chrom_id, start, end) / n_bins
}

pub(crate) fn query_10bp_sum(bins: &[(u64, f32)], chrom_id: usize, start: u32, end: u32) -> f32 {
    if end <= start || bins.is_empty() {
        return 0.0;
    }
    let b0 = start / NASC_BIN_BP;
    let b1 = (end - 1) / NASC_BIN_BP;
    let k_lo = pack_bin_key(chrom_id, b0);
    let k_hi = pack_bin_key(chrom_id, b1);
    let idx = bins.partition_point(|&(k, _)| k < k_lo);
    let mut sum = 0.0f32;
    for &(k, v) in &bins[idx..] {
        if k > k_hi {
            break;
        }
        sum += v;
    }
    sum
}

pub fn build_merged_rna_targets_arc(
    rna_summaries: &[RnaCalibSummary],
) -> Option<RnaTargetIntervalsByChrom> {
    build_merged_rna_targets(rna_summaries).map(Arc::new)
}

fn build_merged_rna_targets(rna_summaries: &[RnaCalibSummary]) -> Option<Vec<Vec<(u32, u32)>>> {
    let mut max_chrom_id = 0usize;
    let mut any = false;
    for rs in rna_summaries {
        for loc in &rs.top_loci {
            max_chrom_id = max_chrom_id.max(loc.chrom_id);
            any = true;
        }
    }
    if !any {
        return None;
    }
    let mut by_chrom: Vec<Vec<(u32, u32)>> = vec![Vec::new(); max_chrom_id + 1];
    for rs in rna_summaries {
        for loc in &rs.top_loci {
            let s = loc.start.saturating_sub(500);
            let e = loc.end.saturating_add(500);
            if e > s {
                by_chrom[loc.chrom_id].push((s, e));
            }
        }
    }
    for intervals in &mut by_chrom {
        if intervals.is_empty() {
            continue;
        }
        intervals.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
        for (s, e) in intervals.drain(..) {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        *intervals = merged;
    }
    Some(by_chrom)
}

#[inline]
fn span_overlaps_targets(intervals: &[(u32, u32)], start: u32, end: u32) -> bool {
    if intervals.is_empty() || end <= start {
        return false;
    }
    let idx = intervals.partition_point(|&(_, e)| e <= start);
    idx < intervals.len() && intervals[idx].0 < end
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;

    fn make_read(chrom_id: usize, s: u32, e: u32, orient: RawOrient) -> AlignedRead {
        AlignedRead {
            chrom_id,
            start: s,
            end: e,
            blocks: smallvec![(s, e)],
            introns: smallvec![],
            left_overhangs: smallvec![],
            right_overhangs: smallvec![],
            raw_orient: orient,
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
    fn nascent_only_antisense_r1_survives_long_bodies_and_single_outlier() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 300_000);
        let chrm = reg.get_or_insert("chrM", 20_000);

        let mut acc = NascentCalibAccumulator::new("pro_anti_r1", false);

        // 8 long 5.5 kb AntisenseR1 paused genes (R1Rev on Plus, R1Fwd on Minus)
        for g in 0..8u32 {
            let base = 10_000 + g * 25_000;
            let len = 5_500u32;
            let is_plus = g % 2 == 0;
            let orient = if is_plus {
                RawOrient::R1Rev
            } else {
                RawOrient::R1Fwd
            };

            for i in 0..200u32 {
                let rlen = 28 + (i % 16);
                let (s, e) = if is_plus {
                    (base + 42 - rlen, base + 42)
                } else {
                    (base + len - 42, base + len - 42 + rlen)
                };
                acc.observe_read(&make_read(chr1, s, e, orient));
            }
            let mut pos = base;
            while pos + 35 <= base + len {
                acc.observe_read(&make_read(chr1, pos, pos + 35, orient));
                pos += 5;
            }
        }

        // Single extreme chrM-like outlier voting in the opposite direction
        for _ in 0..10_000u32 {
            acc.observe_read(&make_read(chrm, 5_000, 5_030, RawOrient::R1Fwd));
        }
        for p in (5_100..7_000).step_by(20) {
            for _ in 0..10 {
                acc.observe_read(&make_read(chrm, p, p + 30, RawOrient::R1Fwd));
            }
        }

        let summary = acc.finalize(&[], &reg);
        assert_eq!(summary.calibration.polarity, NascentPolarity::AntisenseR1);
    }

    #[test]
    fn b1_pass1_vs_pass2_single_nt_proseq_bam_unit_parity_and_beta_nasc() {
        use crate::calibrate::{finalize_cohort_calibration, RnaCalibAccumulator};
        use crate::graph::filters::bins_10bp_mean;
        use crate::sketch::NascentTileBuilder;

        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 300_000);

        // Build 6 multi-exon RNA loci on + strand with known intronic RNA cov = 4.0
        // and PRO-seq (AntisenseR1, SingleNt3Prime) 50-bp BAM reads whose 1-nt active site
        // (read.end - 1 on R1Rev) produces Pass-2 resolved_signal_10bp = 0.2 per 10-bp bin
        // (whereas naive body coverage would be 50x higher = 10.0 per 10-bp bin!).
        let mut rna_acc = RnaCalibAccumulator::new("rna0");
        let mut nasc_acc = NascentCalibAccumulator::new("proseq_bam", false);
        let mut tile_builder = NascentTileBuilder::new(0);

        for g in 0..6u32 {
            let base = 10_000 + g * 20_000;
            let exon_copies = 20 + (g as usize) * 8;
            let intron_copies = 4 + (g as usize) * 2;

            // Spliced junction reads + flanking exons
            for _ in 0..exon_copies {
                rna_acc.observe_read(&AlignedRead {
                    chrom_id: chr1,
                    start: base + 170,
                    end: base + 1230,
                    blocks: smallvec![(base + 170, base + 200), (base + 1200, base + 1230)],
                    introns: smallvec![(base + 200, base + 1200)],
                    left_overhangs: smallvec![30],
                    right_overhangs: smallvec![30],
                    raw_orient: RawOrient::R1Rev,
                    xs_strand: Some(Strand::Plus),
                    ..Default::default()
                });
                rna_acc.observe_read(&make_read(chr1, base, base + 200, RawOrient::R1Rev));
                rna_acc.observe_read(&make_read(chr1, base + 1200, base + 1400, RawOrient::R1Rev));
            }
            for _ in 0..intron_copies {
                rna_acc.observe_read(&make_read(chr1, base + 250, base + 1150, RawOrient::R1Rev));
            }

            // Sharp 1-nt PRO-seq pause peak (AntisenseR1: R1Rev maps to + strand; active site = read.end - 1)
            // Varying read lengths 30..65 bp all ending at exact base+45 creates huge 5p kurtosis & low autocorr
            let pause_copies = 60 + g * 15;
            for i in 0..pause_copies {
                let rlen = 30 + (i % 35);
                let r = make_read(chr1, base + 45 - rlen, base + 45, RawOrient::R1Rev);
                nasc_acc.observe_read(&r);
                tile_builder.ingest_nascent_bam_read(&r);
            }
            // Intron body reads: 2 reads per 10-bp bin, each 50 bp long ->
            //   Pass-2 SingleNt3Prime 10-bp bin mean = 2 / 10 = 0.2
            //   Old Pass-1 FragmentBody 10-bp bin mean = 2 * 50 / 10 = 10.0 (50x mismatch!)
            let copies_per_bin = (2 + g) as usize;
            for p in (base + 250..base + 1150).step_by(10) {
                for j in 0..copies_per_bin {
                    let rlen = 50 + ((j as u32) % 7);
                    let r = make_read(chr1, p + 6 - rlen, p + 6, RawOrient::R1Rev);
                    nasc_acc.observe_read(&r);
                    tile_builder.ingest_nascent_bam_read(&r);
                }
            }
        }

        let mut rna_sums = vec![rna_acc.finalize(&reg)];
        let nasc_sum = nasc_acc.finalize(&rna_sums, &reg);

        assert_eq!(nasc_sum.calibration.polarity, NascentPolarity::AntisenseR1);
        assert_eq!(
            nasc_sum.calibration.resolution,
            NascentResolution::SingleNt3Prime
        );

        let (tiles, _) = tile_builder.finish();
        assert_eq!(tiles.len(), 1);
        let tile = &tiles[0].2;
        let pass2_plus_10bp = tile.resolved_signal_10bp(
            Strand::Plus,
            nasc_sum.calibration.polarity,
            nasc_sum.calibration.resolution,
        );

        // Verify exact Pass-1 vs Pass-2 10-bp unit parity across every gene intron!
        for g in 0..6u32 {
            let base = 10_000 + g * 20_000;
            let p1 = nasc_sum.query_sense_signal(chr1, base + 250, base + 1150, Strand::Plus);
            let p2 = bins_10bp_mean(&pass2_plus_10bp, base + 250, base + 1150);
            assert!(
                (p1 - p2).abs() < 1e-4,
                "Pass-1 ({p1}) and Pass-2 ({p2}) SingleNt3Prime 10-bp signal must match within 1e-4 (gene {g})"
            );
            let expected = (2 + g) as f32 / 10.0;
            assert!(
                (p1 - expected).abs() < 1e-3,
                "expected SingleNt3Prime signal {expected}, got {p1}"
            );
        }

        // Verify beta_nasc computed by affinity.rs matches exact Pass-2 r_int / n_int ratio (~20.0, not ~0.4!)
        let mut nasc_sums = vec![nasc_sum];
        let cohort = finalize_cohort_calibration(&mut rna_sums, &mut nasc_sums, &reg);
        assert!(cohort.affinity.is_matched(0, 0));
        let beta = cohort.affinity.beta_nasc[0][0];
        // r_int = 4 + 2g, n_int = (2 + g) / 10 => r_int / n_int = 20.0 identically for all 6 genes!
        assert!(
            (beta - 20.0).abs() < 0.5,
            "expected Pass-2-scale beta_nasc ~20.0 (not 50x-deflated 0.4), got {beta}"
        );
    }

    #[test]
    fn b1_adaptive_stride_bg_preserves_downstream_chromosomes_deterministically() {
        use crate::calibrate::RnaCalibAccumulator;

        let mut reg = ChromRegistry::new();
        let c0 = reg.get_or_insert("chr1", 500_000);
        let c1 = reg.get_or_insert("chr2", 500_000);
        let c2 = reg.get_or_insert("chr3", 500_000);
        let c3 = reg.get_or_insert("chr4", 500_000);

        // One small RNA target locus on chr1 so new_with_rna_targets activates bounded bg sampling
        let mut rna_acc = RnaCalibAccumulator::new("rna");
        for _ in 0..5 {
            rna_acc.observe_read(&AlignedRead {
                chrom_id: c0,
                start: 1_000,
                end: 2_000,
                blocks: smallvec![(1_000, 1_200), (1_800, 2_000)],
                introns: smallvec![(1_200, 1_800)],
                left_overhangs: smallvec![20],
                right_overhangs: smallvec![20],
                raw_orient: RawOrient::R1Rev,
                xs_strand: Some(Strand::Plus),
                ..Default::default()
            });
        }
        let rna_sums = vec![rna_acc.finalize(&reg)];

        // Use a small bg cap (64 bins/strand) and stream 4 chromosomes:
        // chr1 has low signal (1.0), chr2..chr4 have high signal (10.0).
        // Old `else { break; }` would fill 64 bins on chr1 and completely drop chr2..chr4!
        let run_once = || {
            let mut acc = NascentCalibAccumulator::new_with_rna_targets("bw", true, &rna_sums)
                .with_bg_cap_for_test(64);
            for (ci, &(cid, val)) in [(c0, 1.0f32), (c1, 10.0), (c2, 10.0), (c3, 10.0)]
                .iter()
                .enumerate()
            {
                let _ = ci;
                for pos in (0..400_000u32).step_by(160) {
                    acc.observe_track_interval(&TrackInterval {
                        chrom_id: cid,
                        strand: Strand::Plus,
                        start: pos,
                        end: pos + 10,
                        value: val,
                    });
                }
            }
            // Inspect bg_body chrom coverage before finalize
            let mut chroms_seen = std::collections::BTreeSet::new();
            for &k in acc.bg_body.fwd.keys() {
                chroms_seen.insert(unpack_bin_key(k).0);
            }
            let stride = acc.bg_body.stride();
            let sum = acc.finalize(&rna_sums, &reg);
            (chroms_seen, stride, sum.calibration)
        };

        let (chroms_a, stride_a, cal_a) = run_once();
        let (chroms_b, stride_b, cal_b) = run_once();

        assert_eq!(chroms_a, chroms_b);
        assert_eq!(stride_a, stride_b);
        assert_eq!(cal_a, cal_b);
        assert!(
            stride_a > 16,
            "expected adaptive stride doubling > 16, got {stride_a}"
        );
        for cid in [c0, c1, c2, c3] {
            assert!(
                chroms_a.contains(&cid),
                "downstream chrom {cid} was dropped! seen={chroms_a:?}"
            );
        }
        // Because chr2..chr4 (75% of bins) have signal 10.0, active_uq_norm must reflect 10.0, not 1.0!
        assert!(
            (cal_a.active_uq_norm - 10.0).abs() < 1e-3,
            "expected active_uq_norm ~10.0 across all 4 chroms, got {}",
            cal_a.active_uq_norm
        );
    }
}
