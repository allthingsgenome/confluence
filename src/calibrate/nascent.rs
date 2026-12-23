use std::collections::HashMap;

use crate::calibrate::rna::{pack_bin_key, unpack_bin_key, CalibGeneLocus, RnaCalibSummary};
use crate::io::TrackInterval;
use crate::types::{
    AlignedRead, ChromRegistry, NascentCalibration, NascentPolarity, NascentResolution, RawOrient,
    Strand,
};

const NASC_BIN_BP: u32 = 10;
const ROLLING_WIN_LEN: usize = 2048;
const MAX_PEAK_SAMPLES: usize = 200;
const MAX_BG_SAMPLE_BINS_PER_STRAND: usize = 250_000;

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
    // Optional merged RNA target intervals per chrom_id for bounded-memory Pass-1 calibration
    rna_targets: Option<Vec<Vec<(u32, u32)>>>,
    // For BAM/CRAM: fwd = R1Fwd | R2Rev, rev = R1Rev | R2Fwd
    // For PairedTrack: fwd = Plus, rev = Minus
    fwd_10bp: HashMap<u64, f32>,
    rev_10bp: HashMap<u64, f32>,
    // Uniform 1-in-16 strided background bin maps across all genomic tiles (independent of rna_targets)
    bg_fwd_10bp: HashMap<u64, f32>,
    bg_rev_10bp: HashMap<u64, f32>,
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
            rna_targets: None,
            fwd_10bp: HashMap::new(),
            rev_10bp: HashMap::new(),
            bg_fwd_10bp: HashMap::new(),
            bg_rev_10bp: HashMap::new(),
            width1_signal: 0.0,
            multi_bp_signal: 0.0,
            rolling_fwd: Rolling1bpWindow::new(),
            rolling_rev: Rolling1bpWindow::new(),
            stats_5p: Peak1bpStats::default(),
            stats_3p: Peak1bpStats::default(),
            stats_body: Peak1bpStats::default(),
        }
    }

    /// Construct a bounded-memory nascent accumulator guided by RNA calibration loci.
    ///
    /// Retains full 10-bp resolution inside `rna_summaries` target loci (`+-500 bp`),
    /// plus a bounded `1-in-16` background sample (`<= 250,000` bins/strand) for
    /// `active_uq_norm` and `noise_floor` estimation.
    pub fn new_with_rna_targets(
        sample_name: impl Into<String>,
        is_paired_track: bool,
        rna_summaries: &[RnaCalibSummary],
    ) -> Self {
        Self {
            sample_name: sample_name.into(),
            is_paired_track,
            total_signal: 0.0,
            rna_targets: build_merged_rna_targets(rna_summaries),
            fwd_10bp: HashMap::new(),
            rev_10bp: HashMap::new(),
            bg_fwd_10bp: HashMap::new(),
            bg_rev_10bp: HashMap::new(),
            width1_signal: 0.0,
            multi_bp_signal: 0.0,
            rolling_fwd: Rolling1bpWindow::new(),
            rolling_rev: Rolling1bpWindow::new(),
            stats_5p: Peak1bpStats::default(),
            stats_3p: Peak1bpStats::default(),
            stats_body: Peak1bpStats::default(),
        }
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
        let (map, bg_map) = if is_fwd {
            (&mut self.fwd_10bp, &mut self.bg_fwd_10bp)
        } else {
            (&mut self.rev_10bp, &mut self.bg_rev_10bp)
        };
        let b0 = start / NASC_BIN_BP;
        let b1 = (end - 1) / NASC_BIN_BP;

        if let Some(targets_by_chrom) = &self.rna_targets {
            // Uniform 1-in-16 strided background sample across ALL tiles (independent of rna_targets)
            let first_bg = (b0 + 15) & !15;
            for b in (first_bg..=b1).step_by(16) {
                let key = pack_bin_key(chrom_id, b);
                if bg_map.len() < MAX_BG_SAMPLE_BINS_PER_STRAND || bg_map.contains_key(&key) {
                    let ws = b * NASC_BIN_BP;
                    let we = ws + NASC_BIN_BP;
                    let ov = end.min(we).saturating_sub(start.max(ws));
                    if ov > 0 {
                        *bg_map.entry(key).or_insert(0.0) +=
                            (ov as f32) * weight / (NASC_BIN_BP as f32);
                    }
                } else {
                    break;
                }
            }

            let overlaps_target = targets_by_chrom
                .get(chrom_id)
                .map(|intervals| span_overlaps_targets(intervals, start, end))
                .unwrap_or(false);

            if overlaps_target {
                let intervals = &targets_by_chrom[chrom_id];
                for b in b0..=b1 {
                    let ws = b * NASC_BIN_BP;
                    let we = ws + NASC_BIN_BP;
                    let keep = span_overlaps_targets(intervals, ws, we)
                        || ((b & 15) == 0 && map.len() < MAX_BG_SAMPLE_BINS_PER_STRAND);
                    if keep {
                        let ov = end.min(we).saturating_sub(start.max(ws));
                        if ov > 0 {
                            let key = pack_bin_key(chrom_id, b);
                            *map.entry(key).or_insert(0.0) +=
                                (ov as f32) * weight / (NASC_BIN_BP as f32);
                        }
                    }
                }
            } else if map.len() < MAX_BG_SAMPLE_BINS_PER_STRAND {
                let first = (b0 + 15) & !15;
                for b in (first..=b1).step_by(16) {
                    if map.len() >= MAX_BG_SAMPLE_BINS_PER_STRAND {
                        break;
                    }
                    let ws = b * NASC_BIN_BP;
                    let we = ws + NASC_BIN_BP;
                    let ov = end.min(we).saturating_sub(start.max(ws));
                    if ov > 0 {
                        let key = pack_bin_key(chrom_id, b);
                        *map.entry(key).or_insert(0.0) +=
                            (ov as f32) * weight / (NASC_BIN_BP as f32);
                    }
                }
            }
        } else {
            for b in b0..=b1 {
                let ws = b * NASC_BIN_BP;
                let we = ws + NASC_BIN_BP;
                let ov = end.min(we).saturating_sub(start.max(ws));
                if ov > 0 {
                    let key = pack_bin_key(chrom_id, b);
                    *map.entry(key).or_insert(0.0) += (ov as f32) * weight / (NASC_BIN_BP as f32);
                }
            }
        }
    }

    /// Observe one primary alignment from a nascent BAM/CRAM.
    pub fn observe_read(&mut self, read: &AlignedRead) {
        let w = read.weight();
        let is_fwd = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R2Rev);

        for &(bs, be) in &read.blocks {
            if be <= bs {
                continue;
            }
            self.total_signal += ((be - bs) as f64) * (w as f64);
            self.observe_span_10bp(is_fwd, read.chrom_id, bs, be, w);
        }

        // Update 1-bp rolling window for peak kurtosis & lag-1 autocorrelation
        if self.stats_body.count < MAX_PEAK_SAMPLES && read.end > read.start {
            let (read_5p, read_3p) = match read.raw_orient {
                RawOrient::R1Fwd | RawOrient::R2Fwd => (read.start, read.end - 1),
                RawOrient::R1Rev | RawOrient::R2Rev => (read.end - 1, read.start),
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

        let (plus_10bp_sorted, minus_10bp_sorted) = match polarity {
            NascentPolarity::Sense | NascentPolarity::PairedTrack => (fwd_sorted, rev_sorted),
            NascentPolarity::AntisenseR1 => (rev_sorted, fwd_sorted),
        };

        let (noise_floor, active_uq_norm) = if self.rna_targets.is_some()
            && (!self.bg_fwd_10bp.is_empty() || !self.bg_rev_10bp.is_empty())
        {
            let bg_fwd: Vec<(u64, f32)> =
                std::mem::take(&mut self.bg_fwd_10bp).into_iter().collect();
            let bg_rev: Vec<(u64, f32)> =
                std::mem::take(&mut self.bg_rev_10bp).into_iter().collect();
            let (bg_plus, bg_minus) = match polarity {
                NascentPolarity::Sense | NascentPolarity::PairedTrack => (bg_fwd, bg_rev),
                NascentPolarity::AntisenseR1 => (bg_rev, bg_fwd),
            };
            compute_nascent_depth_stats_with_stride(&bg_plus, &bg_minus, chrom_registry, 16)
        } else {
            compute_nascent_depth_stats_with_stride(
                &plus_10bp_sorted,
                &minus_10bp_sorted,
                chrom_registry,
                1,
            )
        };

        let calibration = NascentCalibration {
            sample_name: self.sample_name,
            polarity,
            resolution,
            noise_floor,
            active_uq_norm,
            total_signal: self.total_signal,
        };

        NascentCalibSummary {
            calibration,
            plus_10bp_sorted,
            minus_10bp_sorted,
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
}
