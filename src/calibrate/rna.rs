use crate::io::fasta::FastaStore;
use crate::types::{
    AlignedRead, ChromRegistry, FastHashMap, JunctionErrorModel, RawOrient, RnaCalibration, Strand,
    StrandMode,
};

const BIN_BP: u32 = 50;
const WIN_1KB_BINS: u32 = 20; // 20 * 50 bp = 1000 bp
const CALIB_TILE_BINS: usize = 40_000; // 2,000,000 bp per active tile buffer

#[derive(Clone, Debug, Default)]
struct CalibJuncStats {
    orient_counts: [f32; 4],
    xs_plus: f32,
    xs_minus: f32,
    read_count: u32,
    max_min_overhang: u16,
    min_overhang_hist: [u32; 16],
    mismatch_sum: f32,
}

/// Canonical multi-exon locus summary discovered in a single RNA sample.
#[derive(Clone, Debug)]
pub struct CalibGeneLocus {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
    pub junc_support: f32,
    pub introns: Vec<(u32, u32)>,
    pub exon_cov: f32,
    pub intron_cov: f32,
}

/// Per-sample Pass-1 summary retained transiently until `compute_sample_affinity` completes.
#[derive(Clone, Debug)]
pub struct RnaCalibSummary {
    pub calibration: RnaCalibration,
    pub top_loci: Vec<CalibGeneLocus>,
    /// Sorted `(bin_key, mean_cov)` at 50-bp resolution for cross-sample affinity queries.
    bin_50bp_sorted: Vec<(u64, f32)>,
}

impl RnaCalibSummary {
    /// Query mean coverage over `[start, end)` on `chrom_id` from the 50-bp bin summary.
    pub fn query_mean_cov(&self, chrom_id: usize, start: u32, end: u32) -> f32 {
        if end <= start {
            return 0.0;
        }
        let b_start = start / BIN_BP;
        let b_end = (end - 1) / BIN_BP;
        let n_bins = (b_end - b_start + 1) as f32;
        let k_lo = pack_bin_key(chrom_id, b_start);
        let k_hi = pack_bin_key(chrom_id, b_end);
        let idx = self.bin_50bp_sorted.partition_point(|&(k, _)| k < k_lo);
        let mut sum = 0.0f32;
        for &(k, v) in &self.bin_50bp_sorted[idx..] {
            if k > k_hi {
                break;
            }
            sum += v;
        }
        sum / n_bins
    }

    /// Release the transient 50-bp coverage vector after cohort affinity computation.
    pub fn clear_dense_bins(&mut self) {
        self.bin_50bp_sorted.clear();
        self.bin_50bp_sorted.shrink_to_fit();
    }
}

/// Single-pass streaming RNA-seq calibration accumulator.
pub struct RnaCalibAccumulator {
    sample_name: String,
    total_reads: u64,
    paired_reads: u64,
    mapped_bp: f64,
    mapped_bp_by_chrom: FastHashMap<usize, u64>,
    insert_hist: Vec<u64>,
    bin_50bp_fwd: FastHashMap<u64, f32>,
    bin_50bp_rev: FastHashMap<u64, f32>,
    cur_tile: Option<(usize, u32)>,
    tile_fwd: Vec<f32>,
    tile_rev: Vec<f32>,
    tile_min_idx: usize,
    tile_max_idx: usize,
    fwd_sorted: Vec<(u64, f32)>,
    rev_sorted: Vec<(u64, f32)>,
    junctions: FastHashMap<(usize, u32, u32), CalibJuncStats>,
}

impl RnaCalibAccumulator {
    pub fn new(sample_name: impl Into<String>) -> Self {
        Self {
            sample_name: sample_name.into(),
            total_reads: 0,
            paired_reads: 0,
            mapped_bp: 0.0,
            mapped_bp_by_chrom: FastHashMap::default(),
            insert_hist: vec![0u64; 2001],
            bin_50bp_fwd: FastHashMap::default(),
            bin_50bp_rev: FastHashMap::default(),
            cur_tile: None,
            tile_fwd: Vec::new(),
            tile_rev: Vec::new(),
            tile_min_idx: CALIB_TILE_BINS,
            tile_max_idx: 0,
            fwd_sorted: Vec::new(),
            rev_sorted: Vec::new(),
            junctions: FastHashMap::default(),
        }
    }

    fn flush_active_tile(&mut self) {
        let Some((chrom_id, tile_id)) = self.cur_tile.take() else {
            return;
        };
        if self.tile_min_idx <= self.tile_max_idx && self.tile_max_idx < CALIB_TILE_BINS {
            let base_bin = tile_id * (CALIB_TILE_BINS as u32);
            let lo = self.tile_min_idx;
            let hi = self.tile_max_idx;
            for idx in lo..=hi {
                let vf = self.tile_fwd[idx];
                if vf != 0.0 {
                    self.fwd_sorted
                        .push((pack_bin_key(chrom_id, base_bin + idx as u32), vf));
                    self.tile_fwd[idx] = 0.0;
                }
                let vr = self.tile_rev[idx];
                if vr != 0.0 {
                    self.rev_sorted
                        .push((pack_bin_key(chrom_id, base_bin + idx as u32), vr));
                    self.tile_rev[idx] = 0.0;
                }
            }
        }
        self.tile_min_idx = CALIB_TILE_BINS;
        self.tile_max_idx = 0;
    }

    /// Observe one primary alignment (`mapq >= 1`) during Pass 1 streaming.
    pub fn observe_read(&mut self, read: &AlignedRead) {
        if read.is_secondary {
            return;
        }
        self.total_reads += 1;
        if read.is_paired {
            self.paired_reads += 1;
        }

        let w = read.weight();
        let w_per_bin = w * (1.0 / BIN_BP as f32);
        let is_fwd = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R2Rev);
        let tile_bins_u32 = CALIB_TILE_BINS as u32;

        // Advance active tile monotonically based on the first non-empty exon block
        if let Some(&(bs, be)) = read.blocks.first() {
            let first_bs = if be > bs {
                Some(bs)
            } else {
                read.blocks
                    .iter()
                    .skip(1)
                    .find(|&&(s, e)| e > s)
                    .map(|&(s, _)| s)
            };
            if let Some(bs0) = first_bs {
                let first_tile = (bs0 / BIN_BP) / tile_bins_u32;
                match self.cur_tile {
                    None => {
                        if self.tile_fwd.is_empty() {
                            self.tile_fwd.resize(CALIB_TILE_BINS, 0.0);
                            self.tile_rev.resize(CALIB_TILE_BINS, 0.0);
                        }
                        self.cur_tile = Some((read.chrom_id, first_tile));
                    }
                    Some((c, t)) if (read.chrom_id, first_tile) > (c, t) => {
                        self.flush_active_tile();
                        self.cur_tile = Some((read.chrom_id, first_tile));
                    }
                    _ => {}
                }
            }
        }

        let active_tile = self.cur_tile;
        let mut aligned_bp: u64 = 0;
        for &(bs, be) in &read.blocks {
            if be <= bs {
                continue;
            }
            aligned_bp += (be - bs) as u64;
            let b0 = bs / BIN_BP;
            let b1 = (be - 1) / BIN_BP;
            if b0 == b1 {
                let contrib = ((be - bs) as f32) * w_per_bin;
                let b_tile = b0 / tile_bins_u32;
                if active_tile == Some((read.chrom_id, b_tile)) {
                    let idx = (b0 % tile_bins_u32) as usize;
                    if is_fwd {
                        self.tile_fwd[idx] += contrib;
                    } else {
                        self.tile_rev[idx] += contrib;
                    }
                    if idx < self.tile_min_idx {
                        self.tile_min_idx = idx;
                    }
                    if idx > self.tile_max_idx {
                        self.tile_max_idx = idx;
                    }
                } else {
                    let key = pack_bin_key(read.chrom_id, b0);
                    let map = if is_fwd {
                        &mut self.bin_50bp_fwd
                    } else {
                        &mut self.bin_50bp_rev
                    };
                    *map.entry(key).or_insert(0.0) += contrib;
                }
                continue;
            }
            for b in b0..=b1 {
                let win_s = b * BIN_BP;
                let win_e = win_s + BIN_BP;
                let ov = be.min(win_e).saturating_sub(bs.max(win_s));
                if ov > 0 {
                    let contrib = (ov as f32) * w / (BIN_BP as f32);
                    let b_tile = b / tile_bins_u32;
                    if active_tile == Some((read.chrom_id, b_tile)) {
                        let idx = (b % tile_bins_u32) as usize;
                        if is_fwd {
                            self.tile_fwd[idx] += contrib;
                        } else {
                            self.tile_rev[idx] += contrib;
                        }
                        if idx < self.tile_min_idx {
                            self.tile_min_idx = idx;
                        }
                        if idx > self.tile_max_idx {
                            self.tile_max_idx = idx;
                        }
                    } else {
                        let key = pack_bin_key(read.chrom_id, b);
                        let map = if is_fwd {
                            &mut self.bin_50bp_fwd
                        } else {
                            &mut self.bin_50bp_rev
                        };
                        *map.entry(key).or_insert(0.0) += contrib;
                    }
                }
            }
        }
        self.mapped_bp += aligned_bp as f64;
        if aligned_bp > 0 {
            *self.mapped_bp_by_chrom.entry(read.chrom_id).or_insert(0) += aligned_bp;
        }

        if read.is_proper_pair && read.introns.is_empty() && read.tlen != 0 {
            let abs_tlen = read.tlen.unsigned_abs();
            if abs_tlen <= 2000 {
                self.insert_hist[abs_tlen as usize] += 1;
            }
        }

        let orient_idx = read.raw_orient.as_index();
        for (i, &(donor, acceptor)) in read.introns.iter().enumerate() {
            let lo = read.left_overhangs.get(i).copied().unwrap_or(0);
            let ro = read.right_overhangs.get(i).copied().unwrap_or(0);
            let min_ov = lo.min(ro);

            let entry = self
                .junctions
                .entry((read.chrom_id, donor, acceptor))
                .or_default();
            entry.orient_counts[orient_idx] += w;
            if let Some(xs) = read.xs_strand {
                match xs {
                    Strand::Plus => entry.xs_plus += w,
                    Strand::Minus => entry.xs_minus += w,
                    Strand::Unstranded => {}
                }
            }
            entry.read_count += 1;
            entry.max_min_overhang = entry.max_min_overhang.max(min_ov);
            if min_ov >= 1 {
                let bucket = (min_ov.min(16) - 1) as usize;
                entry.min_overhang_hist[bucket] += 1;
            }
            entry.mismatch_sum += read.mismatches as f32;
        }
    }

    /// Finalize calibration statistics after streaming all reads (without FASTA motif fallback).
    pub fn finalize(self, chrom_registry: &ChromRegistry) -> RnaCalibSummary {
        self.finalize_with_fasta(chrom_registry, None)
    }

    /// Finalize calibration statistics after streaming all reads, optionally using reference
    /// FASTA canonical splice dinucleotides (`GT-AG`, `GC-AG`, `AT-AC` vs reverse complements)
    /// to orient junctions lacking `XS`/`ts` tags during strand-mode and top-locus inference.
    pub fn finalize_with_fasta(
        mut self,
        chrom_registry: &ChromRegistry,
        fasta: Option<&FastaStore>,
    ) -> RnaCalibSummary {
        if let Some(fa) = fasta {
            fa.bind_registry(chrom_registry);
        }
        let is_paired_end = self.paired_reads > 0
            && (self.paired_reads as f64 / self.total_reads.max(1) as f64) >= 0.05;

        let active_chrom_bp =
            compute_active_chrom_bp(&self.mapped_bp_by_chrom, self.mapped_bp, chrom_registry);
        let sample_depth = if active_chrom_bp > 0.0 && self.mapped_bp > 0.0 {
            Some((self.mapped_bp / active_chrom_bp) as f32)
        } else {
            None
        };

        let (insert_median, insert_mad, insert_p99) = compute_insert_stats(&self.insert_hist);
        let strand_mode = infer_strand_mode(&self.junctions, chrom_registry, fasta);
        let junction_error_model =
            fit_junction_error_model(&self.junctions, chrom_registry, fasta, sample_depth);

        self.flush_active_tile();
        self.tile_fwd = Vec::new();
        self.tile_rev = Vec::new();

        // Fold any rare cross-tile or out-of-order overflow bins into the sorted vectors
        let fwd_sorted = merge_overflow_into_sorted(self.fwd_sorted, self.bin_50bp_fwd);
        let rev_sorted = merge_overflow_into_sorted(self.rev_sorted, self.bin_50bp_rev);
        let bin_50bp_sorted = merge_sorted_bins(&fwd_sorted, &rev_sorted);

        let (mu_bg, alpha_bg) = match strand_mode {
            StrandMode::Unstranded => fit_nb_background(&bin_50bp_sorted, chrom_registry),
            StrandMode::Rf | StrandMode::Fr => {
                let win_fwd = aggregate_1kb_windows(&fwd_sorted);
                let win_rev = aggregate_1kb_windows(&rev_sorted);
                match (win_fwd.is_empty(), win_rev.is_empty()) {
                    (false, false) => {
                        let f = fit_nb_background_from_windows(win_fwd, chrom_registry);
                        let r = fit_nb_background_from_windows(win_rev, chrom_registry);
                        if f.0 <= r.0 {
                            f
                        } else {
                            r
                        }
                    }
                    (false, true) => fit_nb_background_from_windows(win_fwd, chrom_registry),
                    (true, false) => fit_nb_background_from_windows(win_rev, chrom_registry),
                    (true, true) => (0.05, 1.0),
                }
            }
        };
        drop(fwd_sorted);
        drop(rev_sorted);

        let (top_loci, pre_mrna_ratio, norm_factor) = summarize_top_loci(
            &self.junctions,
            &bin_50bp_sorted,
            strand_mode,
            mu_bg,
            chrom_registry,
            fasta,
        );

        let calibration = RnaCalibration {
            sample_name: self.sample_name,
            strand_mode,
            is_paired_end,
            insert_median,
            insert_mad,
            insert_p99,
            mu_bg,
            alpha_bg,
            pre_mrna_ratio,
            junction_error_model,
            norm_factor,
            mapped_bp: self.mapped_bp,
            active_chrom_bp,
        };

        RnaCalibSummary {
            calibration,
            top_loci,
            bin_50bp_sorted,
        }
    }
}

#[inline]
pub(crate) fn pack_bin_key(chrom_id: usize, bin_idx: u32) -> u64 {
    ((chrom_id as u64) << 36) | (bin_idx as u64)
}

#[inline]
pub(crate) fn unpack_bin_key(key: u64) -> (usize, u32) {
    let chrom_id = (key >> 36) as usize;
    let bin_idx = (key & ((1u64 << 36) - 1)) as u32;
    (chrom_id, bin_idx)
}

fn merge_overflow_into_sorted(
    sorted: Vec<(u64, f32)>,
    overflow: FastHashMap<u64, f32>,
) -> Vec<(u64, f32)> {
    if overflow.is_empty() {
        return sorted;
    }
    let mut ov: Vec<(u64, f32)> = overflow.into_iter().collect();
    ov.sort_unstable_by_key(|&(k, _)| k);
    if sorted.is_empty() {
        return ov;
    }
    let mut out = Vec::with_capacity(sorted.len() + ov.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < sorted.len() && j < ov.len() {
        let (ka, va) = sorted[i];
        let (kb, vb) = ov[j];
        if ka < kb {
            out.push((ka, va));
            i += 1;
        } else if kb < ka {
            out.push((kb, vb));
            j += 1;
        } else {
            out.push((ka, va + vb));
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&sorted[i..]);
    out.extend_from_slice(&ov[j..]);
    out
}

fn compute_insert_stats(hist: &[u64]) -> (f32, f32, f32) {
    let total: u64 = hist.iter().sum();
    if total < 10 {
        return (200.0, 50.0, 400.0);
    }
    let median = hist_quantile(hist, total, 0.50) as f32;
    let p99 = hist_quantile(hist, total, 0.99) as f32;

    let mut abs_devs: Vec<(u32, u64)> = Vec::new();
    for (len, &cnt) in hist.iter().enumerate() {
        if cnt > 0 {
            let dev = ((len as f32) - median).abs().round() as u32;
            abs_devs.push((dev, cnt));
        }
    }
    abs_devs.sort_unstable_by_key(|&(d, _)| d);
    let target = total.div_ceil(2);
    let mut cum = 0u64;
    let mut mad = 0.0f32;
    for (dev, cnt) in abs_devs {
        cum += cnt;
        if cum >= target {
            mad = dev as f32;
            break;
        }
    }
    (median.max(1.0), mad.max(1.0), p99.max(median))
}

fn hist_quantile(hist: &[u64], total: u64, q: f64) -> usize {
    let target = ((total as f64) * q).ceil().max(1.0) as u64;
    let mut cum = 0u64;
    for (i, &cnt) in hist.iter().enumerate() {
        cum += cnt;
        if cum >= target {
            return i;
        }
    }
    hist.len().saturating_sub(1)
}

#[inline]
fn fasta_splice_motif_strand(
    fa: &FastaStore,
    chrom_id: usize,
    donor: u32,
    acceptor: u32,
) -> Option<Strand> {
    let d_end = donor.checked_add(2)?;
    let a_start = acceptor.checked_sub(2)?;
    if d_end > a_start {
        return None;
    }
    let left = fa.with_seq(chrom_id, donor, d_end, |b| {
        if b.len() == 2 {
            Some([b[0], b[1]])
        } else {
            None
        }
    })??;
    let right = fa.with_seq(chrom_id, a_start, acceptor, |b| {
        if b.len() == 2 {
            Some([b[0], b[1]])
        } else {
            None
        }
    })??;
    match (&left, &right) {
        (b"GT", b"AG") | (b"GC", b"AG") | (b"AT", b"AC") => Some(Strand::Plus),
        (b"CT", b"AC") | (b"CT", b"GC") | (b"GT", b"AT") => Some(Strand::Minus),
        _ => None,
    }
}

fn infer_strand_mode(
    junctions: &FastHashMap<(usize, u32, u32), CalibJuncStats>,
    chrom_registry: &ChromRegistry,
    fasta: Option<&FastaStore>,
) -> StrandMode {
    let mut rf_agree = 0.0f64;
    let mut fr_agree = 0.0f64;
    let mut total_tagged = 0.0f64;

    // Sort filtered junction keys deterministically (grouped by chrom_id for O(1) contig cache lookups).
    let mut keys: Vec<(usize, u32, u32)> = junctions
        .iter()
        .filter_map(|(&k, st)| (st.read_count >= 5).then_some(k))
        .collect();
    keys.sort_unstable();

    for key in keys {
        let st = &junctions[&key];
        let xs_tot = st.xs_plus + st.xs_minus;
        let xs_strand = if xs_tot >= 3.0 {
            if st.xs_plus >= 0.8 * xs_tot {
                Strand::Plus
            } else if st.xs_minus >= 0.8 * xs_tot {
                Strand::Minus
            } else {
                continue;
            }
        } else if let Some(fa) = fasta {
            let (chrom_id, donor, acceptor) = key;
            let motif_strand = if chrom_registry.name(chrom_id).is_some() {
                fasta_splice_motif_strand(fa, chrom_id, donor, acceptor)
            } else {
                None
            };
            match motif_strand {
                Some(s) => s,
                None => continue,
            }
        } else {
            continue;
        };

        let r1_fwd = st.orient_counts[RawOrient::R1Fwd.as_index()] as f64;
        let r1_rev = st.orient_counts[RawOrient::R1Rev.as_index()] as f64;
        let r2_fwd = st.orient_counts[RawOrient::R2Fwd.as_index()] as f64;
        let r2_rev = st.orient_counts[RawOrient::R2Rev.as_index()] as f64;
        let n = r1_fwd + r1_rev + r2_fwd + r2_rev;
        if n <= 0.0 {
            continue;
        }

        // Mate-orientation concordance check: R1Rev+R2Fwd vs R1Fwd+R2Rev
        let rf_plus = r1_rev + r2_fwd;
        let rf_minus = r1_fwd + r2_rev;
        match xs_strand {
            Strand::Plus => {
                rf_agree += rf_plus;
                fr_agree += rf_minus;
            }
            Strand::Minus => {
                rf_agree += rf_minus;
                fr_agree += rf_plus;
            }
            Strand::Unstranded => {}
        }
        total_tagged += n;
    }

    if total_tagged < 5.0 {
        return StrandMode::Unstranded;
    }

    let llr =
        |k: f64, n: f64| -> f64 { k * (0.9f64 / 0.5f64).ln() + (n - k) * (0.1f64 / 0.5f64).ln() };

    let rf_frac = rf_agree / total_tagged;
    let fr_frac = fr_agree / total_tagged;

    if rf_frac >= 0.85 && llr(rf_agree, total_tagged) > 0.0 {
        StrandMode::Rf
    } else if fr_frac >= 0.85 && llr(fr_agree, total_tagged) > 0.0 {
        StrandMode::Fr
    } else {
        StrandMode::Unstranded
    }
}

fn merge_sorted_bins(a: &[(u64, f32)], b: &[(u64, f32)]) -> Vec<(u64, f32)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push((a[i].0, a[i].1 + b[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
    out
}

fn aggregate_1kb_windows(bin_50bp_sorted: &[(u64, f32)]) -> Vec<f32> {
    let mut win_1kb: Vec<f32> = Vec::new();
    let mut cur_win: Option<(u64, f32)> = None;
    for &(key, cov) in bin_50bp_sorted {
        let (cid, b50) = unpack_bin_key(key);
        let wkey = pack_bin_key(cid, b50 / WIN_1KB_BINS);
        let contrib = cov / (WIN_1KB_BINS as f32);
        match cur_win {
            Some((ck, ref mut sum)) if ck == wkey => *sum += contrib,
            Some((_, sum)) => {
                if sum > 0.0 {
                    win_1kb.push(sum);
                }
                cur_win = Some((wkey, contrib));
            }
            None => cur_win = Some((wkey, contrib)),
        }
    }
    if let Some((_, sum)) = cur_win {
        if sum > 0.0 {
            win_1kb.push(sum);
        }
    }
    win_1kb
}

fn fit_nb_background(bin_50bp_sorted: &[(u64, f32)], chrom_registry: &ChromRegistry) -> (f32, f32) {
    let win_1kb = aggregate_1kb_windows(bin_50bp_sorted);
    fit_nb_background_from_windows(win_1kb, chrom_registry)
}

fn fit_nb_background_from_windows(
    mut win_1kb: Vec<f32>,
    chrom_registry: &ChromRegistry,
) -> (f32, f32) {
    if win_1kb.is_empty() {
        return (0.05, 1.0);
    }

    let total_genome_1kb: u64 = chrom_registry
        .chroms
        .iter()
        .map(|(_, len)| ((*len as u64) / 1000).max(1))
        .sum();
    let n_total = total_genome_1kb.max(win_1kb.len() as u64);
    let n_zero = (n_total - win_1kb.len() as u64) as f64;

    win_1kb.sort_unstable_by(|a, b| a.total_cmp(b));

    // Scale coverage into pseudo-read-unit counts (scale = 10 -> 0.1 cov = 1 unit)
    const SCALE: f64 = 10.0;

    // Initial MoM split: bottom 75% of genome windows = bg, top 25% of non-zero = active
    let bg_cut_idx = (win_1kb.len() / 2).max(1);
    let (mut mu0, mut alpha0) = mom_nb(&win_1kb[..bg_cut_idx], n_zero, SCALE, 0.05, 1.0);
    let (mut mu1, mut alpha1) = mom_nb(
        &win_1kb[bg_cut_idx..],
        0.0,
        SCALE,
        (mu0 * 5.0).max(1.0),
        1.0,
    );
    if mu1 <= mu0 {
        mu1 = (mu0 * 4.0).max(mu0 + 1.0);
    }
    let mut pi0 = ((n_zero + bg_cut_idx as f64) / n_total as f64).clamp(0.1, 0.99);

    // 5-step EM over 2-component Negative Binomial mixture
    for _ in 0..5 {
        let mut w0_sum = 0.0f64;
        let mut w1_sum = 0.0f64;
        let mut y_w0_sum = 0.0f64;
        let mut y_w1_sum = 0.0f64;
        let mut y2_w0_sum = 0.0f64;
        let mut y2_w1_sum = 0.0f64;

        if n_zero > 0.0 {
            let lp0 = pi0.ln() + nb_log_pmf(0.0, mu0, alpha0);
            let lp1 = (1.0 - pi0).ln() + nb_log_pmf(0.0, mu1, alpha1);
            let r0 = softmax2_first(lp0, lp1);
            let r1 = 1.0 - r0;
            w0_sum += n_zero * r0;
            w1_sum += n_zero * r1;
        }

        for &cov in &win_1kb {
            let y = (cov as f64 * SCALE).round().max(0.0);
            let lp0 = pi0.ln() + nb_log_pmf(y, mu0, alpha0);
            let lp1 = (1.0 - pi0).ln() + nb_log_pmf(y, mu1, alpha1);
            let r0 = softmax2_first(lp0, lp1);
            let r1 = 1.0 - r0;
            w0_sum += r0;
            w1_sum += r1;
            y_w0_sum += r0 * y;
            y_w1_sum += r1 * y;
            y2_w0_sum += r0 * y * y;
            y2_w1_sum += r1 * y * y;
        }

        if w0_sum > 1e-6 {
            mu0 = (y_w0_sum / w0_sum).max(1e-3);
            let var0 = (y2_w0_sum / w0_sum - mu0 * mu0).max(0.0);
            alpha0 = ((var0 - mu0) / (mu0 * mu0)).clamp(0.05, 20.0);
        }
        if w1_sum > 1e-6 {
            mu1 = (y_w1_sum / w1_sum).max(mu0 + 0.5);
            let var1 = (y2_w1_sum / w1_sum - mu1 * mu1).max(0.0);
            alpha1 = ((var1 - mu1) / (mu1 * mu1)).clamp(0.05, 20.0);
        }
        pi0 = (w0_sum / n_total as f64).clamp(0.05, 0.99);
    }

    if mu0 > mu1 {
        std::mem::swap(&mut mu0, &mut mu1);
        std::mem::swap(&mut alpha0, &mut alpha1);
    }

    let mu_bg = ((mu0 / SCALE) as f32).clamp(1e-4, 5.0);
    let alpha_bg = (alpha0 as f32).clamp(0.05, 20.0);
    (mu_bg, alpha_bg)
}

fn mom_nb(
    vals: &[f32],
    n_zero: f64,
    scale: f64,
    default_mu: f64,
    default_alpha: f64,
) -> (f64, f64) {
    let n = n_zero + vals.len() as f64;
    if n <= 0.0 || vals.is_empty() {
        return (default_mu, default_alpha);
    }
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    for &v in vals {
        let y = (v as f64) * scale;
        sum += y;
        sum2 += y * y;
    }
    let mu = (sum / n).max(1e-3);
    let var = (sum2 / n - mu * mu).max(0.0);
    let alpha = ((var - mu) / (mu * mu)).clamp(0.05, 20.0);
    (mu, alpha)
}

#[inline]
fn softmax2_first(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    let ea = (a - m).exp();
    let eb = (b - m).exp();
    ea / (ea + eb)
}

#[inline]
fn nb_log_pmf(y: f64, mu: f64, alpha: f64) -> f64 {
    let r = (1.0 / alpha.max(1e-4)).clamp(0.05, 1000.0);
    let p = r / (r + mu.max(1e-6));
    if y <= 0.0 {
        r * p.ln()
    } else {
        lgamma_approx(y + r) - lgamma_approx(r) - lgamma_approx(y + 1.0)
            + r * p.ln()
            + y * (1.0 - p).max(1e-12).ln()
    }
}

#[inline]
fn lgamma_approx(x: f64) -> f64 {
    // Lanczos approximation (g=7, n=9) accurate to ~1e-15 for x > 0
    #[allow(clippy::excessive_precision)]
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        let s = (std::f64::consts::PI * x).sin();
        return std::f64::consts::PI.ln() - s.abs().max(1e-30).ln() - lgamma_approx(1.0 - x);
    }
    let z = x - 1.0;
    let mut a = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        a += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + a.ln()
}

fn compute_active_chrom_bp(
    mapped_bp_by_chrom: &FastHashMap<usize, u64>,
    total_mapped_bp: f64,
    chrom_registry: &ChromRegistry,
) -> f64 {
    if mapped_bp_by_chrom.is_empty() || total_mapped_bp <= 0.0 {
        return 0.0;
    }
    let mut entries: Vec<(usize, u64)> = mapped_bp_by_chrom
        .iter()
        .filter_map(|(&cid, &bp)| (bp > 0).then_some((cid, bp)))
        .collect();
    entries.sort_unstable_by_key(|&(cid, _)| cid);
    let min_bp = (total_mapped_bp * 1e-4).max(1.0);
    let mut sum_bp = 0.0_f64;
    for &(cid, bp) in &entries {
        if (bp as f64) >= min_bp {
            if let Some(len) = chrom_registry.len_of(cid) {
                sum_bp += len as f64;
            }
        }
    }
    if sum_bp > 0.0 {
        return sum_bp;
    }
    for &(cid, _) in &entries {
        if let Some(len) = chrom_registry.len_of(cid) {
            sum_bp += len as f64;
        }
    }
    sum_bp
}

fn fit_junction_error_model(
    junctions: &FastHashMap<(usize, u32, u32), CalibJuncStats>,
    chrom_registry: &ChromRegistry,
    fasta: Option<&FastaStore>,
    sample_depth: Option<f32>,
) -> JunctionErrorModel {
    // At normal/deep sequencing depth (>= 1.5 bp/bp), virtually all true splice junctions have >= 2 reads,
    // so read_count == 1 accurately proxies alignment error rate. At shallow depth (< 1.5 bp/bp),
    // clean canonical 1-read junctions with >= 5 bp overhangs are overwhelmingly true low-depth introns,
    // so downweight their error contribution smoothly with depth while retaining full error weight
    // on non-canonical, short-overhang (<= 4 bp), and multi-mismatch singletons.
    let shallow_singleton_w: f64 = match sample_depth {
        Some(d)
            if d.is_finite() && d < crate::types::CohortCalibration::LOW_DEPTH_REF_BP_PER_BP =>
        {
            ((d as f64) / (crate::types::CohortCalibration::LOW_DEPTH_REF_BP_PER_BP as f64))
                .clamp(0.02, 1.0)
        }
        _ => 1.0,
    };
    let is_shallow = shallow_singleton_w < 1.0;

    let mut total_by_ov = [0u64; 16];
    let mut strict_err_by_ov = [0u64; 16];
    let mut soft_err_by_ov = [0u64; 16];

    let mut err_mm_sum = 0.0f64;
    let mut err_reads = 0.0f64;
    let mut true_mm_sum = 0.0f64;
    let mut true_reads = 0.0f64;

    // Sort keys deterministically when inspecting FASTA/mismatch sums so f64 accumulation is order-invariant.
    let mut keys: Vec<(usize, u32, u32)> = junctions.keys().copied().collect();
    keys.sort_unstable();

    for key in keys {
        let st = &junctions[&key];
        let is_short_ov_err = st.read_count <= 2 && st.max_min_overhang <= 4;
        let is_singleton = st.read_count == 1;
        let is_high_conf = st.read_count >= 5 && st.max_min_overhang >= 8;

        let (is_strict_err, is_soft_err) = if is_short_ov_err {
            (true, false)
        } else if is_singleton {
            if !is_shallow || st.mismatch_sum >= 2.0 {
                (true, false)
            } else if let Some(fa) = fasta {
                let (chrom_id, donor, acceptor) = key;
                let is_canon = chrom_registry.name(chrom_id).is_some()
                    && fasta_splice_motif_strand(fa, chrom_id, donor, acceptor).is_some();
                if is_canon {
                    (false, true)
                } else {
                    (true, false)
                }
            } else if st.max_min_overhang >= 8 {
                (false, true)
            } else {
                (true, false)
            }
        } else if is_shallow && st.read_count == 2 {
            if let Some(fa) = fasta {
                let (chrom_id, donor, acceptor) = key;
                let is_canon = chrom_registry.name(chrom_id).is_some()
                    && fasta_splice_motif_strand(fa, chrom_id, donor, acceptor).is_some();
                (!is_canon, false)
            } else {
                (false, false)
            }
        } else {
            (false, false)
        };

        for (b, &cnt) in st.min_overhang_hist.iter().enumerate() {
            let c = cnt as u64;
            total_by_ov[b] += c;
            if is_strict_err {
                strict_err_by_ov[b] += c;
            } else if is_soft_err {
                soft_err_by_ov[b] += c;
            }
        }
        if is_strict_err {
            err_mm_sum += st.mismatch_sum as f64;
            err_reads += st.read_count as f64;
        } else if is_soft_err {
            err_mm_sum += shallow_singleton_w * (st.mismatch_sum as f64);
            err_reads += shallow_singleton_w * (st.read_count as f64);
        } else if is_high_conf {
            true_mm_sum += st.mismatch_sum as f64;
            true_reads += st.read_count as f64;
        }
    }

    let mut fpr = [0.01f32; 16];
    let total_all: u64 = total_by_ov.iter().sum();
    if total_all > 0 {
        for o in 0..16 {
            let err_o =
                (strict_err_by_ov[o] as f64) + shallow_singleton_w * (soft_err_by_ov[o] as f64);
            let raw = (err_o + 0.5) / ((total_by_ov[o] as f64) + 5.0);
            fpr[o] = (raw as f32).clamp(1e-5, 0.9);
        }
        // Enforce monotonic non-increasing FPR with overhang length
        for o in 1..16 {
            if fpr[o] > fpr[o - 1] {
                fpr[o] = fpr[o - 1];
            }
        }
    } else {
        for (o, slot) in fpr.iter_mut().enumerate() {
            *slot = (0.25 / ((o + 1) as f32)).clamp(1e-5, 0.5);
        }
    }

    let mismatch_odds_slope = if err_reads >= 5.0 && true_reads >= 5.0 {
        let err_rate = err_mm_sum / err_reads;
        let true_rate = true_mm_sum / true_reads;
        ((err_rate + 0.05) / (true_rate + 0.05))
            .ln()
            .clamp(0.1, 3.0) as f32
    } else {
        0.5
    };

    JunctionErrorModel {
        fpr_by_overhang: fpr,
        mismatch_odds_slope,
    }
}

fn summarize_top_loci(
    junctions: &FastHashMap<(usize, u32, u32), CalibJuncStats>,
    bin_50bp_sorted: &[(u64, f32)],
    strand_mode: StrandMode,
    mu_bg: f32,
    chrom_registry: &ChromRegistry,
    fasta: Option<&FastaStore>,
) -> (Vec<CalibGeneLocus>, f32, f32) {
    #[derive(Clone)]
    struct JuncItem {
        chrom_id: usize,
        donor: u32,
        acceptor: u32,
        strand: Strand,
        support: f32,
    }

    let filter_low = junctions.len() > 20;
    let mut items: Vec<JuncItem> = Vec::with_capacity(junctions.len());
    for (&(chrom_id, donor, acceptor), st) in junctions {
        if st.read_count < 2 && filter_low {
            continue;
        }
        let mut strand = infer_junc_strand(st, strand_mode);
        if strand == Strand::Unstranded {
            if let Some(fa) = fasta {
                if chrom_registry.name(chrom_id).is_some() {
                    if let Some(s) = fasta_splice_motif_strand(fa, chrom_id, donor, acceptor) {
                        strand = s;
                    }
                }
            }
        }
        let support = st
            .orient_counts
            .iter()
            .sum::<f32>()
            .max(st.read_count as f32);
        items.push(JuncItem {
            chrom_id,
            donor,
            acceptor,
            strand,
            support,
        });
    }

    items.sort_unstable_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.donor.cmp(&b.donor))
            .then_with(|| a.acceptor.cmp(&b.acceptor))
    });

    // Cluster nearby junctions (exon gap <= 2 kb) on same chrom & strand into canonical multi-exon loci
    let mut loci: Vec<CalibGeneLocus> = Vec::new();
    for j in items {
        if let Some(last) = loci.last_mut() {
            if last.chrom_id == j.chrom_id
                && last.strand == j.strand
                && j.donor <= last.end.saturating_add(1_800)
            {
                last.end = last.end.max(j.acceptor.saturating_add(200));
                last.junc_support += j.support;
                last.introns.push((j.donor, j.acceptor));
                continue;
            }
        }
        loci.push(CalibGeneLocus {
            chrom_id: j.chrom_id,
            start: j.donor.saturating_sub(200),
            end: j.acceptor.saturating_add(200),
            strand: j.strand,
            junc_support: j.support,
            introns: vec![(j.donor, j.acceptor)],
            exon_cov: 0.0,
            intron_cov: 0.0,
        });
    }

    // Rank loci by junction support (deterministic tie-break)
    loci.sort_by(|a, b| {
        b.junc_support
            .total_cmp(&a.junc_support)
            .then_with(|| a.chrom_id.cmp(&b.chrom_id))
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });

    let mut ratios: Vec<f32> = Vec::new();
    let mut active_exonic_bins: Vec<f32> = Vec::new();
    let active_exonic_thresh = (3.0 * mu_bg).max(0.5);

    let n_chroms = chrom_registry.num_chroms();
    let mut chrom_bins: Vec<&[(u64, f32)]> = vec![&[]; n_chroms];
    if !bin_50bp_sorted.is_empty() && n_chroms > 0 {
        let mut start_idx = 0usize;
        for (cid, slot) in chrom_bins.iter_mut().enumerate() {
            let k_next = pack_bin_key(cid + 1, 0);
            let rel_end = bin_50bp_sorted[start_idx..].partition_point(|&(k, _)| k < k_next);
            let end_idx = start_idx + rel_end;
            *slot = &bin_50bp_sorted[start_idx..end_idx];
            start_idx = end_idx;
            if start_idx >= bin_50bp_sorted.len() {
                break;
            }
        }
    }

    let mut flank_exon_vals: Vec<f32> = Vec::with_capacity(64);
    let mut intron_vals: Vec<f32> = Vec::with_capacity(256);

    for (idx, locus) in loci.iter_mut().enumerate() {
        flank_exon_vals.clear();
        intron_vals.clear();
        let chrom_slice = chrom_bins
            .get(locus.chrom_id)
            .copied()
            .unwrap_or(bin_50bp_sorted);

        for &(d, a) in &locus.introns {
            // Flanking exons: [d - 200, d) and [a, a + 200)
            collect_bins_in_range(
                chrom_slice,
                locus.chrom_id,
                d.saturating_sub(200),
                d,
                &mut flank_exon_vals,
            );
            collect_bins_in_range(
                chrom_slice,
                locus.chrom_id,
                a,
                a.saturating_add(200),
                &mut flank_exon_vals,
            );

            // Interior intron (top 500 loci only for pre_mrna_ratio / SampleAffinityMatrix)
            if idx < 500 {
                let ilen = a.saturating_sub(d);
                if ilen >= 100 {
                    collect_bins_in_range(
                        chrom_slice,
                        locus.chrom_id,
                        d + 50,
                        a - 50,
                        &mut intron_vals,
                    );
                } else if ilen >= 50 {
                    collect_bins_in_range(
                        chrom_slice,
                        locus.chrom_id,
                        d + 25,
                        a - 25,
                        &mut intron_vals,
                    );
                }
            }
        }

        if idx < 500 {
            let exon_mean = if flank_exon_vals.is_empty() {
                0.0
            } else {
                flank_exon_vals.iter().sum::<f32>() / (flank_exon_vals.len() as f32)
            };
            let intron_mean = if intron_vals.is_empty() {
                0.0
            } else {
                intron_vals.iter().sum::<f32>() / (intron_vals.len() as f32)
            };

            locus.exon_cov = exon_mean;
            locus.intron_cov = intron_mean;

            if exon_mean >= (2.0 * mu_bg).max(0.5) && !intron_vals.is_empty() {
                ratios.push((intron_mean / exon_mean).clamp(1e-4, 0.95));
            }
        }

        for &v in &flank_exon_vals {
            if v >= active_exonic_thresh {
                active_exonic_bins.push(v);
            }
        }
    }

    loci.truncate(500);

    let pre_mrna_ratio = if ratios.is_empty() {
        0.02
    } else {
        median_f32(&mut ratios).clamp(1e-4, 0.95)
    };

    let norm_factor = if !active_exonic_bins.is_empty() {
        median_f32(&mut active_exonic_bins).max(1.0)
    } else {
        let mut fallback: Vec<f32> = bin_50bp_sorted
            .iter()
            .filter_map(|&(_, v)| if v >= 1.0 { Some(v) } else { None })
            .collect();
        if fallback.is_empty() {
            1.0
        } else {
            median_f32(&mut fallback).max(1.0)
        }
    };

    // Keep top_loci sorted deterministically by genomic coordinates
    loci.sort_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });

    (loci, pre_mrna_ratio, norm_factor)
}

fn infer_junc_strand(st: &CalibJuncStats, mode: StrandMode) -> Strand {
    match mode {
        StrandMode::Rf => {
            let plus = st.orient_counts[RawOrient::R1Rev.as_index()]
                + st.orient_counts[RawOrient::R2Fwd.as_index()];
            let minus = st.orient_counts[RawOrient::R1Fwd.as_index()]
                + st.orient_counts[RawOrient::R2Rev.as_index()];
            if plus > minus {
                Strand::Plus
            } else if minus > plus {
                Strand::Minus
            } else {
                Strand::Unstranded
            }
        }
        StrandMode::Fr => {
            let plus = st.orient_counts[RawOrient::R1Fwd.as_index()]
                + st.orient_counts[RawOrient::R2Rev.as_index()];
            let minus = st.orient_counts[RawOrient::R1Rev.as_index()]
                + st.orient_counts[RawOrient::R2Fwd.as_index()];
            if plus > minus {
                Strand::Plus
            } else if minus > plus {
                Strand::Minus
            } else {
                Strand::Unstranded
            }
        }
        StrandMode::Unstranded => {
            if st.xs_plus > st.xs_minus {
                Strand::Plus
            } else if st.xs_minus > st.xs_plus {
                Strand::Minus
            } else {
                Strand::Unstranded
            }
        }
    }
}

fn collect_bins_in_range(
    bin_50bp_sorted: &[(u64, f32)],
    chrom_id: usize,
    start: u32,
    end: u32,
    out: &mut Vec<f32>,
) {
    if end <= start {
        return;
    }
    let b_start = start / BIN_BP;
    let b_end = (end - 1) / BIN_BP;
    let k_lo = pack_bin_key(chrom_id, b_start);
    let k_hi = pack_bin_key(chrom_id, b_end);
    let idx = bin_50bp_sorted.partition_point(|&(k, _)| k < k_lo);
    let mut cur_bin = b_start;
    for &(k, v) in &bin_50bp_sorted[idx..] {
        if k > k_hi {
            break;
        }
        let (_, b) = unpack_bin_key(k);
        while cur_bin < b {
            out.push(0.0);
            cur_bin += 1;
        }
        out.push(v);
        cur_bin = b + 1;
    }
    while cur_bin <= b_end {
        out.push(0.0);
        cur_bin += 1;
    }
}

#[inline]
pub(crate) fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::CohortCalibration;
    use std::io::Write;
    use tempfile::TempDir;

    fn make_calib_fasta(seq: &[u8]) -> (TempDir, ChromRegistry, FastaStore) {
        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("test.fa");
        let fai_path = dir.path().join("test.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr2").unwrap();
            f.write_all(seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(
                f,
                "chr2\t{}\t6\t{}\t{}",
                seq.len(),
                seq.len(),
                seq.len() + 1
            )
            .unwrap();
        }
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr2", seq.len() as u32);
        let store = FastaStore::open_with_registry(&fa_path, &reg).unwrap();
        (dir, reg, store)
    }

    #[test]
    fn shallow_depth_junction_error_model_does_not_poison_canonical_singletons() {
        let mut seq = vec![b'C'; 40_000];
        let mut junctions: FastHashMap<(usize, u32, u32), CalibJuncStats> = FastHashMap::default();

        // 100 clean canonical (GT-AG) 1-read junctions with long overhang (ov=15)
        for i in 0..100u32 {
            let d = 500 + i * 300;
            let a = d + 150;
            seq[d as usize..(d + 2) as usize].copy_from_slice(b"GT");
            seq[(a - 2) as usize..a as usize].copy_from_slice(b"AG");
            let mut st = CalibJuncStats {
                read_count: 1,
                max_min_overhang: 15,
                ..Default::default()
            };
            st.min_overhang_hist[15] = 1;
            junctions.insert((0, d, a), st);
        }
        // 50 high-confidence canonical junctions (read_count=5, ov=15)
        for i in 0..50u32 {
            let d = 31_000 + i * 150;
            let a = d + 100;
            seq[d as usize..(d + 2) as usize].copy_from_slice(b"GT");
            seq[(a - 2) as usize..a as usize].copy_from_slice(b"AG");
            let mut st = CalibJuncStats {
                read_count: 5,
                max_min_overhang: 15,
                ..Default::default()
            };
            st.min_overhang_hist[15] = 5;
            junctions.insert((0, d, a), st);
        }
        // Non-canonical short-overhang error singletons (CC-CC, ov=0..=2)
        for ov in 0..=2usize {
            for i in 0..5u32 {
                let d = 50 + (ov as u32) * 140 + i * 25;
                let a = d + 15;
                let mut st = CalibJuncStats {
                    read_count: 1,
                    max_min_overhang: ov as u16,
                    ..Default::default()
                };
                st.min_overhang_hist[ov] = 1;
                junctions.insert((0, d, a), st);
            }
        }

        let (_dir, reg, fasta) = make_calib_fasta(&seq);

        // At deep/normal depth (>= 1.50 bp/bp) or None, legacy behavior treats all 1-read as error
        let m_none = fit_junction_error_model(&junctions, &reg, Some(&fasta), None);
        let m_deep = fit_junction_error_model(&junctions, &reg, Some(&fasta), Some(5.0));
        assert_eq!(
            m_none, m_deep,
            "deep depth >= 1.50 must match legacy None bit-for-bit"
        );
        assert!(
            m_deep.fpr_by_overhang[15] >= 0.08,
            "deep model treats 100/350 singletons as putative errors, got {}",
            m_deep.fpr_by_overhang[15]
        );

        // At shallow depth (0.05 bp/bp), canonical singletons must NOT poison long-overhang FPR,
        // while short-overhang non-canonical artifacts keep high FPR!
        let m_shallow = fit_junction_error_model(&junctions, &reg, Some(&fasta), Some(0.05));
        assert!(
            m_shallow.fpr_by_overhang[15] < 0.02
                && m_deep.fpr_by_overhang[15] > 5.0 * m_shallow.fpr_by_overhang[15],
            "shallow long-overhang FPR must remain clean (<0.02 and >5x lower than deep {}), got {}",
            m_deep.fpr_by_overhang[15],
            m_shallow.fpr_by_overhang[15]
        );
        assert!(
            m_shallow.fpr_by_overhang[2] > 0.40,
            "short-overhang non-canonical errors must remain strongly penalized, got {}",
            m_shallow.fpr_by_overhang[2]
        );
    }

    #[test]
    fn cohort_low_depth_helpers_are_zero_at_standard_depth_and_monotonic_shallow() {
        let mut cal = CohortCalibration::default();
        assert_eq!(cal.effective_cohort_depth(), None);
        assert_eq!(cal.low_depth_deficit(), 0.0);
        assert_eq!(cal.low_depth_alpha(), 0.0);

        // Deep sample (d = 2.0 >= 1.50) -> strictly 0.0
        cal.rna.push(RnaCalibration {
            mapped_bp: 200_000_000.0,
            active_chrom_bp: 100_000_000.0,
            ..Default::default()
        });
        assert!((cal.effective_cohort_depth().unwrap() - 2.0).abs() < 1e-6);
        assert_eq!(cal.low_depth_deficit(), 0.0);
        assert_eq!(cal.low_depth_alpha(), 0.0);

        // Shallow 0.5x vs 0.05x -> strictly increasing deficit and alpha
        cal.rna[0].mapped_bp = 50_000_000.0;
        let def_mid = cal.low_depth_deficit();
        let alpha_mid = cal.low_depth_alpha();
        assert!(def_mid > 0.0 && alpha_mid > 0.0 && alpha_mid < 1.0);

        cal.rna[0].mapped_bp = 5_000_000.0;
        let def_low = cal.low_depth_deficit();
        let alpha_low = cal.low_depth_alpha();
        assert!(def_low > def_mid);
        assert!(alpha_low > alpha_mid && alpha_low <= 1.0);
    }
}
