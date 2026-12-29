//! Per-sample streaming long-read calibration, fixed 2 Mb tile sketch builder,
//! deterministic binary+zstd spill codec, and tile merging (PacBio HiFi / Iso-Seq & ONT).

use crate::boundary::priors::FastaPriors;
use crate::graph::filters::splice_dinucleotide_logodds;
use crate::io::fasta::FastaStore;
use crate::sketch::store::SketchStore;
use crate::types::{
    AlignedRead, CohortCalibration, CrossTileBridge, FastHashMap, JunctionStats,
    LongReadCalibration, LongReadChain, LongReadTileSketch, RawJunctionKey, RawOrient, Strand,
    TileGroup, BOUNDARY_BRIDGE_MARGIN, TILE_SIZE,
};
use anyhow::{bail, Result};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::io::{Read, Write};

/// Endpoint clustering tolerance (bp) when collapsing identical long-read intron chains.
pub const LONG_READ_END_CLUSTER_TOL_BP: u32 = 50;

const MIN_POLYA_SOFTCLIP_LEN: u16 = 6;
const EXACT_LEN_HIST_CAP: usize = 4096;
const COARSE_LEN_BIN_BP: usize = 10;
const COARSE_LEN_BINS: usize = 4600; // Covers [4096, 50096) at 10-bp resolution + 1 overflow bin

const LR_MAGIC: [u8; 4] = *b"CFLR";
const LR_VERSION: u16 = 2;
const LR_ZSTD_LEVEL: i32 = 3;
const MAX_CALIB_JUNCS: usize = 100_000;
const CALIB_JITTER_TOL_BP: u32 = 15;

// ---------------------------------------------------------------------------
// Pass-1 Long-Read Self-Calibration Accumulator
// ---------------------------------------------------------------------------

/// Single-pass streaming calibration accumulator for PacBio HiFi / Iso-Seq and ONT long reads.
pub struct LongReadCalibAccumulator {
    sample_name: String,
    read_count: u64,
    spliced_reads: u64,
    polya_reads: u64,
    unstranded_reads: u64,
    total_aligned_bp: u64,
    spliced_aligned_bp: u64,
    total_mismatches: u64,
    total_indel_bp: u64,
    strand_sense_concordant: u64,
    strand_antisense_discordant: u64,
    polya_sense_concordant: u64,
    polya_discordant: u64,
    exact_len_hist: Vec<u64>,
    coarse_len_hist: Vec<u64>,
    overflow_len_cnt: u64,
    sampled_juncs: FastHashMap<(usize, u32, u32), u32>,
    sampled_stranded_juncs: FastHashMap<(usize, u32, u32, Strand), u32>,
}

impl LongReadCalibAccumulator {
    pub fn new(sample_name: impl Into<String>) -> Self {
        Self {
            sample_name: sample_name.into(),
            read_count: 0,
            spliced_reads: 0,
            polya_reads: 0,
            unstranded_reads: 0,
            total_aligned_bp: 0,
            spliced_aligned_bp: 0,
            total_mismatches: 0,
            total_indel_bp: 0,
            strand_sense_concordant: 0,
            strand_antisense_discordant: 0,
            polya_sense_concordant: 0,
            polya_discordant: 0,
            exact_len_hist: vec![0u64; EXACT_LEN_HIST_CAP],
            coarse_len_hist: vec![0u64; COARSE_LEN_BINS],
            overflow_len_cnt: 0,
            sampled_juncs: FastHashMap::default(),
            sampled_stranded_juncs: FastHashMap::default(),
        }
    }

    /// Observe one primary long-read alignment during Pass-1 streaming.
    pub fn observe_read(&mut self, read: &AlignedRead) {
        if read.is_secondary || read.start >= read.end {
            return;
        }
        self.read_count += 1;

        let aligned_len: usize = if read.blocks.is_empty() {
            read.end.saturating_sub(read.start) as usize
        } else {
            read.blocks
                .iter()
                .map(|&(s, e)| e.saturating_sub(s) as usize)
                .sum()
        };

        self.total_aligned_bp = self.total_aligned_bp.saturating_add(aligned_len as u64);
        if !read.introns.is_empty() {
            self.spliced_aligned_bp = self.spliced_aligned_bp.saturating_add(aligned_len as u64);
            self.total_mismatches = self.total_mismatches.saturating_add(read.mismatches as u64);
        }
        self.total_indel_bp = self.total_indel_bp.saturating_add(read.indel_bp as u64);

        if aligned_len < EXACT_LEN_HIST_CAP {
            self.exact_len_hist[aligned_len] += 1;
        } else {
            let bin = (aligned_len - EXACT_LEN_HIST_CAP) / COARSE_LEN_BIN_BP;
            if bin < COARSE_LEN_BINS {
                self.coarse_len_hist[bin] += 1;
            } else {
                self.overflow_len_cnt += 1;
            }
        }

        if !read.introns.is_empty() {
            self.spliced_reads += 1;
            let resolved_strand = resolve_long_read_strand(read, false);
            for &(d, a) in &read.introns {
                if d < a {
                    let key = (read.chrom_id, d, a);
                    if let Some(cnt) = self.sampled_juncs.get_mut(&key) {
                        *cnt = cnt.saturating_add(1);
                    } else if self.sampled_juncs.len() < MAX_CALIB_JUNCS {
                        self.sampled_juncs.insert(key, 1);
                    }
                    if resolved_strand != Strand::Unstranded {
                        let skey = (read.chrom_id, d, a, resolved_strand);
                        if let Some(cnt) = self.sampled_stranded_juncs.get_mut(&skey) {
                            *cnt = cnt.saturating_add(1);
                        } else if self.sampled_stranded_juncs.len() < MAX_CALIB_JUNCS {
                            self.sampled_stranded_juncs.insert(skey, 1);
                        }
                    }
                }
            }
        }

        let has_3p = read.polya_softclip_3p >= MIN_POLYA_SOFTCLIP_LEN;
        let has_5p = read.polya_softclip_5p >= MIN_POLYA_SOFTCLIP_LEN;
        if has_3p || has_5p {
            self.polya_reads += 1;
        }

        let has_xs = read.xs_strand.is_some_and(|s| s != Strand::Unstranded);
        if !has_xs && !has_3p && !has_5p {
            self.unstranded_reads += 1;
        }

        let align_strand = match read.raw_orient {
            RawOrient::R1Fwd | RawOrient::R2Fwd => Strand::Plus,
            RawOrient::R1Rev | RawOrient::R2Rev => Strand::Minus,
        };

        if let Some(xs) = read.xs_strand {
            if xs != Strand::Unstranded {
                if xs == align_strand {
                    self.strand_sense_concordant += 1;
                } else {
                    self.strand_antisense_discordant += 1;
                }
            }
        }

        if has_3p && !has_5p {
            if align_strand == Strand::Plus {
                self.polya_sense_concordant += 1;
            } else {
                self.polya_discordant += 1;
            }
        } else if has_5p && !has_3p {
            if align_strand == Strand::Minus {
                self.polya_sense_concordant += 1;
            } else {
                self.polya_discordant += 1;
            }
        }
    }

    /// Finalize streaming statistics into a deterministic `LongReadCalibration` without FASTA.
    pub fn finalize(self) -> LongReadCalibration {
        self.finalize_with_fasta(None)
    }

    /// Finalize streaming statistics into a deterministic `LongReadCalibration`, measuring
    /// non-canonical and reverse-complement (`CT-AC`) antisense-flip splice fractions when
    /// `-f` FASTA is supplied.
    pub fn finalize_with_fasta(self, fasta: Option<&FastaStore>) -> LongReadCalibration {
        if self.read_count == 0 {
            return LongReadCalibration {
                sample_name: self.sample_name,
                ..Default::default()
            };
        }

        let rc_f = self.read_count as f32;
        let spliced_frac = (self.spliced_reads as f32 / rc_f).clamp(0.0, 1.0);
        let polya_frac = (self.polya_reads as f32 / rc_f).clamp(0.0, 1.0);
        let unstranded_frac = (self.unstranded_reads as f32 / rc_f).clamp(0.0, 1.0);
        let median_read_len = self.compute_median_len();

        let bp_denom = self.total_aligned_bp.max(1) as f64;
        let mean_indel_rate = (self.total_indel_bp as f64 / bp_denom).clamp(0.0, 1.0) as f32;
        let raw_err_rate = if self.spliced_aligned_bp > 0 {
            (self.total_mismatches as f64 / self.spliced_aligned_bp as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let mean_error_rate = raw_err_rate.max(mean_indel_rate);

        // Compute read-weighted non-canonical and reverse-complement (CT-AC / CT-GC / GT-AT)
        // splice junction fractions when FASTA is supplied. Sort by (chrom, donor, acceptor) and
        // cap at <= 4,000 uniformly strided junctions so Pass-1 stays deterministic and < 10 ms.
        const MAX_CALIB_FASTA_JUNCS: usize = 4_000;
        let (noncanon_junc_frac, antisense_flip_junc_frac) = if let Some(fa) = fasta {
            let mut sj: Vec<(usize, u32, u32, Strand, u32)> = self
                .sampled_stranded_juncs
                .into_iter()
                .filter_map(|((c, d, a, st), cnt)| {
                    if st != Strand::Unstranded && a >= d.saturating_add(4) && cnt > 0 {
                        Some((c, d, a, st, cnt))
                    } else {
                        None
                    }
                })
                .collect();
            sj.sort_unstable_by_key(|&(c, d, a, st, _)| (c, d, a, st));
            let step = (sj.len() / MAX_CALIB_FASTA_JUNCS).max(1);
            let mut tot_obs: u64 = 0;
            let mut nc_obs: u64 = 0;
            let mut rc_obs: u64 = 0;
            for &(c, d, a, st, cnt) in sj.iter().step_by(step) {
                let fwd_lo = splice_dinucleotide_logodds(Some(fa), c, d, a, st);
                if fwd_lo == 0.0 {
                    // Unmapped contig / N bases — skip neutral dinucleotides.
                    continue;
                }
                let cnt_u64 = cnt as u64;
                tot_obs = tot_obs.saturating_add(cnt_u64);
                if fwd_lo < 0.5 {
                    nc_obs = nc_obs.saturating_add(cnt_u64);
                    let rev_lo = splice_dinucleotide_logodds(Some(fa), c, d, a, st.flip());
                    if rev_lo >= 0.5 {
                        rc_obs = rc_obs.saturating_add(cnt_u64);
                    }
                }
            }
            if tot_obs >= 20 {
                (
                    (nc_obs as f64 / tot_obs as f64).clamp(0.0, 1.0) as f32,
                    (rc_obs as f64 / tot_obs as f64).clamp(0.0, 1.0) as f32,
                )
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        // Compute deterministic junction singleton & ±15 bp jitter rates on sampled junctions.
        let (junc_singleton_frac, junc_jitter_frac) = if self.sampled_juncs.is_empty() {
            (0.0, 0.0)
        } else {
            let mut jlist: Vec<(usize, u32, u32, u32)> = self
                .sampled_juncs
                .into_iter()
                .map(|((c, d, a), cnt)| (c, d, a, cnt))
                .collect();
            jlist.sort_unstable_by_key(|&(c, d, a, _)| (c, d, a));
            let n_j = jlist.len();
            let mut n_sing = 0usize;
            let mut n_jitter = 0usize;
            for i in 0..n_j {
                let (c, d, a, cnt) = jlist[i];
                if cnt <= 1 {
                    n_sing += 1;
                }
                let mut found_higher = false;
                let mut j = i;
                while j > 0 {
                    j -= 1;
                    let (oc, od, oa, ocnt) = jlist[j];
                    if oc != c || d.saturating_sub(od) > CALIB_JITTER_TOL_BP {
                        break;
                    }
                    if a.abs_diff(oa) <= CALIB_JITTER_TOL_BP && ocnt > cnt {
                        found_higher = true;
                        break;
                    }
                }
                if !found_higher {
                    let mut j = i + 1;
                    while j < n_j {
                        let (oc, od, oa, ocnt) = jlist[j];
                        if oc != c || od.saturating_sub(d) > CALIB_JITTER_TOL_BP {
                            break;
                        }
                        if a.abs_diff(oa) <= CALIB_JITTER_TOL_BP && ocnt > cnt {
                            found_higher = true;
                            break;
                        }
                        j += 1;
                    }
                }
                if found_higher {
                    n_jitter += 1;
                }
            }
            (
                (n_sing as f32 / n_j as f32).clamp(0.0, 1.0),
                (n_jitter as f32 / n_j as f32).clamp(0.0, 1.0),
            )
        };

        let xs_total = self.strand_sense_concordant + self.strand_antisense_discordant;
        let pa_total = self.polya_sense_concordant + self.polya_discordant;
        let is_direct_rna = if xs_total >= 10 {
            (self.strand_sense_concordant as f32 / xs_total as f32) >= 0.90
        } else if pa_total >= 10 {
            (self.polya_sense_concordant as f32 / pa_total as f32) >= 0.90
        } else if xs_total + pa_total >= 4 {
            ((self.strand_sense_concordant + self.polya_sense_concordant) as f32
                / (xs_total + pa_total) as f32)
                >= 0.90
        } else {
            false
        };

        LongReadCalibration {
            sample_name: self.sample_name,
            read_count: self.read_count,
            median_read_len,
            spliced_frac,
            polya_frac,
            is_direct_rna,
            mean_error_rate,
            mean_indel_rate,
            unstranded_frac,
            junc_singleton_frac,
            junc_jitter_frac,
            noncanon_junc_frac,
            antisense_flip_junc_frac,
        }
    }

    fn compute_median_len(&self) -> f32 {
        let target = self.read_count.div_ceil(2);
        let mut acc: u64 = 0;
        for (len, &cnt) in self.exact_len_hist.iter().enumerate() {
            acc += cnt;
            if acc >= target {
                return len as f32;
            }
        }
        for (bin, &cnt) in self.coarse_len_hist.iter().enumerate() {
            acc += cnt;
            if acc >= target {
                return (EXACT_LEN_HIST_CAP + bin * COARSE_LEN_BIN_BP + COARSE_LEN_BIN_BP / 2)
                    as f32;
            }
        }
        (EXACT_LEN_HIST_CAP + COARSE_LEN_BINS * COARSE_LEN_BIN_BP) as f32
    }
}

// ---------------------------------------------------------------------------
// Streaming Fixed 2 Mb Long-Read Tile Builder
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RawChainObs {
    start: u32,
    end: u32,
    weight: f32,
    polya_weight: f32,
}

type ChainIntronKey = (Strand, SmallVec<[(u32, u32); 6]>);

#[derive(Default)]
struct LongReadTileAccum {
    /// Raw chain observations grouped by `(strand, introns)` for deterministic endpoint clustering.
    chains_by_introns: FastHashMap<ChainIntronKey, Vec<RawChainObs>>,
    junctions: FastHashMap<RawJunctionKey, JunctionStats>,
    tss_ends: Vec<(u32, Strand, f32)>,
    tes_ends: Vec<(u32, Strand, f32)>,
    polya_tes_ends: Vec<(u32, Strand, f32)>,
}

/// Per-sample streaming fixed 2 Mb tile builder for long-read alignments (PacBio / ONT).
pub struct LongReadTileBuilder {
    sample_idx: usize,
    assume_direct_rna: bool,
    cur_key: Option<(usize, u32)>,
    cur_tile: LongReadTileAccum,
    tiles: BTreeMap<(usize, u32), LongReadTileAccum>,
    bridges: BTreeMap<(usize, u32), CrossTileBridge>,
    last_pos: Option<(usize, u32)>,
}

impl LongReadTileBuilder {
    pub fn new(sample_idx: usize) -> Self {
        Self {
            sample_idx,
            assume_direct_rna: false,
            cur_key: None,
            cur_tile: LongReadTileAccum::default(),
            tiles: BTreeMap::new(),
            bridges: BTreeMap::new(),
            last_pos: None,
        }
    }

    #[inline]
    fn tile_mut(&mut self, chrom_id: usize, tile_idx: u32) -> &mut LongReadTileAccum {
        if self.cur_key == Some((chrom_id, tile_idx)) {
            return &mut self.cur_tile;
        }
        self.tile_mut_slow(chrom_id, tile_idx)
    }

    #[cold]
    fn tile_mut_slow(&mut self, chrom_id: usize, tile_idx: u32) -> &mut LongReadTileAccum {
        if let Some(old_k) = self.cur_key.take() {
            let prev = std::mem::take(&mut self.cur_tile);
            self.tiles.insert(old_k, prev);
        }
        if let Some(existing) = self.tiles.remove(&(chrom_id, tile_idx)) {
            self.cur_tile = existing;
        }
        self.cur_key = Some((chrom_id, tile_idx));
        &mut self.cur_tile
    }

    #[inline]
    fn flush_cur_tile(&mut self) {
        if let Some(old_k) = self.cur_key.take() {
            let prev = std::mem::take(&mut self.cur_tile);
            self.tiles.insert(old_k, prev);
        }
    }

    /// Enable direct-RNA / sense-oriented strand fallback on unspliced reads lacking `ts`/`XS`.
    pub fn with_direct_rna(mut self, is_direct_rna: bool) -> Self {
        self.assume_direct_rna = is_direct_rna;
        self
    }

    #[inline]
    pub fn sample_idx(&self) -> usize {
        self.sample_idx
    }

    /// Streams a coordinate-sorted long read and automatically flushes completed tiles into `store`.
    pub fn ingest_read_streaming(
        &mut self,
        read: &AlignedRead,
        store: &mut SketchStore,
    ) -> Result<()> {
        let tile_idx = read.start / TILE_SIZE;
        if let Some((prev_c, prev_t)) = self.last_pos {
            if (read.chrom_id, tile_idx) > (prev_c, prev_t) {
                self.flush_before(read.chrom_id, tile_idx, store)?;
            }
        }
        self.ingest_read(read);
        Ok(())
    }

    /// Ingests one long-read `AlignedRead` into its tile sketch and records cross-tile bridges.
    pub fn ingest_read(&mut self, read: &AlignedRead) {
        if read.is_secondary || read.start >= read.end {
            return;
        }
        let w = read.weight();
        if w <= 0.0 || !w.is_finite() {
            return;
        }

        let chrom_id = read.chrom_id;
        let t_left = read.start / TILE_SIZE;
        let right_base = read.end - 1;
        let t_right = right_base / TILE_SIZE;
        self.last_pos = Some((chrom_id, t_left));

        let strand = resolve_long_read_strand(read, self.assume_direct_rna);
        let has_polya = match strand {
            Strand::Plus => read.polya_softclip_3p >= MIN_POLYA_SOFTCLIP_LEN,
            Strand::Minus => read.polya_softclip_5p >= MIN_POLYA_SOFTCLIP_LEN,
            Strand::Unstranded => {
                read.polya_softclip_3p >= MIN_POLYA_SOFTCLIP_LEN
                    || read.polya_softclip_5p >= MIN_POLYA_SOFTCLIP_LEN
            }
        };
        let polya_weight = if has_polya { w } else { 0.0 };

        // Record cross-tile coverage bridges whenever a long transcript crosses or touches a 2 Mb boundary.
        if t_left > 0 {
            let b_left = t_left * TILE_SIZE;
            if read.start <= b_left.saturating_add(BOUNDARY_BRIDGE_MARGIN) {
                self.record_bridge(chrom_id, b_left, false, true);
            }
        }
        for t in (t_left + 1)..=t_right {
            self.record_bridge(chrom_id, t * TILE_SIZE, false, true);
        }
        let b_next = t_right.saturating_add(1).saturating_mul(TILE_SIZE);
        if read.end.saturating_add(BOUNDARY_BRIDGE_MARGIN) >= b_next {
            self.record_bridge(chrom_id, b_next, false, true);
        }

        // Collect clean sorted introns and record per-junction statistics + spanning-intron bridges.
        let orient_idx = read.raw_orient.as_index();
        let mut introns: SmallVec<[(u32, u32); 6]> = SmallVec::with_capacity(read.introns.len());
        let xs_for_key = if strand == Strand::Unstranded {
            read.xs_strand
        } else {
            Some(strand)
        };

        for (i, &(donor, acceptor)) in read.introns.iter().enumerate() {
            if donor >= acceptor {
                continue;
            }
            introns.push((donor, acceptor));

            let key = RawJunctionKey {
                donor,
                acceptor,
                xs_strand: xs_for_key,
            };
            let t_donor = donor / TILE_SIZE;
            let t_acc = acceptor / TILE_SIZE;

            let lo = read.left_overhangs.get(i).copied().unwrap_or(0);
            let ro = read.right_overhangs.get(i).copied().unwrap_or(0);
            let ovh_bin = overhang_bucket(lo.min(ro));

            let tile_acc = self.tile_mut(chrom_id, t_donor);
            let stats = tile_acc.junctions.entry(key).or_default();
            if read.nh <= 1 {
                stats.unique_cnt += w;
            } else {
                stats.multi_wt += w;
            }
            stats.orient_counts[orient_idx] += w;
            stats.max_left_overhang = stats.max_left_overhang.max(lo);
            stats.max_right_overhang = stats.max_right_overhang.max(ro);
            stats.overhang_hist[ovh_bin] = stats.overhang_hist[ovh_bin].saturating_add(1);
            stats.mismatch_sum += (read.mismatches as f32) * w;
            stats.read_count = stats.read_count.saturating_add(1);

            for t in (t_donor + 1)..=t_acc {
                self.record_bridge(chrom_id, t * TILE_SIZE, true, false);
            }
        }

        // Record biological 5' TSS and 3' TES endpoints into their own tiles.
        let (tss_pos, tes_pos) = match strand {
            Strand::Minus => (right_base, read.start),
            Strand::Plus | Strand::Unstranded => (read.start, right_base),
        };
        let t_tss = tss_pos / TILE_SIZE;
        let t_tes = tes_pos / TILE_SIZE;
        let tss_vec = &mut self.tile_mut(chrom_id, t_tss).tss_ends;
        if let Some(last) = tss_vec.last_mut() {
            if last.0 == tss_pos && last.1 == strand {
                last.2 += w;
            } else {
                tss_vec.push((tss_pos, strand, w));
            }
        } else {
            tss_vec.push((tss_pos, strand, w));
        }
        let tes_vec = &mut self.tile_mut(chrom_id, t_tes).tes_ends;
        if let Some(last) = tes_vec.last_mut() {
            if last.0 == tes_pos && last.1 == strand {
                last.2 += w;
            } else {
                tes_vec.push((tes_pos, strand, w));
            }
        } else {
            tes_vec.push((tes_pos, strand, w));
        }
        if has_polya && strand != Strand::Unstranded {
            let p_vec = &mut self.tile_mut(chrom_id, t_tes).polya_tes_ends;
            if let Some(last) = p_vec.last_mut() {
                if last.0 == tes_pos && last.1 == strand {
                    last.2 += w;
                } else {
                    p_vec.push((tes_pos, strand, w));
                }
            } else {
                p_vec.push((tes_pos, strand, w));
            }
        }

        // Anchor the full chain in its leftmost tile (`t_left`); bridges guarantee cross-tile
        // chains are materialized together inside one TileGroup.
        self.tile_mut(chrom_id, t_left)
            .chains_by_introns
            .entry((strand, introns))
            .or_default()
            .push(RawChainObs {
                start: read.start,
                end: read.end,
                weight: w,
                polya_weight,
            });
    }

    #[inline]
    fn record_bridge(
        &mut self,
        chrom_id: usize,
        boundary_pos: u32,
        has_spanning_junction: bool,
        has_boundary_cov: bool,
    ) {
        if boundary_pos == 0 {
            return;
        }
        let entry = self
            .bridges
            .entry((chrom_id, boundary_pos))
            .or_insert(CrossTileBridge {
                chrom_id,
                boundary_pos,
                has_spanning_junction: false,
                has_boundary_cov: false,
            });
        entry.has_spanning_junction |= has_spanning_junction;
        entry.has_boundary_cov |= has_boundary_cov;
    }

    /// Finalizes and flushes all long-read tiles strictly preceding `(chrom_id, tile_idx)` into `store`.
    pub fn flush_before(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        store: &mut SketchStore,
    ) -> Result<()> {
        self.flush_before_concurrent(chrom_id, tile_idx, store)
    }

    /// Thread-safe concurrent variant of `flush_before` using `&SketchStore`.
    pub fn flush_before_concurrent(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        store: &SketchStore,
    ) -> Result<()> {
        if self.cur_key.is_some_and(|k| k < (chrom_id, tile_idx)) {
            self.flush_cur_tile();
        }
        let keys_to_flush: Vec<(usize, u32)> = self
            .tiles
            .keys()
            .copied()
            .take_while(|&k| k < (chrom_id, tile_idx))
            .collect();

        for (c, t) in keys_to_flush {
            if let Some(accum) = self.tiles.remove(&(c, t)) {
                let sketch = finalize_long_read_tile(accum);
                store.insert_long_read_sample_tile_concurrent(c, t, self.sample_idx, sketch)?;
            }
        }

        let cutoff_pos = tile_idx.saturating_mul(TILE_SIZE);
        let bridge_cutoff = (chrom_id, cutoff_pos);
        let bridge_keys: Vec<(usize, u32)> = self
            .bridges
            .keys()
            .copied()
            .take_while(|&k| k < bridge_cutoff)
            .collect();
        for k in bridge_keys {
            if let Some(b) = self.bridges.remove(&k) {
                store.insert_bridge_concurrent(b);
            }
        }

        Ok(())
    }

    /// Finalizes all remaining long-read tiles and cross-tile bridges into `store`.
    pub fn finish_into_store(self, store: &mut SketchStore) -> Result<()> {
        self.finish_into_store_concurrent(store)
    }

    /// Thread-safe concurrent variant of `finish_into_store` using `&SketchStore`.
    pub fn finish_into_store_concurrent(mut self, store: &SketchStore) -> Result<()> {
        self.flush_cur_tile();
        let tiles = std::mem::take(&mut self.tiles);
        for ((c, t), accum) in tiles {
            let sketch = finalize_long_read_tile(accum);
            store.insert_long_read_sample_tile_concurrent(c, t, self.sample_idx, sketch)?;
        }

        let bridges = std::mem::take(&mut self.bridges);
        for (_, b) in bridges {
            store.insert_bridge_concurrent(b);
        }

        Ok(())
    }

    /// Standalone finalization returning `(chrom_id, tile_idx, LongReadTileSketch)` and bridges.
    pub fn finish(mut self) -> (Vec<(usize, u32, LongReadTileSketch)>, Vec<CrossTileBridge>) {
        self.flush_cur_tile();
        let tiles = std::mem::take(&mut self.tiles);
        let out_tiles = tiles
            .into_iter()
            .map(|((c, t), acc)| (c, t, finalize_long_read_tile(acc)))
            .collect();
        let out_bridges = self.bridges.into_values().collect();
        (out_tiles, out_bridges)
    }
}

#[inline]
fn resolve_long_read_strand(read: &AlignedRead, assume_direct_rna: bool) -> Strand {
    if let Some(xs) = read.xs_strand {
        if xs != Strand::Unstranded {
            return xs;
        }
    }
    let has_3p = read.polya_softclip_3p >= MIN_POLYA_SOFTCLIP_LEN;
    let has_5p = read.polya_softclip_5p >= MIN_POLYA_SOFTCLIP_LEN;
    if has_3p && !has_5p {
        return Strand::Plus;
    }
    if has_5p && !has_3p {
        return Strand::Minus;
    }
    if assume_direct_rna {
        return match read.raw_orient {
            RawOrient::R1Fwd | RawOrient::R2Fwd => Strand::Plus,
            RawOrient::R1Rev | RawOrient::R2Rev => Strand::Minus,
        };
    }
    Strand::Unstranded
}

#[inline]
fn overhang_bucket(min_overhang: u16) -> usize {
    match min_overhang {
        0..=1 => 0,
        2..=3 => 1,
        4..=5 => 2,
        6..=7 => 3,
        8..=11 => 4,
        12..=15 => 5,
        16..=23 => 6,
        _ => 7,
    }
}

struct ChainCluster {
    anchor_start: u32,
    anchor_end: u32,
    start_wsum: f64,
    end_wsum: f64,
    support: f64,
    polya_support: f64,
}

fn finalize_long_read_tile(accum: LongReadTileAccum) -> LongReadTileSketch {
    let mut chains: Vec<LongReadChain> = Vec::new();
    for ((strand, introns), mut obs_list) in accum.chains_by_introns {
        // Deterministic sort before endpoint clustering so input tie order never changes output.
        obs_list.sort_unstable_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then_with(|| a.end.cmp(&b.end))
                .then_with(|| a.weight.total_cmp(&b.weight))
                .then_with(|| a.polya_weight.total_cmp(&b.polya_weight))
        });

        let mut clusters: Vec<ChainCluster> = Vec::new();
        for obs in obs_list {
            let mut best_idx: Option<usize> = None;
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
            let w = obs.weight as f64;
            let pw = obs.polya_weight as f64;
            if let Some(idx) = best_idx {
                let cl = &mut clusters[idx];
                cl.start_wsum += (obs.start as f64) * w;
                cl.end_wsum += (obs.end as f64) * w;
                cl.support += w;
                cl.polya_support += pw;
                cl.anchor_start = (cl.start_wsum / cl.support).round() as u32;
                cl.anchor_end = (cl.end_wsum / cl.support).round() as u32;
            } else {
                clusters.push(ChainCluster {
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
            if let Some(&(first_d, _)) = introns.first() {
                if s >= first_d {
                    s = first_d.saturating_sub(1);
                }
            }
            if let Some(&(_, last_a)) = introns.last() {
                if e <= last_a {
                    e = last_a.saturating_add(1);
                }
            }
            if s < e {
                chains.push(LongReadChain {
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

    sort_long_read_chains(&mut chains);
    shrink_if_oversized(&mut chains);

    let mut junctions: Vec<(RawJunctionKey, JunctionStats)> = accum.junctions.into_iter().collect();
    junctions.sort_unstable_by_key(|a| a.0);
    shrink_if_oversized(&mut junctions);

    let mut tss_ends = aggregate_strand_ends(accum.tss_ends);
    shrink_if_oversized(&mut tss_ends);
    let mut tes_ends = aggregate_strand_ends(accum.tes_ends);
    shrink_if_oversized(&mut tes_ends);
    let mut polya_tes_ends = aggregate_strand_ends(accum.polya_tes_ends);
    shrink_if_oversized(&mut polya_tes_ends);

    LongReadTileSketch {
        chains,
        junctions,
        tss_ends,
        tes_ends,
        polya_tes_ends,
    }
}

#[inline]
fn shrink_if_oversized<T>(v: &mut Vec<T>) {
    if v.capacity() > v.len().saturating_mul(2).saturating_add(64) {
        v.shrink_to_fit();
    }
}

pub(crate) fn sort_long_read_chains(chains: &mut [LongReadChain]) {
    chains.sort_unstable_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.introns.as_slice().cmp(b.introns.as_slice()))
            .then_with(|| a.support.total_cmp(&b.support))
    });
}

fn aggregate_strand_ends(mut raw: Vec<(u32, Strand, f32)>) -> Vec<(u32, Strand, f32)> {
    if raw.is_empty() {
        return raw;
    }
    if !raw.is_sorted_by_key(|a| (a.0, a.1)) {
        raw.sort_unstable_by_key(|a| (a.0, a.1));
    }
    let mut write = 0usize;
    for read in 0..raw.len() {
        let (pos, strand, cnt) = raw[read];
        if cnt <= 0.0 || !cnt.is_finite() {
            continue;
        }
        if write > 0 && raw[write - 1].0 == pos && raw[write - 1].1 == strand {
            raw[write - 1].2 += cnt;
        } else {
            raw[write] = (pos, strand, cnt);
            write += 1;
        }
    }
    raw.truncate(write);
    raw
}

/// Returns true iff a `LongReadTileSketch` has no chains, junctions, or endpoints.
pub fn is_long_read_tile_empty(tile: &LongReadTileSketch) -> bool {
    tile.chains.is_empty()
        && tile.junctions.is_empty()
        && tile.tss_ends.is_empty()
        && tile.tes_ends.is_empty()
        && tile.polya_tes_ends.is_empty()
}

/// Deterministically merges `src` into `dst` (used when merging across tiles in a `TileGroup`
/// or updating an existing tile in `SketchStore`).
pub fn merge_two_long_read_tiles(dst: &mut LongReadTileSketch, src: &LongReadTileSketch) {
    if !src.chains.is_empty() {
        dst.chains.extend(src.chains.iter().cloned());
        sort_long_read_chains(&mut dst.chains);
        // Coalesce chains with identical `(start, end, strand, introns)`.
        let mut coalesced: Vec<LongReadChain> = Vec::with_capacity(dst.chains.len());
        for c in dst.chains.drain(..) {
            if let Some(last) = coalesced.last_mut() {
                if last.start == c.start
                    && last.end == c.end
                    && last.strand == c.strand
                    && last.introns == c.introns
                {
                    let total = last.support + c.support;
                    if total > 0.0 {
                        last.five_prime_complete = (last.five_prime_complete * last.support
                            + c.five_prime_complete * c.support)
                            / total;
                    }
                    last.support = total;
                    last.polya_support += c.polya_support;
                    last.is_internal_priming_suspect &= c.is_internal_priming_suspect;
                    continue;
                }
            }
            coalesced.push(c);
        }
        dst.chains = coalesced;
    }

    if !src.junctions.is_empty() {
        if dst.junctions.is_empty() {
            dst.junctions = src.junctions.clone();
        } else {
            let old_dst = std::mem::take(&mut dst.junctions);
            let mut merged = Vec::with_capacity(old_dst.len() + src.junctions.len());
            let mut i = 0usize;
            let mut j = 0usize;
            let b = &src.junctions;
            while i < old_dst.len() && j < b.len() {
                match old_dst[i].0.cmp(&b[j].0) {
                    std::cmp::Ordering::Less => {
                        merged.push(old_dst[i].clone());
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        merged.push(b[j].clone());
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        let mut st = old_dst[i].1.clone();
                        st.merge(&b[j].1);
                        merged.push((old_dst[i].0, st));
                        i += 1;
                        j += 1;
                    }
                }
            }
            if i < old_dst.len() {
                merged.extend_from_slice(&old_dst[i..]);
            }
            if j < b.len() {
                merged.extend_from_slice(&b[j..]);
            }
            dst.junctions = merged;
        }
    }

    if !src.tss_ends.is_empty() {
        merge_sorted_strand_ends(&mut dst.tss_ends, &src.tss_ends);
    }

    if !src.tes_ends.is_empty() {
        merge_sorted_strand_ends(&mut dst.tes_ends, &src.tes_ends);
    }

    if !src.polya_tes_ends.is_empty() {
        merge_sorted_strand_ends(&mut dst.polya_tes_ends, &src.polya_tes_ends);
    }
}

fn merge_sorted_strand_ends(dst: &mut Vec<(u32, Strand, f32)>, src: &[(u32, Strand, f32)]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    if dst.last().map(|x| (x.0, x.1)) < src.first().map(|x| (x.0, x.1)) {
        dst.extend_from_slice(src);
        return;
    }
    let old = std::mem::take(dst);
    let mut out = Vec::with_capacity(old.len() + src.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < old.len() && j < src.len() {
        match (old[i].0, old[i].1).cmp(&(src[j].0, src[j].1)) {
            std::cmp::Ordering::Less => {
                out.push(old[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(src[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                let sum = old[i].2 + src[j].2;
                if sum > 0.0 && sum.is_finite() {
                    out.push((old[i].0, old[i].1, sum));
                }
                i += 1;
                j += 1;
            }
        }
    }
    if i < old.len() {
        out.extend_from_slice(&old[i..]);
    }
    if j < src.len() {
        out.extend_from_slice(&src[j..]);
    }
    *dst = out;
}

// ---------------------------------------------------------------------------
// Deterministic Binary + Zstd Spill Codec & Memory Estimator
// ---------------------------------------------------------------------------

#[inline]
fn push_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

#[inline]
fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct LrSliceCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> LrSliceCursor<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos + n;
        if end > self.buf.len() {
            bail!("unexpected EOF in long-read tile sketch");
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

fn encode_strand(s: Strand) -> u8 {
    match s {
        Strand::Plus => 1,
        Strand::Minus => 2,
        Strand::Unstranded => 3,
    }
}

fn decode_strand(v: u8) -> Result<Strand> {
    match v {
        1 => Ok(Strand::Plus),
        2 => Ok(Strand::Minus),
        3 => Ok(Strand::Unstranded),
        _ => bail!("invalid encoded Strand tag: {v}"),
    }
}

fn encode_opt_strand(s: Option<Strand>) -> u8 {
    match s {
        None => 0,
        Some(st) => encode_strand(st),
    }
}

fn decode_opt_strand(v: u8) -> Result<Option<Strand>> {
    match v {
        0 => Ok(None),
        other => Ok(Some(decode_strand(other)?)),
    }
}

/// Deterministically encode a `LongReadTileSketch` into a zstd-compressed `Vec<u8>`.
pub fn encode_long_read_tile_zst_vec(tile: &LongReadTileSketch) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(estimate_long_read_tile_bytes(tile) + 64);
    raw.extend_from_slice(&LR_MAGIC);
    push_u16(&mut raw, LR_VERSION);

    push_u32(&mut raw, tile.chains.len() as u32);
    for c in &tile.chains {
        push_u32(&mut raw, c.start);
        push_u32(&mut raw, c.end);
        push_u8(&mut raw, encode_strand(c.strand));
        push_u32(&mut raw, c.introns.len() as u32);
        for &(d, a) in &c.introns {
            push_u32(&mut raw, d);
            push_u32(&mut raw, a);
        }
        push_f32(&mut raw, c.support);
        push_f32(&mut raw, c.polya_support);
        push_f32(&mut raw, c.five_prime_complete);
        push_u8(&mut raw, u8::from(c.is_internal_priming_suspect));
    }

    push_u32(&mut raw, tile.junctions.len() as u32);
    for (key, stats) in &tile.junctions {
        push_u32(&mut raw, key.donor);
        push_u32(&mut raw, key.acceptor);
        push_u8(&mut raw, encode_opt_strand(key.xs_strand));

        push_f32(&mut raw, stats.unique_cnt);
        push_f32(&mut raw, stats.multi_wt);
        for &oc in &stats.orient_counts {
            push_f32(&mut raw, oc);
        }
        push_u16(&mut raw, stats.max_left_overhang);
        push_u16(&mut raw, stats.max_right_overhang);
        for &h in &stats.overhang_hist {
            push_u16(&mut raw, h);
        }
        push_f32(&mut raw, stats.mismatch_sum);
        push_u32(&mut raw, stats.read_count);
    }

    push_u32(&mut raw, tile.tss_ends.len() as u32);
    for &(pos, strand, cnt) in &tile.tss_ends {
        push_u32(&mut raw, pos);
        push_u8(&mut raw, encode_strand(strand));
        push_f32(&mut raw, cnt);
    }

    push_u32(&mut raw, tile.tes_ends.len() as u32);
    for &(pos, strand, cnt) in &tile.tes_ends {
        push_u32(&mut raw, pos);
        push_u8(&mut raw, encode_strand(strand));
        push_f32(&mut raw, cnt);
    }

    push_u32(&mut raw, tile.polya_tes_ends.len() as u32);
    for &(pos, strand, cnt) in &tile.polya_tes_ends {
        push_u32(&mut raw, pos);
        push_u8(&mut raw, encode_strand(strand));
        push_f32(&mut raw, cnt);
    }

    Ok(zstd::bulk::compress(&raw, LR_ZSTD_LEVEL)?)
}

/// Deterministically encode a `LongReadTileSketch` with zstd compression.
pub fn encode_long_read_tile_zst<W: Write>(mut w: W, tile: &LongReadTileSketch) -> Result<()> {
    let compressed = encode_long_read_tile_zst_vec(tile)?;
    w.write_all(&compressed)?;
    Ok(())
}

fn decode_long_read_tile_raw_slice(raw: &[u8]) -> Result<LongReadTileSketch> {
    let mut c = LrSliceCursor::new(raw);
    let magic = c.take(4)?;
    if magic != LR_MAGIC {
        bail!("invalid long-read tile sketch magic: {:?}", magic);
    }
    let version = c.read_u16()?;
    if version != 1 && version != LR_VERSION {
        bail!("unsupported long-read tile sketch version: {version}");
    }

    let n_chains = c.read_u32()? as usize;
    let mut chains = Vec::with_capacity(n_chains);
    for _ in 0..n_chains {
        let start = c.read_u32()?;
        let end = c.read_u32()?;
        let strand = decode_strand(c.read_u8()?)?;
        let n_introns = c.read_u32()? as usize;
        let mut introns = SmallVec::with_capacity(n_introns);
        for _ in 0..n_introns {
            let d = c.read_u32()?;
            let a = c.read_u32()?;
            introns.push((d, a));
        }
        let support = c.read_f32()?;
        let polya_support = c.read_f32()?;
        let five_prime_complete = c.read_f32()?;
        let is_internal_priming_suspect = c.read_u8()? != 0;
        chains.push(LongReadChain {
            start,
            end,
            strand,
            introns,
            support,
            polya_support,
            five_prime_complete,
            is_internal_priming_suspect,
        });
    }

    let n_juncs = c.read_u32()? as usize;
    let mut junctions = Vec::with_capacity(n_juncs);
    for _ in 0..n_juncs {
        let donor = c.read_u32()?;
        let acceptor = c.read_u32()?;
        let xs_strand = decode_opt_strand(c.read_u8()?)?;
        let unique_cnt = c.read_f32()?;
        let multi_wt = c.read_f32()?;
        let mut orient_counts = [0.0f32; 4];
        for oc in &mut orient_counts {
            *oc = c.read_f32()?;
        }
        let max_left_overhang = c.read_u16()?;
        let max_right_overhang = c.read_u16()?;
        let mut overhang_hist = [0u16; 8];
        for h in &mut overhang_hist {
            *h = c.read_u16()?;
        }
        let mismatch_sum = c.read_f32()?;
        let read_count = c.read_u32()?;
        junctions.push((
            RawJunctionKey {
                donor,
                acceptor,
                xs_strand,
            },
            JunctionStats {
                unique_cnt,
                multi_wt,
                orient_counts,
                max_left_overhang,
                max_right_overhang,
                overhang_hist,
                mismatch_sum,
                read_count,
            },
        ));
    }

    let n_tss = c.read_u32()? as usize;
    let mut tss_ends = Vec::with_capacity(n_tss);
    for _ in 0..n_tss {
        let pos = c.read_u32()?;
        let strand = decode_strand(c.read_u8()?)?;
        let cnt = c.read_f32()?;
        tss_ends.push((pos, strand, cnt));
    }

    let n_tes = c.read_u32()? as usize;
    let mut tes_ends = Vec::with_capacity(n_tes);
    for _ in 0..n_tes {
        let pos = c.read_u32()?;
        let strand = decode_strand(c.read_u8()?)?;
        let cnt = c.read_f32()?;
        tes_ends.push((pos, strand, cnt));
    }

    let polya_tes_ends = if version >= 2 {
        let n_ptes = c.read_u32()? as usize;
        let mut v = Vec::with_capacity(n_ptes);
        for _ in 0..n_ptes {
            let pos = c.read_u32()?;
            let strand = decode_strand(c.read_u8()?)?;
            let cnt = c.read_f32()?;
            v.push((pos, strand, cnt));
        }
        v
    } else {
        Vec::new()
    };

    Ok(LongReadTileSketch {
        chains,
        junctions,
        tss_ends,
        tes_ends,
        polya_tes_ends,
    })
}

/// Deterministically decode a zstd-compressed `LongReadTileSketch` slice.
pub fn decode_long_read_tile_zst_slice(compressed: &[u8]) -> Result<LongReadTileSketch> {
    let raw = zstd::stream::decode_all(compressed)?;
    decode_long_read_tile_raw_slice(&raw)
}

/// Deterministically decode a zstd-compressed `LongReadTileSketch`.
pub fn decode_long_read_tile_zst<R: Read>(r: R) -> Result<LongReadTileSketch> {
    let raw = zstd::stream::decode_all(r)?;
    decode_long_read_tile_raw_slice(&raw)
}

/// Estimates the heap footprint in bytes of a `LongReadTileSketch`.
pub fn estimate_long_read_tile_bytes(tile: &LongReadTileSketch) -> usize {
    let mut bytes = std::mem::size_of::<LongReadTileSketch>();
    bytes += tile.chains.capacity() * std::mem::size_of::<LongReadChain>();
    for c in &tile.chains {
        if c.introns.spilled() {
            bytes += c.introns.capacity() * std::mem::size_of::<(u32, u32)>();
        }
    }
    bytes += tile.junctions.capacity() * std::mem::size_of::<(RawJunctionKey, JunctionStats)>();
    bytes += tile.tss_ends.capacity() * std::mem::size_of::<(u32, Strand, f32)>();
    bytes += tile.tes_ends.capacity() * std::mem::size_of::<(u32, Strand, f32)>();
    bytes += tile.polya_tes_ends.capacity() * std::mem::size_of::<(u32, Strand, f32)>();
    bytes
}

// ---------------------------------------------------------------------------
// Verified Long-Read 3' TES Clustering & Bayes Log-Odds Prior Extraction
// ---------------------------------------------------------------------------

/// Verified clustered long-read 3' cleavage terminus extracted from `LongReadTileSketch`
/// (`polya_tes_ends` + `tes_ends`) for post-`BoundaryNet` Bayes log-odds updates and
/// hybrid terminal-exon snapping.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedLrTesCluster {
    /// 0-based half-open cleavage coordinate (`exon.end` on `+`, `exon.start` on `-`).
    pub pos: u32,
    /// Total long-read 3' terminus support within `±25 bp` of `pos`.
    pub total_support: f32,
    /// Support from reads carrying a strand-matched `>= 6 bp` non-genomic poly(A)/(T) soft-clip.
    pub polya_support: f32,
    /// Local peak sharpness (`weight(±15 bp) / weight(±150 bp)` in `[0.0, 1.0]`).
    pub sharpness: f32,
    /// True iff a canonical or variant PAS hexamer occurs upstream (`[-40, -10]`).
    pub has_pas: bool,
    /// True iff a downstream genomic A-tract (`>= 6 A` in 8 bp on `+` / `>= 6 T` on `-`) is
    /// present WITHOUT an upstream PAS hexamer (must be vetoed unless rescued by nascent TTZ).
    pub is_atract_no_pas: bool,
    /// Calibrated positive Bayes log-odds delta (`0.0` if below confidence floor).
    pub log_odds_delta: f32,
}

#[inline]
fn has_genomic_atract_at_tes(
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

/// Extracts deterministically clustered long-read 3' TES anchors on `strand` across all
/// `tg.long_read_samples`, scoring both direct poly(A)-soft-clipped termini (`polya_tes_ends`)
/// and sharp pre-trimmed long-read 3' termini (`tes_ends`) with genomic A-tract veto metadata.
///
/// Returns an empty `Vec` immediately when `tg.long_read_samples.is_empty()` or
/// `strand == Strand::Unstranded`.
pub fn extract_verified_lr_tes_clusters(
    tg: &TileGroup,
    strand: Strand,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) -> Vec<VerifiedLrTesCluster> {
    if tg.long_read_samples.is_empty() || strand == Strand::Unstranded {
        return Vec::new();
    }

    let is_noisy_lr = calib.long_reads.iter().any(|lc| lc.is_noisy_long_read());

    // 1. Aggregate exact 1-bp half-open 3' cleavage coordinates `(coord -> (tot_w, polya_w))`.
    let mut by_pos: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
    let mut any_raw_ends = false;
    for lr in &tg.long_read_samples {
        if !lr.tes_ends.is_empty() || !lr.polya_tes_ends.is_empty() {
            any_raw_ends = true;
            for &(p, st, w) in &lr.tes_ends {
                if st == strand && w > 0.0 && w.is_finite() {
                    let coord = if strand == Strand::Plus {
                        p.saturating_add(1)
                    } else {
                        p
                    };
                    by_pos.entry(coord).or_insert((0.0, 0.0)).0 += w;
                }
            }
            for &(p, st, w) in &lr.polya_tes_ends {
                if st == strand && w > 0.0 && w.is_finite() {
                    let coord = if strand == Strand::Plus {
                        p.saturating_add(1)
                    } else {
                        p
                    };
                    let entry = by_pos.entry(coord).or_insert((0.0, 0.0));
                    entry.1 += w;
                    if entry.0 < entry.1 {
                        entry.0 = entry.1;
                    }
                }
            }
        }
    }
    // Synthetic test fallback when caller populated only `lr.chains` without `tes_ends`.
    if !any_raw_ends {
        for lr in &tg.long_read_samples {
            for c in &lr.chains {
                if c.strand == strand && c.support > 0.0 && c.support.is_finite() && c.start < c.end
                {
                    let coord = if strand == Strand::Plus {
                        c.end
                    } else {
                        c.start
                    };
                    let entry = by_pos.entry(coord).or_insert((0.0, 0.0));
                    entry.0 += c.support;
                    entry.1 += c.polya_support.max(0.0);
                }
            }
        }
    }
    if by_pos.is_empty() {
        return Vec::new();
    }

    let pts: Vec<(u32, f32, f32)> = by_pos
        .into_iter()
        .map(|(p, (tw, pw))| (p, tw, pw))
        .collect();
    let m = pts.len();

    // 2. Compute ±5 bp smoothed peak priority and ±150 bp local background mass via two pointers.
    let mut win5_score = vec![0.0f32; m];
    let mut win150_tot = vec![0.0f32; m];
    {
        let mut l5 = 0usize;
        let mut r5 = 0usize;
        let mut sum5 = 0.0f64;
        let mut l150 = 0usize;
        let mut r150 = 0usize;
        let mut sum150 = 0.0f64;
        for i in 0..m {
            let p = pts[i].0;
            while r5 < m && pts[r5].0 <= p.saturating_add(5) {
                sum5 += (pts[r5].1 as f64) + 3.0 * (pts[r5].2 as f64);
                r5 += 1;
            }
            while l5 < i && pts[l5].0.saturating_add(5) < p {
                sum5 -= (pts[l5].1 as f64) + 3.0 * (pts[l5].2 as f64);
                l5 += 1;
            }
            win5_score[i] = sum5.max(0.0) as f32;

            while r150 < m && pts[r150].0 <= p.saturating_add(150) {
                sum150 += pts[r150].1 as f64;
                r150 += 1;
            }
            while l150 < i && pts[l150].0.saturating_add(150) < p {
                sum150 -= pts[l150].1 as f64;
                l150 += 1;
            }
            win150_tot[i] = sum150.max(0.0) as f32;
        }
    }

    // 3. Deterministic mode-first greedy clustering with ±25 bp radius.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        win5_score[b]
            .total_cmp(&win5_score[a])
            .then_with(|| pts[b].2.total_cmp(&pts[a].2))
            .then_with(|| pts[b].1.total_cmp(&pts[a].1))
            .then_with(|| pts[a].0.cmp(&pts[b].0))
    });

    const CLUSTER_RAD: u32 = 25;
    const CORE_RAD: u32 = 15;
    let mut claimed = vec![false; m];
    let mut out: Vec<VerifiedLrTesCluster> = Vec::new();

    for idx in order {
        if claimed[idx] {
            continue;
        }
        let center_p = pts[idx].0;
        let lo = pts.partition_point(|&(p, _, _)| p < center_p.saturating_sub(CLUSTER_RAD));
        let hi = pts.partition_point(|&(p, _, _)| p <= center_p.saturating_add(CLUSTER_RAD));

        let mut total_support = 0.0f32;
        let mut polya_support = 0.0f32;
        let mut mode_idx = idx;
        let mut mode_pa = -1.0f32;
        let mut mode_tot = -1.0f32;
        for j in lo..hi {
            if claimed[j] {
                continue;
            }
            claimed[j] = true;
            let (_, tw, pw) = pts[j];
            total_support += tw;
            polya_support += pw;
            let better = (pw > 0.0 && mode_pa <= 0.0)
                || ((pw > 0.0) == (mode_pa > 0.0)
                    && (pw > mode_pa + 1e-6
                        || ((pw - mode_pa).abs() <= 1e-6
                            && (tw > mode_tot + 1e-6
                                || ((tw - mode_tot).abs() <= 1e-6
                                    && pts[j].0 < pts[mode_idx].0)))));
            if better {
                mode_idx = j;
                mode_pa = pw;
                mode_tot = tw;
            }
        }

        // Quick pre-screen before FASTA lookup.
        if polya_support < 1.0 && total_support < 2.0 {
            continue;
        }

        let mode_pos = pts[mode_idx].0;
        let clo = pts.partition_point(|&(p, _, _)| p < mode_pos.saturating_sub(CORE_RAD));
        let chi = pts.partition_point(|&(p, _, _)| p <= mode_pos.saturating_add(CORE_RAD));
        let core_15: f32 = pts[clo..chi].iter().map(|&(_, tw, _)| tw).sum();
        let flank_150 = win150_tot[mode_idx].max(core_15).max(1e-6);
        let sharpness = (core_15 / flank_150).clamp(0.0, 1.0);

        let has_pas = fasta.is_some_and(|fa| {
            FastaPriors::polya_hexamer_logodds(Some(fa), tg.chrom_id, mode_pos, strand) > 0.0
        });
        let has_atract =
            fasta.is_some_and(|fa| has_genomic_atract_at_tes(fa, tg.chrom_id, mode_pos, strand));
        let is_atract_no_pas = has_atract && !has_pas;

        let delta = if polya_support >= 1.0 {
            if is_noisy_lr && polya_support < 2.0 && !has_pas && total_support < 3.0 {
                0.0
            } else {
                (1.5 + 0.9 * polya_support.ln_1p() + if has_pas { 0.5 } else { 0.0 }).min(3.5)
            }
        } else {
            let pass_sup = if is_noisy_lr {
                total_support >= 3.0 || (total_support >= 2.0 && has_pas)
            } else {
                total_support >= 2.0
            };
            if pass_sup && (sharpness >= 0.35 || has_pas) {
                ((0.85 + 0.75 * total_support.ln_1p() + if has_pas { 0.45 } else { 0.0 })
                    * sharpness.clamp(0.45, 1.0))
                .min(2.8)
            } else {
                0.0
            }
        };

        if delta > 0.0 {
            out.push(VerifiedLrTesCluster {
                pos: mode_pos,
                total_support,
                polya_support,
                sharpness,
                has_pas,
                is_atract_no_pas,
                log_odds_delta: delta,
            });
        }
    }

    out.sort_unstable_by_key(|c| c.pos);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;

    fn make_lr(
        start: u32,
        len: u32,
        orient: RawOrient,
        xs: Option<Strand>,
        spliced: bool,
        polya_3p: u16,
        polya_5p: u16,
    ) -> AlignedRead {
        if spliced {
            let half = len / 2;
            AlignedRead {
                chrom_id: 0,
                start,
                end: start + len + 500,
                blocks: smallvec![
                    (start, start + half),
                    (start + half + 500, start + len + 500)
                ],
                introns: smallvec![(start + half, start + half + 500)],
                left_overhangs: smallvec![half as u16],
                right_overhangs: smallvec![(len - half) as u16],
                raw_orient: orient,
                xs_strand: xs,
                polya_softclip_3p: polya_3p,
                polya_softclip_5p: polya_5p,
                ..Default::default()
            }
        } else {
            AlignedRead {
                chrom_id: 0,
                start,
                end: start + len,
                blocks: smallvec![(start, start + len)],
                raw_orient: orient,
                xs_strand: xs,
                polya_softclip_3p: polya_3p,
                polya_softclip_5p: polya_5p,
                ..Default::default()
            }
        }
    }

    #[test]
    fn long_read_calib_distinguishes_direct_rna_from_unoriented_cdna() {
        // Direct RNA: 100% sense-concordant (+ reads fwd, - reads rev) with poly(A) tails
        let mut drna = LongReadCalibAccumulator::new("drna");
        for i in 0..20 {
            let plus = i % 2 == 0;
            let r = make_lr(
                1000 + i * 100,
                1200 + i * 20,
                if plus {
                    RawOrient::R1Fwd
                } else {
                    RawOrient::R1Rev
                },
                Some(if plus { Strand::Plus } else { Strand::Minus }),
                i < 15,
                if plus { 12 } else { 0 },
                if plus { 0 } else { 12 },
            );
            drna.observe_read(&r);
        }
        let cal_drna = drna.finalize();
        assert_eq!(cal_drna.read_count, 20);
        assert!(cal_drna.is_direct_rna);
        assert!((cal_drna.spliced_frac - 0.75).abs() < 1e-5);
        assert!((cal_drna.polya_frac - 1.0).abs() < 1e-5);
        assert!((cal_drna.median_read_len - 1380.0).abs() <= 20.0);

        // Unoriented cDNA: 50% sense, 50% antisense alignments for + transcripts
        let mut cdna = LongReadCalibAccumulator::new("cdna");
        for i in 0..20 {
            let orient = if i % 2 == 0 {
                RawOrient::R1Fwd
            } else {
                RawOrient::R1Rev
            };
            let r = make_lr(1000 + i * 100, 1800, orient, Some(Strand::Plus), true, 0, 0);
            cdna.observe_read(&r);
        }
        let cal_cdna = cdna.finalize();
        assert_eq!(cal_cdna.read_count, 20);
        assert!(!cal_cdna.is_direct_rna);
        assert!((cal_cdna.polya_frac - 0.0).abs() < 1e-6);
        assert!((cal_cdna.median_read_len - 1800.0).abs() < 1e-6);
    }

    #[test]
    fn long_read_calib_separates_noisy_ont_from_clean_pacbio_and_codec_v2_roundtrips_polya_ends() {
        // 1) Noisy ONT profile: high indel/error rate + jittered singleton splice junctions.
        let mut ont = LongReadCalibAccumulator::new("ont_brain");
        for i in 0..40u32 {
            let mut r = make_lr(
                2000 + (i % 5) * 10,
                1000,
                RawOrient::R1Fwd,
                Some(Strand::Plus),
                true,
                0,
                0,
            );
            // Add jittered introns within ±6 bp on half of reads + 3% indels/mismatches.
            let jitter = if i < 20 { 0 } else { (i % 7) + 1 };
            r.introns = smallvec![(2500 + jitter, 3000 - jitter)];
            r.mismatches = 35;
            r.indel_bp = 28;
            ont.observe_read(&r);
        }
        let cal_ont = ont.finalize();
        assert!(
            cal_ont.is_noisy_long_read(),
            "noisy ONT must be flagged: {cal_ont:?}"
        );
        assert!(cal_ont.mean_indel_rate > 0.02);
        assert!(cal_ont.junc_jitter_frac > 0.15);

        // 2) Clean PacBio HiFi profile: low error/indel rate + exact repeated junctions.
        let mut pb = LongReadCalibAccumulator::new("pb_hifi");
        for i in 0..40u32 {
            let mut r = make_lr(
                2000,
                1000,
                RawOrient::R1Fwd,
                Some(Strand::Plus),
                true,
                if i < 10 { 12 } else { 0 },
                0,
            );
            r.introns = smallvec![(2500, 3000)];
            r.mismatches = 2;
            r.indel_bp = 1;
            pb.observe_read(&r);
        }
        let cal_pb = pb.finalize();
        assert!(
            !cal_pb.is_noisy_long_read(),
            "clean PacBio must NOT be flagged noisy: {cal_pb:?}"
        );
        assert!(cal_pb.mean_indel_rate < 0.005);

        // 2b) PacBio Sequel Iso-Seq profile (~0.82% error/indel, 0% unstranded, ~43% singletons)
        // must NOT be misclassified as noisy ONT!
        let mut pb_sequel = LongReadCalibAccumulator::new("pb_sequel");
        for i in 0..40u32 {
            let mut r = make_lr(
                2000 + (i / 2) * 500,
                1000,
                RawOrient::R1Fwd,
                Some(Strand::Plus),
                true,
                if i < 5 { 10 } else { 0 },
                0,
            );
            r.introns = smallvec![(2500 + (i / 2) * 500, 3000 + (i / 2) * 500)];
            r.mismatches = 9;
            r.indel_bp = 8;
            pb_sequel.observe_read(&r);
        }
        let cal_sequel = pb_sequel.finalize();
        assert!(
            !cal_sequel.is_noisy_long_read(),
            "PacBio Sequel (~0.8-0.9% indel) must NOT be flagged noisy ONT: {cal_sequel:?}"
        );

        // 3) polya_tes_ends tracking + v2 binary/zstd codec roundtrip!
        let mut builder = LongReadTileBuilder::new(0);
        for i in 0..4u32 {
            let r = make_lr(
                5000,
                800,
                RawOrient::R1Fwd,
                Some(Strand::Plus),
                true,
                if i < 2 { 10 } else { 0 },
                0,
            );
            builder.ingest_read(&r);
        }
        let (tiles, _) = builder.finish();
        assert_eq!(tiles.len(), 1);
        let tile = &tiles[0].2;
        assert_eq!(tile.tes_ends, vec![(6299, Strand::Plus, 4.0)]);
        assert_eq!(tile.polya_tes_ends, vec![(6299, Strand::Plus, 2.0)]);

        let enc = encode_long_read_tile_zst_vec(tile).unwrap();
        let dec = decode_long_read_tile_zst_slice(&enc).unwrap();
        assert_eq!(*tile, dec);
    }

    #[test]
    fn extract_verified_lr_tes_clusters_scores_polya_sharp_and_flags_atract() {
        use crate::types::ChromRegistry;
        use std::io::Write;
        use tempfile::TempDir;

        // Reference (3000 bp):
        // - Site 1 at 1000 (+): canonical AATAAA at 975..981, clean downstream -> verified + PAS!
        // - Site 2 at 1800 (+): NO upstream PAS, downstream A-tract [1800..1810) -> is_atract_no_pas!
        let mut seq = vec![b'C'; 3000];
        seq[975..981].copy_from_slice(b"AATAAA");
        seq[1800..1810].copy_from_slice(b"AAAAAAAAAA");
        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("ref.fa");
        let fai_path = dir.path().join("ref.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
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
        let fa = FastaStore::open_with_registry(&fa_path, &reg).unwrap();

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 3000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                // Note: tes_ends stores 0-based inclusive right_base (coord - 1 on Plus)
                tes_ends: vec![(999, Strand::Plus, 5.0), (1799, Strand::Plus, 6.0)],
                polya_tes_ends: vec![(999, Strand::Plus, 3.0), (1799, Strand::Plus, 2.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        calib.long_reads.push(LongReadCalibration::default());

        let clusters = extract_verified_lr_tes_clusters(&tg, Strand::Plus, &calib, Some(&fa));
        assert_eq!(clusters.len(), 2);
        let c1 = clusters.iter().find(|c| c.pos == 1000).unwrap();
        let c2 = clusters.iter().find(|c| c.pos == 1800).unwrap();
        assert!(c1.has_pas);
        assert!(!c1.is_atract_no_pas);
        assert!(c1.log_odds_delta >= 2.5);
        assert!(!c2.has_pas);
        assert!(c2.is_atract_no_pas);

        // Empty long_read_samples returns empty immediately.
        let empty_tg = TileGroup::default();
        assert!(
            extract_verified_lr_tes_clusters(&empty_tg, Strand::Plus, &calib, Some(&fa)).is_empty()
        );
    }

    #[test]
    fn long_read_calib_fasta_detects_noncanon_and_ct_ac_antisense_flip_even_at_low_indel() {
        use crate::types::ChromRegistry;
        use std::io::Write;
        use tempfile::TempDir;

        // Reference (5000 bp) containing:
        // - Canonical Plus GT-AG intron: (500, 900)
        // - Reverse-complement CT-AC intron on Plus (canonical GT-AG on Minus): (1500, 1900)
        // - Non-canonical TG-CC artifact intron: (2500, 2900)
        let mut seq = vec![b'A'; 5000];
        seq[500..502].copy_from_slice(b"GT");
        seq[898..900].copy_from_slice(b"AG");
        seq[1500..1502].copy_from_slice(b"CT");
        seq[1898..1900].copy_from_slice(b"AC");
        seq[2500..2502].copy_from_slice(b"TG");
        seq[2898..2900].copy_from_slice(b"CC");

        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("ref.fa");
        let fai_path = dir.path().join("ref.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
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
        let fa = FastaStore::open_with_registry(&fa_path, &reg).unwrap();

        // 1) Corrupted HEYA8_PacBio-like library: 0.1% indel rate (looks like HiFi!) YET 50%
        //    non-canonical junctions (20% CT-AC antisense flips + 30% TG-CC artifacts).
        let mut corrupted = LongReadCalibAccumulator::new("heya8_pb_like");
        for i in 0..40u32 {
            let mut r = make_lr(400, 1000, RawOrient::R1Fwd, Some(Strand::Plus), true, 0, 0);
            r.mismatches = 1;
            r.indel_bp = 1; // 0.1% base indel rate!
            r.introns = if i < 20 {
                smallvec![(500, 900)] // GT-AG (50%)
            } else if i < 28 {
                smallvec![(1500, 1900)] // CT-AC reverse complement (20%)
            } else {
                smallvec![(2500, 2900)] // TG-CC non-canonical artifact (30%)
            };
            corrupted.observe_read(&r);
        }
        let cal_bad = corrupted.finalize_with_fasta(Some(&fa));
        assert!(cal_bad.mean_indel_rate < 0.005);
        assert!(
            (cal_bad.noncanon_junc_frac - 0.50).abs() < 1e-3,
            "expected ~0.50 non-canonical frac, got {}",
            cal_bad.noncanon_junc_frac
        );
        assert!(
            (cal_bad.antisense_flip_junc_frac - 0.20).abs() < 1e-3,
            "expected ~0.20 antisense flip frac, got {}",
            cal_bad.antisense_flip_junc_frac
        );
        assert!(cal_bad.has_noncanon_junction_noise());
        assert!(cal_bad.has_antisense_flip_contamination());
        assert!(
            cal_bad.is_noisy_long_read(),
            "corrupted non-canonical low-indel PacBio must trigger is_noisy_long_read()"
        );

        // 2) Clean PacBio HiFi library: 100% canonical GT-AG -> zero non-canonical/antisense noise!
        let mut clean = LongReadCalibAccumulator::new("clean_pb");
        for _ in 0..40u32 {
            let mut r = make_lr(400, 1000, RawOrient::R1Fwd, Some(Strand::Plus), true, 0, 0);
            r.mismatches = 1;
            r.indel_bp = 1;
            r.introns = smallvec![(500, 900)];
            clean.observe_read(&r);
        }
        let cal_ok = clean.finalize_with_fasta(Some(&fa));
        assert_eq!(cal_ok.noncanon_junc_frac, 0.0);
        assert_eq!(cal_ok.antisense_flip_junc_frac, 0.0);
        assert!(!cal_ok.has_noncanon_junction_noise());
        assert!(!cal_ok.has_antisense_flip_contamination());
        assert!(!cal_ok.is_noisy_long_read());
    }
}
