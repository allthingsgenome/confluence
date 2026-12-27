//! Per-sample streaming long-read calibration, fixed 2 Mb tile sketch builder,
//! deterministic binary+zstd spill codec, and tile merging (PacBio HiFi / Iso-Seq & ONT).

use crate::sketch::store::SketchStore;
use crate::types::{
    AlignedRead, CrossTileBridge, FastHashMap, JunctionStats, LongReadCalibration, LongReadChain,
    LongReadTileSketch, RawJunctionKey, RawOrient, Strand, BOUNDARY_BRIDGE_MARGIN, TILE_SIZE,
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
const LR_VERSION: u16 = 1;
const LR_ZSTD_LEVEL: i32 = 3;

// ---------------------------------------------------------------------------
// Pass-1 Long-Read Self-Calibration Accumulator
// ---------------------------------------------------------------------------

/// Single-pass streaming calibration accumulator for PacBio HiFi / Iso-Seq and ONT long reads.
pub struct LongReadCalibAccumulator {
    sample_name: String,
    read_count: u64,
    spliced_reads: u64,
    polya_reads: u64,
    strand_sense_concordant: u64,
    strand_antisense_discordant: u64,
    polya_sense_concordant: u64,
    polya_discordant: u64,
    exact_len_hist: Vec<u64>,
    coarse_len_hist: Vec<u64>,
    overflow_len_cnt: u64,
}

impl LongReadCalibAccumulator {
    pub fn new(sample_name: impl Into<String>) -> Self {
        Self {
            sample_name: sample_name.into(),
            read_count: 0,
            spliced_reads: 0,
            polya_reads: 0,
            strand_sense_concordant: 0,
            strand_antisense_discordant: 0,
            polya_sense_concordant: 0,
            polya_discordant: 0,
            exact_len_hist: vec![0u64; EXACT_LEN_HIST_CAP],
            coarse_len_hist: vec![0u64; COARSE_LEN_BINS],
            overflow_len_cnt: 0,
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
        }

        let has_3p = read.polya_softclip_3p >= MIN_POLYA_SOFTCLIP_LEN;
        let has_5p = read.polya_softclip_5p >= MIN_POLYA_SOFTCLIP_LEN;
        if has_3p || has_5p {
            self.polya_reads += 1;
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

    /// Finalize streaming statistics into a deterministic `LongReadCalibration`.
    pub fn finalize(self) -> LongReadCalibration {
        if self.read_count == 0 {
            return LongReadCalibration {
                sample_name: self.sample_name,
                read_count: 0,
                median_read_len: 0.0,
                spliced_frac: 0.0,
                polya_frac: 0.0,
                is_direct_rna: false,
            };
        }

        let rc_f = self.read_count as f32;
        let spliced_frac = (self.spliced_reads as f32 / rc_f).clamp(0.0, 1.0);
        let polya_frac = (self.polya_reads as f32 / rc_f).clamp(0.0, 1.0);
        let median_read_len = self.compute_median_len();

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

    LongReadTileSketch {
        chains,
        junctions,
        tss_ends,
        tes_ends,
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
    if version != LR_VERSION {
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

    Ok(LongReadTileSketch {
        chains,
        junctions,
        tss_ends,
        tes_ends,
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
    bytes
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
}
