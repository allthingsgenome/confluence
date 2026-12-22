//! Per-sample streaming nascent tile builder (BAM/CRAM & paired BigWig/bedGraph tracks)
//! and polarity/resolution projection helpers.

use crate::sketch::rna::compress_intervals_to_rle;
use crate::sketch::store::SketchStore;
use crate::types::{
    AlignedRead, CrossTileBridge, NascentPolarity, NascentResolution, NascentTileSketch, RawOrient,
    Strand, BOUNDARY_BRIDGE_MARGIN, COARSE_BIN_SIZE, TILE_SIZE,
};
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};

const SPARSE_1BP_BASE_LIMIT: u64 = 150_000;
const DENSE_1BP_CAP: usize = 400_000;
const MAX_POINT_1BP_PER_TILE: usize = 200_000;
const ACTIVE_ISLAND_PAD_BINS: u32 = 50; // ±500 bp around active 10-bp bins

#[derive(Default)]
struct NascentTileAccum {
    plus_5p_pts: Vec<(u32, f32)>,
    minus_5p_pts: Vec<(u32, f32)>,
    plus_3p_pts: Vec<(u32, f32)>,
    minus_3p_pts: Vec<(u32, f32)>,
    plus_body_intervals: Vec<(u32, u32, f32)>,
    minus_body_intervals: Vec<(u32, u32, f32)>,
}

/// Per-sample streaming fixed 2 Mb tile builder for nascent GRO/PRO-seq BAMs and paired tracks.
pub struct NascentTileBuilder {
    sample_idx: usize,
    tiles: BTreeMap<(usize, u32), NascentTileAccum>,
    bridges: BTreeMap<(usize, u32), CrossTileBridge>,
    last_pos: Option<(usize, u32)>,
}

impl NascentTileBuilder {
    pub fn new(sample_idx: usize) -> Self {
        Self {
            sample_idx,
            tiles: BTreeMap::new(),
            bridges: BTreeMap::new(),
            last_pos: None,
        }
    }

    #[inline]
    pub fn sample_idx(&self) -> usize {
        self.sample_idx
    }

    /// Streams a coordinate-sorted nascent BAM/CRAM read, flushing completed tiles to `store`.
    pub fn ingest_nascent_bam_read_streaming(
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
        self.ingest_nascent_bam_read(read);
        Ok(())
    }

    /// Ingests one nascent BAM/CRAM `AlignedRead` in raw (Sense-assuming) orientation.
    /// Genomic polarity (`Sense` vs `AntisenseR1`) and resolution (`SingleNt3Prime` vs `FragmentBody`)
    /// are resolved in Pass 2 after `NascentCalibration` completes.
    pub fn ingest_nascent_bam_read(&mut self, read: &AlignedRead) {
        let chrom_id = read.chrom_id;
        let cur_tile = read.start / TILE_SIZE;
        self.last_pos = Some((chrom_id, cur_tile));

        if read.start >= read.end {
            return;
        }

        let w = read.weight();
        if w <= 0.0 || !w.is_finite() {
            return;
        }

        let is_raw_plus = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R2Rev);
        let right_base = read.end - 1;
        let t_left = read.start / TILE_SIZE;
        let t_right = right_base / TILE_SIZE;

        if is_raw_plus {
            self.tiles
                .entry((chrom_id, t_left))
                .or_default()
                .plus_5p_pts
                .push((read.start, w));
            self.tiles
                .entry((chrom_id, t_right))
                .or_default()
                .plus_3p_pts
                .push((right_base, w));
        } else {
            self.tiles
                .entry((chrom_id, t_right))
                .or_default()
                .minus_5p_pts
                .push((right_base, w));
            self.tiles
                .entry((chrom_id, t_left))
                .or_default()
                .minus_3p_pts
                .push((read.start, w));
        }

        if read.blocks.is_empty() {
            self.push_body_interval(chrom_id, is_raw_plus, read.start, read.end, w);
        } else {
            for &(bs, be) in &read.blocks {
                if bs < be {
                    self.push_body_interval(chrom_id, is_raw_plus, bs, be, w);
                }
            }
        }

        self.record_interval_bridges(chrom_id, read.start, read.end);
        for &(donor, acceptor) in &read.introns {
            if donor < acceptor {
                let td = donor / TILE_SIZE;
                let ta = acceptor / TILE_SIZE;
                for t in (td + 1)..=ta {
                    self.record_bridge(chrom_id, t * TILE_SIZE, true, false);
                }
            }
        }
    }

    /// Ingests a slice of `(start, end, val)` intervals for a BigWig/bedGraph track on `strand`.
    pub fn ingest_nascent_track_intervals(
        &mut self,
        chrom_id: usize,
        strand: Strand,
        intervals: &[(u32, u32, f32)],
    ) {
        for &(start, end, val) in intervals {
            self.ingest_nascent_track_interval(chrom_id, strand, start, end, val);
        }
    }

    /// Ingests a single `(start, end, val)` interval from a BigWig/bedGraph track on `strand`.
    pub fn ingest_nascent_track_interval(
        &mut self,
        chrom_id: usize,
        strand: Strand,
        start: u32,
        end: u32,
        val: f32,
    ) {
        let v = val.abs();
        if start >= end || v <= 0.0 || !v.is_finite() {
            return;
        }
        self.last_pos = Some((chrom_id, start / TILE_SIZE));
        let is_plus = strand != Strand::Minus;
        self.push_body_interval(chrom_id, is_plus, start, end, v);
        self.record_interval_bridges(chrom_id, start, end);
    }

    #[inline]
    fn push_body_interval(
        &mut self,
        chrom_id: usize,
        is_plus: bool,
        start: u32,
        end: u32,
        val: f32,
    ) {
        let t_start = start / TILE_SIZE;
        let t_end = (end - 1) / TILE_SIZE;
        for t in t_start..=t_end {
            let ts = t * TILE_SIZE;
            let te = ts.saturating_add(TILE_SIZE);
            let s = start.max(ts);
            let e = end.min(te);
            if s < e {
                let acc = self.tiles.entry((chrom_id, t)).or_default();
                if is_plus {
                    acc.plus_body_intervals.push((s, e, val));
                } else {
                    acc.minus_body_intervals.push((s, e, val));
                }
            }
        }
    }

    #[inline]
    fn record_interval_bridges(&mut self, chrom_id: usize, start: u32, end: u32) {
        if start >= end {
            return;
        }
        let t_start = start / TILE_SIZE;
        let t_end = (end - 1) / TILE_SIZE;

        if t_start > 0 {
            let b_left = t_start * TILE_SIZE;
            if start <= b_left.saturating_add(BOUNDARY_BRIDGE_MARGIN) {
                self.record_bridge(chrom_id, b_left, false, true);
            }
        }
        for t in (t_start + 1)..=t_end {
            self.record_bridge(chrom_id, t * TILE_SIZE, false, true);
        }
        let b_next = t_end.saturating_add(1).saturating_mul(TILE_SIZE);
        if end.saturating_add(BOUNDARY_BRIDGE_MARGIN) >= b_next {
            self.record_bridge(chrom_id, b_next, false, true);
        }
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

    /// Finalizes and flushes all tiles strictly before `(chrom_id, tile_idx)` into `store`.
    pub fn flush_before(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        store: &mut SketchStore,
    ) -> Result<()> {
        let keys_to_flush: Vec<(usize, u32)> = self
            .tiles
            .keys()
            .copied()
            .take_while(|&k| k < (chrom_id, tile_idx))
            .collect();

        for (c, t) in keys_to_flush {
            if let Some(accum) = self.tiles.remove(&(c, t)) {
                let sketch = finalize_nascent_tile(accum);
                store.insert_nascent_sample_tile(c, t, self.sample_idx, sketch)?;
            }
        }

        let bridge_cutoff = (chrom_id, tile_idx.saturating_mul(TILE_SIZE));
        let bridge_keys: Vec<(usize, u32)> = self
            .bridges
            .keys()
            .copied()
            .take_while(|&k| k < bridge_cutoff)
            .collect();
        for k in bridge_keys {
            if let Some(b) = self.bridges.remove(&k) {
                store.insert_bridge(b);
            }
        }

        Ok(())
    }

    /// Finalizes all remaining tiles and bridges into `store`.
    pub fn finish_into_store(mut self, store: &mut SketchStore) -> Result<()> {
        let tiles = std::mem::take(&mut self.tiles);
        for ((c, t), accum) in tiles {
            let sketch = finalize_nascent_tile(accum);
            store.insert_nascent_sample_tile(c, t, self.sample_idx, sketch)?;
        }
        let bridges = std::mem::take(&mut self.bridges);
        for (_, b) in bridges {
            store.insert_bridge(b);
        }
        Ok(())
    }

    /// Standalone finalization returning `(chrom_id, tile_idx, NascentTileSketch)` and bridges.
    pub fn finish(mut self) -> (Vec<(usize, u32, NascentTileSketch)>, Vec<CrossTileBridge>) {
        let tiles = std::mem::take(&mut self.tiles);
        let out_tiles = tiles
            .into_iter()
            .map(|((c, t), acc)| (c, t, finalize_nascent_tile(acc)))
            .collect();
        let out_bridges = self.bridges.into_values().collect();
        (out_tiles, out_bridges)
    }
}

fn finalize_nascent_tile(accum: NascentTileAccum) -> NascentTileSketch {
    let (plus_5p_1bp, plus_5p_10bp) = finalize_point_signal(accum.plus_5p_pts);
    let (minus_5p_1bp, minus_5p_10bp) = finalize_point_signal(accum.minus_5p_pts);
    let (plus_3p_1bp, plus_3p_10bp) = finalize_point_signal(accum.plus_3p_pts);
    let (minus_3p_1bp, minus_3p_10bp) = finalize_point_signal(accum.minus_3p_pts);

    let (plus_body_1bp, plus_body_10bp) = finalize_body_signal(&accum.plus_body_intervals);
    let (minus_body_1bp, minus_body_10bp) = finalize_body_signal(&accum.minus_body_intervals);

    let mut sketch = NascentTileSketch {
        plus_5p_1bp,
        minus_5p_1bp,
        plus_3p_1bp,
        minus_3p_1bp,
        plus_body_1bp,
        minus_body_1bp,
        plus_5p_10bp,
        minus_5p_10bp,
        plus_3p_10bp,
        minus_3p_10bp,
        plus_body_10bp,
        minus_body_10bp,
    };
    shrink_nascent_sketch(&mut sketch);
    sketch
}

fn shrink_nascent_sketch(s: &mut NascentTileSketch) {
    s.plus_5p_1bp.shrink_to_fit();
    s.minus_5p_1bp.shrink_to_fit();
    s.plus_3p_1bp.shrink_to_fit();
    s.minus_3p_1bp.shrink_to_fit();
    s.plus_body_1bp.shrink_to_fit();
    s.minus_body_1bp.shrink_to_fit();
    s.plus_5p_10bp.shrink_to_fit();
    s.minus_5p_10bp.shrink_to_fit();
    s.plus_3p_10bp.shrink_to_fit();
    s.minus_3p_10bp.shrink_to_fit();
    s.plus_body_10bp.shrink_to_fit();
    s.minus_body_10bp.shrink_to_fit();
}

type PointBinsPair = (Vec<(u32, f32)>, Vec<(u32, f32)>);

fn finalize_point_signal(mut pts: Vec<(u32, f32)>) -> PointBinsPair {
    if pts.is_empty() {
        return (Vec::new(), Vec::new());
    }
    pts.sort_unstable_by_key(|&(pos, _)| pos);
    let mut agg_1bp: Vec<(u32, f32)> = Vec::with_capacity(pts.len());
    for (pos, val) in pts {
        if val <= 0.0 || !val.is_finite() {
            continue;
        }
        if let Some(last) = agg_1bp.last_mut() {
            if last.0 == pos {
                last.1 += val;
                continue;
            }
        }
        agg_1bp.push((pos, val));
    }

    let mut bins_10bp: Vec<(u32, f32)> = Vec::new();
    for &(pos, val) in &agg_1bp {
        let bin = (pos / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
        if let Some(last) = bins_10bp.last_mut() {
            if last.0 == bin {
                last.1 += val;
                continue;
            }
        }
        bins_10bp.push((bin, val));
    }

    if agg_1bp.len() > MAX_POINT_1BP_PER_TILE && !bins_10bp.is_empty() {
        let thresh = (0.25 * median_nonzero_val(&bins_10bp)).max(0.5);
        let active_bins = expand_active_bins(&bins_10bp, thresh);
        agg_1bp.retain(|&(pos, _)| {
            let bin = (pos / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
            active_bins.contains(&bin)
        });
    }

    (agg_1bp, bins_10bp)
}

fn finalize_body_signal(intervals: &[(u32, u32, f32)]) -> PointBinsPair {
    if intervals.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let rle = compress_intervals_to_rle(intervals);
    if rle.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Compute exact 10-bp bin means from non-overlapping RLE segments.
    let mut bins_map: BTreeMap<u32, f64> = BTreeMap::new();
    let mut total_bases: u64 = 0;
    for &(s, e, val) in &rle {
        total_bases += (e - s) as u64;
        let first_bin = (s / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
        let last_bin = ((e - 1) / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
        let mut b = first_bin;
        while b <= last_bin {
            let overlap = e.min(b.saturating_add(COARSE_BIN_SIZE)) - s.max(b);
            if overlap > 0 {
                *bins_map.entry(b).or_insert(0.0) += (overlap as f64) * (val as f64);
            }
            match b.checked_add(COARSE_BIN_SIZE) {
                Some(next) => b = next,
                None => break,
            }
        }
    }

    let bins_10bp: Vec<(u32, f32)> = bins_map
        .into_iter()
        .filter_map(|(b, sum)| {
            let mean = (sum / (COARSE_BIN_SIZE as f64)) as f32;
            if mean > 0.0 {
                Some((b, mean))
            } else {
                None
            }
        })
        .collect();

    // Populate 1-bp active islands.
    let mut body_1bp: Vec<(u32, f32)> = Vec::new();
    if total_bases <= SPARSE_1BP_BASE_LIMIT {
        body_1bp.reserve(total_bases as usize);
        for &(s, e, val) in &rle {
            for pos in s..e {
                body_1bp.push((pos, val));
            }
        }
    } else if !bins_10bp.is_empty() {
        let thresh = (0.25 * median_nonzero_val(&bins_10bp)).max(0.5);
        let active_bins = expand_active_bins(&bins_10bp, thresh);
        for &(s, e, val) in &rle {
            for pos in s..e {
                let bin = (pos / COARSE_BIN_SIZE) * COARSE_BIN_SIZE;
                if active_bins.contains(&bin) {
                    body_1bp.push((pos, val));
                    if body_1bp.len() >= DENSE_1BP_CAP {
                        return (body_1bp, bins_10bp);
                    }
                }
            }
        }
    }

    (body_1bp, bins_10bp)
}

fn median_nonzero_val(bins: &[(u32, f32)]) -> f32 {
    let mut vals: Vec<f32> = bins.iter().map(|&(_, v)| v).filter(|&v| v > 0.0).collect();
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn expand_active_bins(bins: &[(u32, f32)], thresh: f32) -> BTreeSet<u32> {
    let mut active = BTreeSet::new();
    let pad = ACTIVE_ISLAND_PAD_BINS * COARSE_BIN_SIZE;
    for &(b, v) in bins {
        if v > thresh {
            let lo = b.saturating_sub(pad);
            let hi = b.saturating_add(pad);
            let mut cur = lo;
            while cur <= hi {
                active.insert(cur);
                match cur.checked_add(COARSE_BIN_SIZE) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
    }
    active
}

/// Merges two sorted `(pos, val)` vectors, summing values at identical positions.
pub fn merge_sorted_pos_vals(dst: &mut Vec<(u32, f32)>, src: &[(u32, f32)]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    if dst.last().unwrap().0 < src.first().unwrap().0 {
        dst.extend_from_slice(src);
        return;
    }
    let a = std::mem::take(dst);
    *dst = sum_sorted_pos_vals(&a, src);
}

/// Sums two sorted `(pos, val)` slices into a single sorted `(pos, val)` vector.
pub fn sum_sorted_pos_vals(a: &[(u32, f32)], b: &[(u32, f32)]) -> Vec<(u32, f32)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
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

// ---------------------------------------------------------------------------
// Polarity & Resolution Projection Helpers (Pass 2)
// ---------------------------------------------------------------------------

impl NascentTileSketch {
    /// Projects raw `5p`/`3p`/`body` 1-bp signal onto genomic `strand` using
    /// `NascentPolarity` and `NascentResolution`.
    pub fn resolved_signal_1bp(
        &self,
        strand: Strand,
        polarity: NascentPolarity,
        resolution: NascentResolution,
    ) -> Vec<(u32, f32)> {
        if strand == Strand::Unstranded {
            let p = self.resolved_signal_1bp(Strand::Plus, polarity, resolution);
            let m = self.resolved_signal_1bp(Strand::Minus, polarity, resolution);
            return sum_sorted_pos_vals(&p, &m);
        }
        let slice = self.resolved_slice_1bp(strand, polarity, resolution);
        slice.to_vec()
    }

    /// Zero-copy borrowed slice version of `resolved_signal_1bp` for `Strand::Plus` or `Strand::Minus`,
    /// returning `None` for `Strand::Unstranded` (which must merge `+` and `-`).
    pub fn resolved_signal_1bp_slice(
        &self,
        strand: Strand,
        polarity: NascentPolarity,
        resolution: NascentResolution,
    ) -> Option<&[(u32, f32)]> {
        if strand == Strand::Unstranded {
            None
        } else {
            Some(self.resolved_slice_1bp(strand, polarity, resolution))
        }
    }

    /// Borrowed slice version of `resolved_signal_1bp` for `Strand::Plus` or `Strand::Minus`.
    pub fn resolved_slice_1bp(
        &self,
        strand: Strand,
        polarity: NascentPolarity,
        resolution: NascentResolution,
    ) -> &[(u32, f32)] {
        match (polarity, strand, resolution) {
            (NascentPolarity::Sense, Strand::Plus, NascentResolution::SingleNt3Prime) => {
                if !self.plus_3p_1bp.is_empty() {
                    &self.plus_3p_1bp
                } else {
                    &self.plus_body_1bp
                }
            }
            (NascentPolarity::Sense, Strand::Minus, NascentResolution::SingleNt3Prime) => {
                if !self.minus_3p_1bp.is_empty() {
                    &self.minus_3p_1bp
                } else {
                    &self.minus_body_1bp
                }
            }
            (NascentPolarity::Sense, Strand::Plus, NascentResolution::FragmentBody) => {
                &self.plus_body_1bp
            }
            (NascentPolarity::Sense, Strand::Minus, NascentResolution::FragmentBody) => {
                &self.minus_body_1bp
            }
            // AntisenseR1 (e.g. PRO-seq): R1 5' end on reverse alignment is RNA 3' active site on + strand.
            (NascentPolarity::AntisenseR1, Strand::Plus, NascentResolution::SingleNt3Prime) => {
                if !self.minus_5p_1bp.is_empty() {
                    &self.minus_5p_1bp
                } else {
                    &self.minus_body_1bp
                }
            }
            (NascentPolarity::AntisenseR1, Strand::Minus, NascentResolution::SingleNt3Prime) => {
                if !self.plus_5p_1bp.is_empty() {
                    &self.plus_5p_1bp
                } else {
                    &self.plus_body_1bp
                }
            }
            (NascentPolarity::AntisenseR1, Strand::Plus, NascentResolution::FragmentBody) => {
                &self.minus_body_1bp
            }
            (NascentPolarity::AntisenseR1, Strand::Minus, NascentResolution::FragmentBody) => {
                &self.plus_body_1bp
            }
            (NascentPolarity::PairedTrack, Strand::Plus, NascentResolution::SingleNt3Prime) => {
                if !self.plus_3p_1bp.is_empty() {
                    &self.plus_3p_1bp
                } else {
                    &self.plus_body_1bp
                }
            }
            (NascentPolarity::PairedTrack, Strand::Minus, NascentResolution::SingleNt3Prime) => {
                if !self.minus_3p_1bp.is_empty() {
                    &self.minus_3p_1bp
                } else {
                    &self.minus_body_1bp
                }
            }
            (NascentPolarity::PairedTrack, Strand::Plus, NascentResolution::FragmentBody) => {
                &self.plus_body_1bp
            }
            (NascentPolarity::PairedTrack, Strand::Minus, NascentResolution::FragmentBody) => {
                &self.minus_body_1bp
            }
            (_, Strand::Unstranded, _) => &[],
        }
    }

    /// Projects raw `5p`/`3p`/`body` 10-bp bins onto genomic `strand` using `NascentPolarity`
    /// and `NascentResolution`, returning consistent 10-bp bin-mean values `(bin_start, mean_val)`.
    pub fn resolved_signal_10bp(
        &self,
        strand: Strand,
        polarity: NascentPolarity,
        resolution: NascentResolution,
    ) -> Vec<(u32, f32)> {
        if strand == Strand::Unstranded {
            let p = self.resolved_signal_10bp(Strand::Plus, polarity, resolution);
            let m = self.resolved_signal_10bp(Strand::Minus, polarity, resolution);
            return sum_sorted_pos_vals(&p, &m);
        }
        let scale = 1.0 / (COARSE_BIN_SIZE as f32);
        match (polarity, strand, resolution) {
            (NascentPolarity::Sense, Strand::Plus, NascentResolution::SingleNt3Prime) => {
                if !self.plus_3p_10bp.is_empty() {
                    self.plus_3p_10bp
                        .iter()
                        .map(|&(b, s)| (b, s * scale))
                        .collect()
                } else {
                    self.plus_body_10bp.clone()
                }
            }
            (NascentPolarity::Sense, Strand::Minus, NascentResolution::SingleNt3Prime) => {
                if !self.minus_3p_10bp.is_empty() {
                    self.minus_3p_10bp
                        .iter()
                        .map(|&(b, s)| (b, s * scale))
                        .collect()
                } else {
                    self.minus_body_10bp.clone()
                }
            }
            (NascentPolarity::Sense, Strand::Plus, NascentResolution::FragmentBody) => {
                self.plus_body_10bp.clone()
            }
            (NascentPolarity::Sense, Strand::Minus, NascentResolution::FragmentBody) => {
                self.minus_body_10bp.clone()
            }
            (NascentPolarity::AntisenseR1, Strand::Plus, NascentResolution::SingleNt3Prime) => {
                if !self.minus_5p_10bp.is_empty() {
                    self.minus_5p_10bp
                        .iter()
                        .map(|&(b, s)| (b, s * scale))
                        .collect()
                } else {
                    self.minus_body_10bp.clone()
                }
            }
            (NascentPolarity::AntisenseR1, Strand::Minus, NascentResolution::SingleNt3Prime) => {
                if !self.plus_5p_10bp.is_empty() {
                    self.plus_5p_10bp
                        .iter()
                        .map(|&(b, s)| (b, s * scale))
                        .collect()
                } else {
                    self.plus_body_10bp.clone()
                }
            }
            (NascentPolarity::AntisenseR1, Strand::Plus, NascentResolution::FragmentBody) => {
                self.minus_body_10bp.clone()
            }
            (NascentPolarity::AntisenseR1, Strand::Minus, NascentResolution::FragmentBody) => {
                self.plus_body_10bp.clone()
            }
            (NascentPolarity::PairedTrack, Strand::Plus, NascentResolution::SingleNt3Prime) => {
                if !self.plus_3p_10bp.is_empty() {
                    self.plus_3p_10bp
                        .iter()
                        .map(|&(b, s)| (b, s * scale))
                        .collect()
                } else {
                    self.plus_body_10bp.clone()
                }
            }
            (NascentPolarity::PairedTrack, Strand::Minus, NascentResolution::SingleNt3Prime) => {
                if !self.minus_3p_10bp.is_empty() {
                    self.minus_3p_10bp
                        .iter()
                        .map(|&(b, s)| (b, s * scale))
                        .collect()
                } else {
                    self.minus_body_10bp.clone()
                }
            }
            (NascentPolarity::PairedTrack, Strand::Plus, NascentResolution::FragmentBody) => {
                self.plus_body_10bp.clone()
            }
            (NascentPolarity::PairedTrack, Strand::Minus, NascentResolution::FragmentBody) => {
                self.minus_body_10bp.clone()
            }
            (_, Strand::Unstranded, _) => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_1bp_pruning_preserves_weak_peaks_below_tile_median() {
        // Construct a point signal exceeding MAX_POINT_1BP_PER_TILE (200_000) where
        // median 10-bp bin sum is 10.0, plus a weak eRNA pause peak with 10-bp bin sum 4.0
        // (> (0.25 * 10.0).max(0.5) = 2.5, yet < old thresh 10.0).
        let mut pts: Vec<(u32, f32)> = Vec::with_capacity(200_500);
        for b in 0..20_010u32 {
            let base = b * 10 + 100;
            for j in 0..10u32 {
                pts.push((base + j, 1.0)); // 10-bp bin sum = 10.0 -> median = 10.0
            }
        }
        // Weak pause peak well separated at 500_000: 10-bp bin sum = 4.0
        for j in 0..4u32 {
            pts.push((500_000 + j, 1.0));
        }
        let (agg_1bp, _bins_10bp) = finalize_point_signal(pts);
        assert!(
            agg_1bp.iter().any(|&(p, _)| p == 500_000),
            "weak 4.0 pause peak must survive soft 1-bp pruning when median=10.0"
        );

        // Similarly for body signal exceeding SPARSE_1BP_BASE_LIMIT (150_000)
        let mut ivs: Vec<(u32, u32, f32)> = vec![(1_000, 160_000, 10.0)];
        ivs.push((500_000, 500_100, 4.0));
        let (body_1bp, _body_10bp) = finalize_body_signal(&ivs);
        assert!(
            body_1bp.iter().any(|&(p, _)| p == 500_050),
            "weak 4.0 body island must survive soft 1-bp pruning when median=10.0"
        );
    }

    #[test]
    fn body_signal_and_active_bins_handle_u32_max_coordinates_without_wrap_or_loop() {
        let ivs = vec![(u32::MAX - 15, u32::MAX, 5.0)];
        let (body_1bp, bins_10bp) = finalize_body_signal(&ivs);
        assert_eq!(body_1bp.len(), 15);
        assert!(!bins_10bp.is_empty());

        let active = expand_active_bins(&bins_10bp, 0.1);
        assert!(active.contains(&((u32::MAX - 1) / COARSE_BIN_SIZE * COARSE_BIN_SIZE)));
    }
}
