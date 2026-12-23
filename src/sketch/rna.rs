//! Per-sample streaming RNA tile builder, RLE compression, and orientation-raw projection.

use crate::sketch::store::SketchStore;
use crate::types::{
    AlignedRead, CrossTileBridge, JunctionKey, JunctionStats, RawJunctionKey, RawOrient,
    SampleTileSketch, Strand, StrandMode, BOUNDARY_BRIDGE_MARGIN, TILE_SIZE,
};
use anyhow::Result;
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap};

const MAX_MATE_BRIDGE_SPAN: u32 = 100_000;
const MAX_PENDING_MATES: usize = 32_768;

pub type RleSeg = (u32, u32, f32);
pub type RlePair = (Vec<RleSeg>, Vec<RleSeg>);
type CrossTilePhasedMap = BTreeMap<(usize, u32), BTreeMap<SmallVec<[RawJunctionKey; 4]>, u32>>;

#[derive(Clone, Debug)]
struct PendingMate {
    is_r1: bool,
    is_rev: bool,
    is_proper: bool,
    chain: SmallVec<[RawJunctionKey; 4]>,
}

#[derive(Clone, Debug)]
struct PendingHashedMate {
    start: u32,
    mate_start: u32,
    is_r1: bool,
    is_rev: bool,
    is_proper: bool,
    chain: SmallVec<[RawJunctionKey; 4]>,
}

#[derive(Default)]
struct RnaTileAccum {
    cov_intervals: [Vec<(u32, u32, f32)>; 4],
    starts_5p: Vec<(u32, RawOrient, f32)>,
    ends_3p: Vec<(u32, RawOrient, f32)>,
    junctions: HashMap<RawJunctionKey, JunctionStats>,
    raw_subpaths: BTreeMap<SmallVec<[RawJunctionKey; 4]>, u32>,
}

/// Per-sample streaming fixed 2 Mb tile builder for RNA-seq alignments.
pub struct RnaTileBuilder {
    sample_idx: usize,
    tiles: BTreeMap<(usize, u32), RnaTileAccum>,
    bridges: BTreeMap<(usize, u32), CrossTileBridge>,
    cross_tile_phased: CrossTilePhasedMap,
    /// QNAME-hashed mate pairing table keyed by `(chrom_id, qname_hash)` for `qname_hash != 0`.
    pending_mates_hashed: HashMap<(usize, u64), PendingHashedMate>,
    /// Deterministic coordinate-ordered index `(chrom_id, start, qname_hash)` for bounded eviction & flushing.
    pending_mates_hashed_order: BTreeMap<(usize, u32, u64), ()>,
    /// Coordinate fallback mate pairing table for synthetic/legacy reads with `qname_hash == 0`.
    pending_mates_coord: BTreeMap<(usize, u32, u32), SmallVec<[PendingMate; 2]>>,
    flushed_before: Option<(usize, u32)>,
    last_pos: Option<(usize, u32)>,
}

impl RnaTileBuilder {
    pub fn new(sample_idx: usize) -> Self {
        Self {
            sample_idx,
            tiles: BTreeMap::new(),
            bridges: BTreeMap::new(),
            cross_tile_phased: BTreeMap::new(),
            pending_mates_hashed: HashMap::new(),
            pending_mates_hashed_order: BTreeMap::new(),
            pending_mates_coord: BTreeMap::new(),
            flushed_before: None,
            last_pos: None,
        }
    }

    #[inline]
    pub fn sample_idx(&self) -> usize {
        self.sample_idx
    }

    /// Streams a coordinate-sorted read and automatically flushes completed tiles into `store`
    /// once `read` advances past their `[k * TILE_SIZE, (k+1) * TILE_SIZE)` window.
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

    /// Ingests one `AlignedRead` in orientation-raw form without requiring finalized calibration.
    pub fn ingest_read(&mut self, read: &AlignedRead) {
        let chrom_id = read.chrom_id;
        let cur_tile = read.start / TILE_SIZE;
        self.last_pos = Some((chrom_id, cur_tile));

        let w = read.weight();
        let orient = read.raw_orient;
        let orient_idx = orient.as_index();

        if read.start < read.end {
            // Split alignment blocks across TILE_SIZE boundaries.
            if read.blocks.is_empty() {
                self.push_cov_interval(chrom_id, read.start, read.end, orient_idx, w);
            } else {
                for &(bs, be) in &read.blocks {
                    if bs < be {
                        self.push_cov_interval(chrom_id, bs, be, orient_idx, w);
                    }
                }
            }

            // Record 5'-left and 3'-right read endpoints into their respective tiles.
            let t_left = read.start / TILE_SIZE;
            self.tiles
                .entry((chrom_id, t_left))
                .or_default()
                .starts_5p
                .push((read.start, orient, w));

            let right_base = read.end - 1;
            let t_right = right_base / TILE_SIZE;
            self.tiles
                .entry((chrom_id, t_right))
                .or_default()
                .ends_3p
                .push((right_base, orient, w));

            // Record coverage bridges across tile boundaries and within BOUNDARY_BRIDGE_MARGIN.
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
        }

        // Record splice junctions into the donor's tile and track multi-junction chains.
        let mut chain: SmallVec<[RawJunctionKey; 4]> = SmallVec::new();
        for (i, &(donor, acceptor)) in read.introns.iter().enumerate() {
            if donor >= acceptor {
                continue;
            }
            let key = RawJunctionKey {
                donor,
                acceptor,
                xs_strand: read.xs_strand,
            };
            let t_donor = donor / TILE_SIZE;
            let t_acc = acceptor / TILE_SIZE;

            let lo = read.left_overhangs.get(i).copied().unwrap_or(0);
            let ro = read.right_overhangs.get(i).copied().unwrap_or(0);
            let min_ovh = lo.min(ro);
            let ovh_bin = overhang_bucket(min_ovh);

            let tile_acc = self.tiles.entry((chrom_id, t_donor)).or_default();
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

            chain.push(key);
        }

        if chain.len() > 1 {
            chain.sort_unstable();
            chain.dedup();
        }

        self.process_phased_chain(read, chain);
    }

    fn process_phased_chain(&mut self, read: &AlignedRead, chain: SmallVec<[RawJunctionKey; 4]>) {
        if read.is_secondary {
            return;
        }
        self.evict_stale_pending_mates(read.chrom_id, read.start);

        let is_r1 = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R1Rev);
        let is_rev = matches!(read.raw_orient, RawOrient::R1Rev | RawOrient::R2Rev);

        // Allow both proper pairs AND same-chromosome convergent mates within MAX_MATE_BRIDGE_SPAN
        // (recovering long-intron mate pairs whose aligner cleared FLAGS::PROPERLY_SEGMENTED).
        if read.is_paired && read.mate_chrom_id == Some(read.chrom_id) {
            if let Some(mate_start) = read.mate_start {
                let dist = read.start.abs_diff(mate_start);
                let convergent_ok =
                    read.is_proper_pair || is_convergent_mate_candidate(read.start, mate_start, is_rev);

                if dist <= MAX_MATE_BRIDGE_SPAN && convergent_ok {
                    if read.qname_hash != 0 {
                        let hkey = (read.chrom_id, read.qname_hash);
                        if let Some(existing) = self.pending_mates_hashed.get(&hkey) {
                            let orient_compat = existing.is_r1 != is_r1
                                && (existing.is_proper
                                    || read.is_proper_pair
                                    || existing.is_rev != is_rev);
                            if orient_compat {
                                let mate = self.pending_mates_hashed.remove(&hkey).unwrap();
                                self.pending_mates_hashed_order.remove(&(
                                    read.chrom_id,
                                    mate.start,
                                    read.qname_hash,
                                ));
                                self.merge_and_record_mate_chains(read.chrom_id, mate.chain, chain);
                                return;
                            }
                        }

                        // Buffer only if this read precedes its mate (or ties) and carries junctions.
                        if read.start <= mate_start && !chain.is_empty() {
                            if self.pending_mates_hashed.len() >= MAX_PENDING_MATES {
                                if let Some((&(oc, ostart, ohash), _)) =
                                    self.pending_mates_hashed_order.iter().next()
                                {
                                    self.pending_mates_hashed_order
                                        .remove(&(oc, ostart, ohash));
                                    if let Some(evicted) =
                                        self.pending_mates_hashed.remove(&(oc, ohash))
                                    {
                                        if evicted.chain.len() >= 2 {
                                            self.record_phased_chain(oc, evicted.chain);
                                        }
                                    }
                                }
                            }
                            if let Some(prev) = self.pending_mates_hashed.insert(
                                hkey,
                                PendingHashedMate {
                                    start: read.start,
                                    mate_start,
                                    is_r1,
                                    is_rev,
                                    is_proper: read.is_proper_pair,
                                    chain,
                                },
                            ) {
                                self.pending_mates_hashed_order.remove(&(
                                    read.chrom_id,
                                    prev.start,
                                    read.qname_hash,
                                ));
                                if prev.chain.len() >= 2 {
                                    self.record_phased_chain(read.chrom_id, prev.chain);
                                }
                            }
                            self.pending_mates_hashed_order.insert(
                                (read.chrom_id, read.start, read.qname_hash),
                                (),
                            );
                            return;
                        }
                    } else {
                        // Legacy coordinate fallback when qname_hash == 0 (synthetic unit tests).
                        let left = read.start.min(mate_start);
                        let right = read.start.max(mate_start);
                        let key = (read.chrom_id, left, right);

                        if let Some(slot) = self.pending_mates_coord.get_mut(&key) {
                            if let Some(pos) = slot.iter().position(|pm| {
                                pm.is_r1 != is_r1
                                    && (pm.is_proper || read.is_proper_pair || pm.is_rev != is_rev)
                            }) {
                                let mate = slot.swap_remove(pos);
                                if slot.is_empty() {
                                    self.pending_mates_coord.remove(&key);
                                }
                                self.merge_and_record_mate_chains(read.chrom_id, mate.chain, chain);
                                return;
                            }
                        }

                        if read.start <= mate_start && !chain.is_empty() {
                            if self.pending_mates_coord.len() >= MAX_PENDING_MATES {
                                if let Some((&oldest_key, _)) =
                                    self.pending_mates_coord.iter().next()
                                {
                                    if let Some(evicted) =
                                        self.pending_mates_coord.remove(&oldest_key)
                                    {
                                        for pm in evicted {
                                            if pm.chain.len() >= 2 {
                                                self.record_phased_chain(oldest_key.0, pm.chain);
                                            }
                                        }
                                    }
                                }
                            }
                            self.pending_mates_coord.entry(key).or_default().push(
                                PendingMate {
                                    is_r1,
                                    is_rev,
                                    is_proper: read.is_proper_pair,
                                    chain,
                                },
                            );
                            return;
                        }
                    }
                }
            }
        }

        if chain.len() >= 2 {
            self.record_phased_chain(read.chrom_id, chain);
        }
    }

    fn merge_and_record_mate_chains(
        &mut self,
        chrom_id: usize,
        mate_chain: SmallVec<[RawJunctionKey; 4]>,
        read_chain: SmallVec<[RawJunctionKey; 4]>,
    ) {
        let mut merged = mate_chain.clone();
        merged.extend(read_chain.iter().copied());
        merged.sort_unstable();
        merged.dedup();
        if merged.len() >= 2 {
            // Preserve both adjacent and non-adjacent mate pairs while rejecting mutually
            // overlapping introns (impossible on a single RNA molecule).
            let valid_monotonic = merged.windows(2).all(|w| w[0].acceptor <= w[1].donor);
            if valid_monotonic {
                let t_first = merged[0].donor / TILE_SIZE;
                let t_last = merged.last().unwrap().acceptor / TILE_SIZE;
                for t in (t_first + 1)..=t_last {
                    self.record_bridge(chrom_id, t * TILE_SIZE, true, false);
                }
                self.record_phased_chain(chrom_id, merged);
                return;
            }
        }
        if mate_chain.len() >= 2 {
            self.record_phased_chain(chrom_id, mate_chain);
        }
        if read_chain.len() >= 2 {
            self.record_phased_chain(chrom_id, read_chain);
        }
    }

    fn evict_stale_pending_mates(&mut self, chrom_id: usize, read_start: u32) {
        let cutoff = read_start.saturating_sub(MAX_MATE_BRIDGE_SPAN);

        let mut stale_hashed = Vec::new();
        for &ok @ (c, start, _hash) in self.pending_mates_hashed_order.keys() {
            if c < chrom_id || (c == chrom_id && start < cutoff) {
                stale_hashed.push(ok);
            } else if c > chrom_id || start >= cutoff {
                break;
            }
        }
        for ok @ (c, _start, hash) in stale_hashed {
            self.pending_mates_hashed_order.remove(&ok);
            if let Some(evicted) = self.pending_mates_hashed.remove(&(c, hash)) {
                if evicted.chain.len() >= 2 {
                    self.record_phased_chain(c, evicted.chain);
                }
            }
        }

        let mut stale_keys = Vec::new();
        for &k @ (c, left, _right) in self.pending_mates_coord.keys() {
            if c < chrom_id || (c == chrom_id && left < cutoff) {
                stale_keys.push(k);
            } else if c > chrom_id || left >= cutoff {
                break;
            }
        }
        for k in stale_keys {
            if let Some(evicted) = self.pending_mates_coord.remove(&k) {
                for pm in evicted {
                    if pm.chain.len() >= 2 {
                        self.record_phased_chain(k.0, pm.chain);
                    }
                }
            }
        }
    }

    fn record_phased_chain(&mut self, chrom_id: usize, chain: SmallVec<[RawJunctionKey; 4]>) {
        if chain.len() < 2 {
            return;
        }
        let t0 = chain[0].donor / TILE_SIZE;
        let same_tile = chain.iter().all(|j| j.donor / TILE_SIZE == t0);
        let tile_already_flushed = self
            .flushed_before
            .map(|fb| (chrom_id, t0) < fb)
            .unwrap_or(false);
        if same_tile && !tile_already_flushed {
            let acc = self.tiles.entry((chrom_id, t0)).or_default();
            *acc.raw_subpaths.entry(chain).or_insert(0) += 1;
        } else {
            let map = self.cross_tile_phased.entry((chrom_id, t0)).or_default();
            *map.entry(chain).or_insert(0) += 1;
        }
    }

    #[inline]
    fn push_cov_interval(
        &mut self,
        chrom_id: usize,
        start: u32,
        end: u32,
        orient_idx: usize,
        weight: f32,
    ) {
        let t_start = start / TILE_SIZE;
        let t_end = (end - 1) / TILE_SIZE;
        for t in t_start..=t_end {
            let ts = t * TILE_SIZE;
            let te = ts.saturating_add(TILE_SIZE);
            let s = start.max(ts);
            let e = end.min(te);
            if s < e {
                self.tiles.entry((chrom_id, t)).or_default().cov_intervals[orient_idx]
                    .push((s, e, weight));
            }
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

    /// Finalizes and flushes all tiles strictly preceding `(chrom_id, tile_idx)` into `store`.
    pub fn flush_before(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        store: &mut SketchStore,
    ) -> Result<()> {
        // Flush stale pending mates before finalizing tiles so no phased chains are lost.
        let cutoff_pos = tile_idx.saturating_mul(TILE_SIZE);

        let mut flush_hashed_keys = Vec::new();
        for &ok @ (c, start, hash) in self.pending_mates_hashed_order.keys() {
            if c > chrom_id || (c == chrom_id && start >= cutoff_pos) {
                break;
            }
            let ready = if c < chrom_id {
                true
            } else {
                self.pending_mates_hashed
                    .get(&(c, hash))
                    .map(|pm| pm.mate_start < cutoff_pos)
                    .unwrap_or(true)
            };
            if ready {
                flush_hashed_keys.push(ok);
            }
        }
        for ok @ (c, _start, hash) in flush_hashed_keys {
            self.pending_mates_hashed_order.remove(&ok);
            if let Some(evicted) = self.pending_mates_hashed.remove(&(c, hash)) {
                if evicted.chain.len() >= 2 {
                    self.record_phased_chain(c, evicted.chain);
                }
            }
        }

        let mut flush_mate_keys = Vec::new();
        for &k @ (c, left, right) in self.pending_mates_coord.keys() {
            if c < chrom_id || (c == chrom_id && right < cutoff_pos && left < cutoff_pos) {
                flush_mate_keys.push(k);
            } else if c > chrom_id {
                break;
            }
        }
        for k in flush_mate_keys {
            if let Some(evicted) = self.pending_mates_coord.remove(&k) {
                for pm in evicted {
                    if pm.chain.len() >= 2 {
                        self.record_phased_chain(k.0, pm.chain);
                    }
                }
            }
        }

        let keys_to_flush: Vec<(usize, u32)> = self
            .tiles
            .keys()
            .copied()
            .take_while(|&k| k < (chrom_id, tile_idx))
            .collect();

        for (c, t) in keys_to_flush {
            if let Some(accum) = self.tiles.remove(&(c, t)) {
                let sketch = finalize_rna_tile(accum);
                store.insert_rna_sample_tile(c, t, self.sample_idx, sketch)?;
            }
            if let Some(cross) = self.cross_tile_phased.remove(&(c, t)) {
                for (chain, cnt) in cross {
                    store.insert_cross_tile_phased(c, self.sample_idx, chain, cnt);
                }
            }
        }

        let new_fb = (chrom_id, tile_idx);
        self.flushed_before = Some(match self.flushed_before {
            Some(prev) if prev > new_fb => prev,
            _ => new_fb,
        });

        let bridge_cutoff = (chrom_id, cutoff_pos);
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

    fn drain_all_pending_mates(&mut self) {
        let hashed_order = std::mem::take(&mut self.pending_mates_hashed_order);
        let mut hashed_map = std::mem::take(&mut self.pending_mates_hashed);
        for (c, _start, hash) in hashed_order.into_keys() {
            if let Some(evicted) = hashed_map.remove(&(c, hash)) {
                if evicted.chain.len() >= 2 {
                    self.record_phased_chain(c, evicted.chain);
                }
            }
        }

        let pending_coord = std::mem::take(&mut self.pending_mates_coord);
        for ((c, _, _), list) in pending_coord {
            for pm in list {
                if pm.chain.len() >= 2 {
                    self.record_phased_chain(c, pm.chain);
                }
            }
        }
    }

    /// Finalizes all remaining tiles, cross-tile phased subpaths, and bridges into `store`.
    pub fn finish_into_store(mut self, store: &mut SketchStore) -> Result<()> {
        self.drain_all_pending_mates();

        let tiles = std::mem::take(&mut self.tiles);
        for ((c, t), accum) in tiles {
            let sketch = finalize_rna_tile(accum);
            store.insert_rna_sample_tile(c, t, self.sample_idx, sketch)?;
        }

        let cross = std::mem::take(&mut self.cross_tile_phased);
        for ((c, _), map) in cross {
            for (chain, cnt) in map {
                store.insert_cross_tile_phased(c, self.sample_idx, chain, cnt);
            }
        }

        let bridges = std::mem::take(&mut self.bridges);
        for (_, b) in bridges {
            store.insert_bridge(b);
        }

        Ok(())
    }

    /// Standalone finalization returning `(chrom_id, tile_idx, SampleTileSketch)` and bridges.
    pub fn finish(mut self) -> (Vec<(usize, u32, SampleTileSketch)>, Vec<CrossTileBridge>) {
        self.drain_all_pending_mates();

        let tiles = std::mem::take(&mut self.tiles);
        let out_tiles = tiles
            .into_iter()
            .map(|((c, t), acc)| (c, t, finalize_rna_tile(acc)))
            .collect();
        let out_bridges = self.bridges.into_values().collect();
        (out_tiles, out_bridges)
    }
}

/// Checks whether a read and its same-chromosome mate position are consistent with standard
/// convergent FR orientation (left mate forward, right mate reverse).
#[inline]
fn is_convergent_mate_candidate(read_start: u32, mate_start: u32, is_rev: bool) -> bool {
    if read_start < mate_start {
        !is_rev
    } else if read_start > mate_start {
        is_rev
    } else {
        true
    }
}

fn finalize_rna_tile(accum: RnaTileAccum) -> SampleTileSketch {
    let mut cov_rle: [Vec<(u32, u32, f32)>; 4] = Default::default();
    for (idx, intervals) in accum.cov_intervals.into_iter().enumerate() {
        cov_rle[idx] = compress_intervals_to_rle(&intervals);
        cov_rle[idx].shrink_to_fit();
    }

    let mut starts_5p = aggregate_read_ends(accum.starts_5p);
    starts_5p.shrink_to_fit();

    let mut ends_3p = aggregate_read_ends(accum.ends_3p);
    ends_3p.shrink_to_fit();

    let mut junctions: Vec<(RawJunctionKey, JunctionStats)> = accum.junctions.into_iter().collect();
    junctions.sort_unstable_by_key(|a| a.0);
    junctions.shrink_to_fit();

    let mut phased_subpaths: Vec<(SmallVec<[u32; 4]>, u32)> = Vec::new();
    if !accum.raw_subpaths.is_empty() && !junctions.is_empty() {
        let mut agg: BTreeMap<SmallVec<[u32; 4]>, u32> = BTreeMap::new();
        for (raw_chain, cnt) in accum.raw_subpaths {
            let mut idx_chain: SmallVec<[u32; 4]> = SmallVec::with_capacity(raw_chain.len());
            let mut ok = true;
            for rk in raw_chain {
                if let Ok(pos) = junctions.binary_search_by(|(k, _)| k.cmp(&rk)) {
                    idx_chain.push(pos as u32);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && idx_chain.len() >= 2 {
                *agg.entry(idx_chain).or_insert(0) += cnt;
            }
        }
        phased_subpaths = agg.into_iter().collect();
        phased_subpaths.shrink_to_fit();
    }

    SampleTileSketch {
        cov_rle,
        starts_5p,
        ends_3p,
        junctions,
        phased_subpaths,
    }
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

fn aggregate_read_ends(mut raw: Vec<(u32, RawOrient, f32)>) -> Vec<(u32, RawOrient, f32)> {
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable_by_key(|a| (a.0, a.1));
    let mut out: Vec<(u32, RawOrient, f32)> = Vec::with_capacity(raw.len());
    for (pos, orient, cnt) in raw {
        if cnt <= 0.0 {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.0 == pos && last.1 == orient {
                last.2 += cnt;
                continue;
            }
        }
        out.push((pos, orient, cnt));
    }
    out
}

/// Compresses arbitrary overlapping weighted intervals `[start, end, weight)` into a sorted,
/// non-overlapping RLE vector where adjacent segments with identical depths coalesce cleanly.
pub fn compress_intervals_to_rle(intervals: &[(u32, u32, f32)]) -> Vec<(u32, u32, f32)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    let mut events: Vec<(u32, i8, f64)> = Vec::with_capacity(intervals.len() * 2);
    for &(s, e, w) in intervals {
        if s < e && w > 0.0 && w.is_finite() {
            events.push((s, 1, w as f64));
            events.push((e, -1, -(w as f64)));
        }
    }
    sweep_events_to_rle(events)
}

/// Sums multiple sorted non-overlapping RLE slices into a single coalesced RLE vector.
pub fn sum_rle_slices(slices: &[&[(u32, u32, f32)]]) -> Vec<(u32, u32, f32)> {
    let total_len: usize = slices.iter().map(|s| s.len()).sum();
    if total_len == 0 {
        return Vec::new();
    }
    let mut events: Vec<(u32, i8, f64)> = Vec::with_capacity(total_len * 2);
    for slice in slices {
        for &(s, e, w) in *slice {
            if s < e && w > 0.0 && w.is_finite() {
                events.push((s, 1, w as f64));
                events.push((e, -1, -(w as f64)));
            }
        }
    }
    sweep_events_to_rle(events)
}

fn sweep_events_to_rle(mut events: Vec<(u32, i8, f64)>) -> Vec<(u32, u32, f32)> {
    if events.is_empty() {
        return Vec::new();
    }
    events.sort_unstable_by_key(|a| a.0);

    let mut out: Vec<(u32, u32, f32)> = Vec::new();
    let mut active_count: i64 = 0;
    let mut depth: f64 = 0.0;
    let mut i = 0;

    while i < events.len() {
        let pos = events[i].0;
        while i < events.len() && events[i].0 == pos {
            active_count += events[i].1 as i64;
            depth += events[i].2;
            i += 1;
        }
        if active_count <= 0 {
            active_count = 0;
            depth = 0.0;
        }
        if i < events.len() && active_count > 0 && depth > 1e-7 {
            let next_pos = events[i].0;
            if pos < next_pos {
                let d32 = depth as f32;
                if let Some(last) = out.last_mut() {
                    if last.1 == pos && (last.2 - d32).abs() <= 1e-6 {
                        last.1 = next_pos;
                        continue;
                    }
                }
                out.push((pos, next_pos, d32));
            }
        }
    }

    out
}

/// Concatenates sorted disjoint RLE intervals (`src` starts at or after `dst`'s last end),
/// coalescing adjacent equal-depth segments across tile boundaries.
pub fn concat_coalesce_rle(dst: &mut Vec<(u32, u32, f32)>, src: &[(u32, u32, f32)]) {
    for &(s, e, d) in src {
        if s >= e || d <= 0.0 {
            continue;
        }
        if let Some(last) = dst.last_mut() {
            if last.1 == s && (last.2 - d).abs() <= 1e-6 {
                last.1 = e;
                continue;
            }
        }
        dst.push((s, e, d));
    }
}

/// Merges two sorted `(pos, RawOrient, count)` slices.
pub fn merge_sorted_read_ends(dst: &mut Vec<(u32, RawOrient, f32)>, src: &[(u32, RawOrient, f32)]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    let need_sort = dst.last().map(|x| (x.0, x.1)) >= src.first().map(|x| (x.0, x.1));
    dst.extend_from_slice(src);
    if need_sort {
        let taken = std::mem::take(dst);
        *dst = aggregate_read_ends(taken);
    }
}

// ---------------------------------------------------------------------------
// Orientation-Raw -> Genomic Strand Projection Helpers (Pass 2)
// ---------------------------------------------------------------------------

impl SampleTileSketch {
    /// Projects `cov_rle` from `RawOrient` into `(sense_cov_rle, antisense_cov_rle)` for `strand`
    /// under `mode`. For `StrandMode::Unstranded`, `sense` receives total coverage and
    /// `antisense` is empty.
    pub fn sense_antisense_cov_rle(&self, strand: Strand, mode: StrandMode) -> RlePair {
        if mode == StrandMode::Unstranded || strand == Strand::Unstranded {
            let all = sum_rle_slices(&[
                &self.cov_rle[0],
                &self.cov_rle[1],
                &self.cov_rle[2],
                &self.cov_rle[3],
            ]);
            return (all, Vec::new());
        }

        let mut sense_slices: SmallVec<[&[RleSeg]; 2]> = SmallVec::new();
        let mut anti_slices: SmallVec<[&[RleSeg]; 2]> = SmallVec::new();
        for (idx, rle) in self.cov_rle.iter().enumerate() {
            let orient = RawOrient::from_index(idx).unwrap();
            if orient.resolve_strand(mode) == strand {
                sense_slices.push(rle);
            } else {
                anti_slices.push(rle);
            }
        }
        (sum_rle_slices(&sense_slices), sum_rle_slices(&anti_slices))
    }

    /// Projects `cov_rle` for a single target `strand` under `mode`.
    pub fn strand_cov_rle(&self, strand: Strand, mode: StrandMode) -> Vec<(u32, u32, f32)> {
        if mode == StrandMode::Unstranded {
            return sum_rle_slices(&[
                &self.cov_rle[0],
                &self.cov_rle[1],
                &self.cov_rle[2],
                &self.cov_rle[3],
            ]);
        }
        let mut slices: SmallVec<[&[RleSeg]; 4]> = SmallVec::new();
        for (idx, rle) in self.cov_rle.iter().enumerate() {
            let orient = RawOrient::from_index(idx).unwrap();
            if orient.resolve_strand(mode) == strand {
                slices.push(rle);
            }
        }
        sum_rle_slices(&slices)
    }

    /// Projects raw read-start / read-end positions into biological 5'-start positions `(pos, count)`
    /// on `strand` under `mode`.
    pub fn resolved_starts_5p(&self, strand: Strand, mode: StrandMode) -> Vec<(u32, f32)> {
        let src = match strand {
            Strand::Plus | Strand::Unstranded => &self.starts_5p,
            Strand::Minus => &self.ends_3p,
        };
        project_read_ends(src, strand, mode)
    }

    /// Projects raw read-start / read-end positions into biological 3'-end positions `(pos, count)`
    /// on `strand` under `mode`.
    pub fn resolved_ends_3p(&self, strand: Strand, mode: StrandMode) -> Vec<(u32, f32)> {
        let src = match strand {
            Strand::Plus | Strand::Unstranded => &self.ends_3p,
            Strand::Minus => &self.starts_5p,
        };
        project_read_ends(src, strand, mode)
    }

    /// Projects raw splice junctions into strand-resolved `JunctionKey` entries, merging any
    /// duplicate keys and sorting deterministically by `JunctionKey`.
    pub fn resolved_junctions(&self, mode: StrandMode) -> Vec<(JunctionKey, JunctionStats)> {
        if self.junctions.is_empty() {
            return Vec::new();
        }
        let mut map: BTreeMap<JunctionKey, JunctionStats> = BTreeMap::new();
        for (raw_key, stats) in &self.junctions {
            let strand = resolve_junction_strand(raw_key, stats, mode);
            let jk = JunctionKey {
                donor: raw_key.donor,
                acceptor: raw_key.acceptor,
                strand,
            };
            map.entry(jk)
                .and_modify(|existing| existing.merge(stats))
                .or_insert_with(|| stats.clone());
        }
        map.into_iter().collect()
    }
}

fn project_read_ends(
    src: &[(u32, RawOrient, f32)],
    target_strand: Strand,
    mode: StrandMode,
) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = Vec::new();
    for &(pos, orient, cnt) in src {
        if cnt <= 0.0 {
            continue;
        }
        let keep = match mode {
            StrandMode::Unstranded => true,
            _ => {
                if target_strand == Strand::Unstranded {
                    true
                } else {
                    orient.resolve_strand(mode) == target_strand
                }
            }
        };
        if !keep {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.0 == pos {
                last.1 += cnt;
                continue;
            }
        }
        out.push((pos, cnt));
    }
    out
}

fn resolve_junction_strand(
    raw_key: &RawJunctionKey,
    stats: &JunctionStats,
    mode: StrandMode,
) -> Strand {
    if mode == StrandMode::Unstranded {
        return raw_key.xs_strand.unwrap_or(Strand::Unstranded);
    }
    let mut plus_wt = 0.0f32;
    let mut minus_wt = 0.0f32;
    for (idx, &wt) in stats.orient_counts.iter().enumerate() {
        if wt > 0.0 {
            match RawOrient::from_index(idx).unwrap().resolve_strand(mode) {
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
        raw_key.xs_strand.unwrap_or(Strand::Unstranded)
    }
}
