//! Per-sample streaming RNA tile builder, RLE compression, and orientation-raw projection.

use crate::sketch::store::SketchStore;
use crate::types::{
    unpack_snv_call, AlignedRead, CrossTileBridge, FastHashMap, JunctionKey, JunctionStats,
    RawJunctionKey, RawOrient, SampleTileSketch, Strand, StrandMode, TileSnvJuncLink,
    TileSnvPairLink, TileSnvSite, BOUNDARY_BRIDGE_MARGIN, TILE_SIZE,
};
use anyhow::Result;
use smallvec::SmallVec;
use std::collections::{BTreeMap, VecDeque};

const MAX_MATE_BRIDGE_SPAN: u32 = 100_000;
const MAX_PENDING_MATES: usize = 32_768;
const SNV_INTERIOR_MARGIN_U32: u32 = 4;
const MAX_UNSPLICED_FRAG_SPAN: u32 = 1_500;
const FRAG_SPAN_END_TRIM_BP: u32 = 20;
const FRAG_SPAN_BIN_BP: u32 = 10;
const MIN_RNA_POLYA_SOFTCLIP_BP: u16 = 6;

pub type RleSeg = (u32, u32, f32);
pub type RlePair = (Vec<RleSeg>, Vec<RleSeg>);
type CrossTilePhasedMap = BTreeMap<(usize, u32), BTreeMap<SmallVec<[RawJunctionKey; 4]>, u32>>;

/// Opaque unfinalized RNA tile accumulator extracted cleanly outside `SketchStore`.
pub struct RawRnaTile {
    pub chrom_id: usize,
    pub tile_idx: u32,
    accum: RnaTileAccum,
}

impl RawRnaTile {
    pub fn finalize(self) -> (usize, u32, SampleTileSketch) {
        (self.chrom_id, self.tile_idx, finalize_rna_tile(self.accum))
    }

    pub fn finalize_into_concurrent(self, sample_idx: usize, store: &SketchStore) -> Result<()> {
        let sketch = finalize_rna_tile(self.accum);
        store.insert_rna_sample_tile_concurrent(self.chrom_id, self.tile_idx, sample_idx, sketch)
    }
}

/// Unfinalized RNA tile batch plus bridges/cross-tile subpaths for optional worker offloading.
pub struct RawRnaFlush {
    pub sample_idx: usize,
    pub tiles: Vec<RawRnaTile>,
    pub cross_tile_phased: Vec<(usize, SmallVec<[RawJunctionKey; 4]>, u32)>,
    pub bridges: Vec<CrossTileBridge>,
}

impl RawRnaFlush {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty() && self.cross_tile_phased.is_empty() && self.bridges.is_empty()
    }

    pub fn insert_metadata_concurrent(&mut self, store: &SketchStore) {
        for (c, chain, cnt) in self.cross_tile_phased.drain(..) {
            store.insert_cross_tile_phased_concurrent(c, self.sample_idx, chain, cnt);
        }
        for b in self.bridges.drain(..) {
            store.insert_bridge_concurrent(b);
        }
    }
}

/// Pre-finalized RNA tiles, bridges, and cross-tile phased subpaths produced outside any `SketchStore` lock.
pub struct PreparedRnaFlush {
    pub sample_idx: usize,
    pub tiles: Vec<(usize, u32, SampleTileSketch)>,
    pub cross_tile_phased: Vec<(usize, SmallVec<[RawJunctionKey; 4]>, u32)>,
    pub bridges: Vec<CrossTileBridge>,
}

impl PreparedRnaFlush {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty() && self.cross_tile_phased.is_empty() && self.bridges.is_empty()
    }

    pub fn insert_into(self, store: &mut SketchStore) -> Result<()> {
        self.insert_into_concurrent(store)
    }

    pub fn insert_into_concurrent(self, store: &SketchStore) -> Result<()> {
        for (c, t, sketch) in self.tiles {
            store.insert_rna_sample_tile_concurrent(c, t, self.sample_idx, sketch)?;
        }
        for (c, chain, cnt) in self.cross_tile_phased {
            store.insert_cross_tile_phased_concurrent(c, self.sample_idx, chain, cnt);
        }
        for b in self.bridges {
            store.insert_bridge_concurrent(b);
        }
        Ok(())
    }
}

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

#[derive(Clone, Copy, Debug)]
struct SnvAltAccum {
    ref_base: u8,
    alt_counts: [u32; 4],
    ambig_cnt: u32,
    min_qoff: u16,
    max_qoff: u16,
}

#[derive(Clone, Copy, Debug)]
struct SnvFragRecord {
    min_pos: u32,
    max_pos: u32,
    block_off: u32,
    junc_off: u32,
    call_off: u32,
    block_len: u16,
    junc_len: u16,
    call_len: u16,
}

#[derive(Default)]
struct SnvFragArena {
    frags: Vec<SnvFragRecord>,
    blocks: Vec<(u32, u32)>,
    juncs: Vec<RawJunctionKey>,
    call_pos: Vec<u32>,
    call_code: Vec<u8>,
}

impl SnvFragArena {
    #[inline]
    fn push_frag(&mut self, blocks: &[(u32, u32)], juncs: &[RawJunctionKey], calls: &[(u32, u8)]) {
        if blocks.is_empty() {
            return;
        }
        let min_pos = blocks.first().unwrap().0;
        let max_pos = blocks.last().unwrap().1;
        let Ok(block_off) = u32::try_from(self.blocks.len()) else {
            return;
        };
        let Ok(junc_off) = u32::try_from(self.juncs.len()) else {
            return;
        };
        let Ok(call_off) = u32::try_from(self.call_pos.len()) else {
            return;
        };
        let block_len = blocks.len().min(u16::MAX as usize) as u16;
        let junc_len = juncs.len().min(u16::MAX as usize) as u16;
        let call_len = calls.len().min(u16::MAX as usize) as u16;
        self.blocks.extend_from_slice(&blocks[..block_len as usize]);
        self.juncs.extend_from_slice(&juncs[..junc_len as usize]);
        for &(p, c) in &calls[..call_len as usize] {
            self.call_pos.push(p);
            self.call_code.push(c);
        }
        self.frags.push(SnvFragRecord {
            min_pos,
            max_pos,
            block_off,
            junc_off,
            call_off,
            block_len,
            junc_len,
            call_len,
        });
    }
}

#[derive(Clone, Debug)]
struct RichPendingSnvMate {
    blocks: SmallVec<[(u32, u32); 4]>,
    juncs: SmallVec<[RawJunctionKey; 2]>,
    calls: SmallVec<[(u32, u8); 2]>,
}

#[derive(Clone, Debug)]
enum PendingSnvPayload {
    /// Compact fast path (~85% of left mates): single unspliced interior interval, 0 juncs, 0 calls.
    UnsplicedRef(u32, u32),
    /// Spliced or alt-carrying left mate boxed out-of-line so hash-table entries stay tiny (32B).
    Rich(Box<RichPendingSnvMate>),
}

#[derive(Clone, Debug)]
struct PendingSnvMate {
    start: u32,
    mate_start: u32,
    is_r1: bool,
    is_rev: bool,
    is_proper: bool,
    payload: PendingSnvPayload,
}

#[derive(Default)]
struct RnaTileAccum {
    cov_intervals: [Vec<(u32, u32, f32)>; 4],
    frag_span_intervals: [Vec<(u32, u32, f32)>; 4],
    polya_clips_plus: Vec<(u32, RawOrient, f32)>,
    polya_clips_minus: Vec<(u32, RawOrient, f32)>,
    starts_5p: Vec<(u32, RawOrient, f32)>,
    ends_3p: Vec<(u32, RawOrient, f32)>,
    junctions: FastHashMap<RawJunctionKey, JunctionStats>,
    raw_subpaths: FastHashMap<SmallVec<[RawJunctionKey; 4]>, u32>,
    snv_alt_stats: FastHashMap<u32, SnvAltAccum>,
    snv_frags: SnvFragArena,
}

/// Per-sample streaming fixed 2 Mb tile builder for RNA-seq alignments.
pub struct RnaTileBuilder {
    sample_idx: usize,
    snv_phasing: bool,
    cur_key: Option<(usize, u32)>,
    cur_tile: RnaTileAccum,
    tiles: BTreeMap<(usize, u32), RnaTileAccum>,
    bridges: BTreeMap<(usize, u32), CrossTileBridge>,
    cross_tile_phased: CrossTilePhasedMap,
    /// QNAME-hashed mate pairing table keyed by `(chrom_id, qname_hash)` for `qname_hash != 0`.
    pending_mates_hashed: FastHashMap<(usize, u64), PendingHashedMate>,
    /// Deterministic coordinate-ordered index `(chrom_id, start, qname_hash)` for bounded eviction & flushing.
    pending_mates_hashed_order: BTreeMap<(usize, u32, u64), ()>,
    /// Conservative lower bound on `(chrom_id, start)` in `pending_mates_hashed_order`.
    min_pending_hashed: Option<(usize, u32)>,
    /// Coordinate fallback mate pairing table for synthetic/legacy reads with `qname_hash == 0`.
    pending_mates_coord: BTreeMap<(usize, u32, u32), SmallVec<[PendingMate; 2]>>,
    /// Separate bounded mate pairing table for SNV haplotype phasing (unused when `snv_phasing == false`).
    pending_snv_mates: FastHashMap<(usize, u64), PendingSnvMate>,
    /// O(1) coordinate-ordered FIFO queue `(chrom_id, start, qname_hash)` with lazy deletion.
    pending_snv_mates_order: VecDeque<(usize, u32, u64)>,
    pending_snv_prune_at: usize,
    min_pending_snv: Option<(usize, u32)>,
    flushed_before: Option<(usize, u32)>,
    last_pos: Option<(usize, u32)>,
}

impl RnaTileBuilder {
    pub fn new(sample_idx: usize) -> Self {
        Self {
            sample_idx,
            snv_phasing: false,
            cur_key: None,
            cur_tile: RnaTileAccum::default(),
            tiles: BTreeMap::new(),
            bridges: BTreeMap::new(),
            cross_tile_phased: BTreeMap::new(),
            pending_mates_hashed: FastHashMap::default(),
            pending_mates_hashed_order: BTreeMap::new(),
            min_pending_hashed: None,
            pending_mates_coord: BTreeMap::new(),
            pending_snv_mates: FastHashMap::default(),
            pending_snv_mates_order: VecDeque::new(),
            pending_snv_prune_at: MAX_PENDING_MATES * 2,
            min_pending_snv: None,
            flushed_before: None,
            last_pos: None,
        }
    }

    /// Enable or disable Pass-1 heterozygous SNV site & haplotype link accumulation (no-op when `false`).
    pub fn with_snv_phasing(mut self, enabled: bool) -> Self {
        self.snv_phasing = enabled;
        self
    }

    #[inline]
    fn tile_mut(&mut self, chrom_id: usize, tile_idx: u32) -> &mut RnaTileAccum {
        if self.cur_key == Some((chrom_id, tile_idx)) {
            return &mut self.cur_tile;
        }
        self.tile_mut_slow(chrom_id, tile_idx)
    }

    #[cold]
    fn tile_mut_slow(&mut self, chrom_id: usize, tile_idx: u32) -> &mut RnaTileAccum {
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
            let t_left = read.start / TILE_SIZE;
            let right_base = read.end - 1;
            let t_right = right_base / TILE_SIZE;

            if t_left == t_right {
                let tile = self.tile_mut(chrom_id, t_left);
                if read.blocks.is_empty() {
                    let cov_vec = &mut tile.cov_intervals[orient_idx];
                    if (w - 1.0).abs() == 0.0
                        && cov_vec.last().is_some_and(|l| {
                            l.0 == read.start && l.1 == read.end && l.2 < 16_000_000.0
                        })
                    {
                        cov_vec.last_mut().unwrap().2 += 1.0;
                    } else {
                        cov_vec.push((read.start, read.end, w));
                    }
                } else {
                    let cov_vec = &mut tile.cov_intervals[orient_idx];
                    let unit_w = (w - 1.0).abs() == 0.0;
                    for &(bs, be) in &read.blocks {
                        if bs < be {
                            if unit_w
                                && cov_vec
                                    .last()
                                    .is_some_and(|l| l.0 == bs && l.1 == be && l.2 < 16_000_000.0)
                            {
                                cov_vec.last_mut().unwrap().2 += 1.0;
                            } else {
                                cov_vec.push((bs, be, w));
                            }
                        }
                    }
                }
                if let Some(last) = tile.starts_5p.last_mut() {
                    if last.0 == read.start && last.1 == orient {
                        last.2 += w;
                    } else {
                        tile.starts_5p.push((read.start, orient, w));
                    }
                } else {
                    tile.starts_5p.push((read.start, orient, w));
                }
                if let Some(last) = tile.ends_3p.last_mut() {
                    if last.0 == right_base && last.1 == orient {
                        last.2 += w;
                    } else {
                        tile.ends_3p.push((right_base, orient, w));
                    }
                } else {
                    tile.ends_3p.push((right_base, orient, w));
                }
                if !read.is_secondary {
                    if read.polya_softclip_3p >= MIN_RNA_POLYA_SOFTCLIP_BP {
                        tile.polya_clips_plus.push((right_base, orient, w));
                    }
                    if read.polya_softclip_5p >= MIN_RNA_POLYA_SOFTCLIP_BP {
                        tile.polya_clips_minus.push((read.start, orient, w));
                    }
                }
            } else {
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
                self.tile_mut(chrom_id, t_left)
                    .starts_5p
                    .push((read.start, orient, w));
                self.tile_mut(chrom_id, t_right)
                    .ends_3p
                    .push((right_base, orient, w));
                if !read.is_secondary {
                    if read.polya_softclip_3p >= MIN_RNA_POLYA_SOFTCLIP_BP {
                        self.tile_mut(chrom_id, t_right)
                            .polya_clips_plus
                            .push((right_base, orient, w));
                    }
                    if read.polya_softclip_5p >= MIN_RNA_POLYA_SOFTCLIP_BP {
                        self.tile_mut(chrom_id, t_left)
                            .polya_clips_minus
                            .push((read.start, orient, w));
                    }
                }
            }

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
        if read.introns.is_empty() {
            // Record proper unique paired-end unspliced fragment-span coverage (counted once on the
            // leftmost mate with tlen > 0, trimmed 20 bp from each end and quantized inward to 10-bp bins)
            // for spanning-pair split veto and mappability-dip bridging.
            if !read.is_secondary
                && read.is_paired
                && read.is_proper_pair
                && read.nh <= 1
                && read.mate_chrom_id == Some(chrom_id)
                && read.tlen > 0
            {
                if let Some(mate_start) = read.mate_start {
                    let tlen_u = read.tlen as u32;
                    let read_span = read.end.saturating_sub(read.start);
                    if tlen_u <= MAX_UNSPLICED_FRAG_SPAN
                        && mate_start >= read.start
                        && tlen_u
                            <= mate_start
                                .saturating_sub(read.start)
                                .saturating_add(read_span)
                                .saturating_add(40)
                    {
                        let frag_e = read.start.saturating_add(tlen_u);
                        let in_s = read
                            .start
                            .saturating_add(FRAG_SPAN_END_TRIM_BP)
                            .div_ceil(FRAG_SPAN_BIN_BP)
                            .saturating_mul(FRAG_SPAN_BIN_BP);
                        let in_e = (frag_e.saturating_sub(FRAG_SPAN_END_TRIM_BP)
                            / FRAG_SPAN_BIN_BP)
                            .saturating_mul(FRAG_SPAN_BIN_BP);
                        if in_s < in_e {
                            let ft_left = in_s / TILE_SIZE;
                            let ft_right = (in_e - 1) / TILE_SIZE;
                            if ft_left == ft_right {
                                let fvec = &mut self
                                    .tile_mut(chrom_id, ft_left)
                                    .frag_span_intervals[orient_idx];
                                if (w - 1.0).abs() == 0.0
                                    && fvec.last().is_some_and(|l| {
                                        l.0 == in_s && l.1 == in_e && l.2 < 16_000_000.0
                                    })
                                {
                                    fvec.last_mut().unwrap().2 += 1.0;
                                } else {
                                    fvec.push((in_s, in_e, w));
                                }
                            } else {
                                self.push_frag_span_interval(chrom_id, in_s, in_e, orient_idx, w);
                                for t in (ft_left + 1)..=ft_right {
                                    self.record_bridge(chrom_id, t * TILE_SIZE, false, true);
                                }
                            }
                        }
                    }
                }
            }
            if !read.is_secondary
                && read.is_paired
                && read.mate_chrom_id == Some(read.chrom_id)
                && read
                    .mate_start
                    .is_some_and(|ms| ms <= read.start && read.start - ms <= MAX_MATE_BRIDGE_SPAN)
                && ((read.qname_hash != 0 && !self.pending_mates_hashed.is_empty())
                    || (read.qname_hash == 0 && !self.pending_mates_coord.is_empty()))
            {
                self.process_phased_chain(read, SmallVec::new());
            }
            if self.snv_phasing && read.snv_eligible {
                self.ingest_snv_read(read, &[]);
            }
            return;
        }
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

            chain.push(key);
        }

        if chain.len() > 1 {
            chain.sort_unstable();
            chain.dedup();
        }

        if self.snv_phasing && read.snv_eligible {
            self.ingest_snv_read(read, &chain);
        }

        self.process_phased_chain(read, chain);
    }

    fn ingest_snv_read(&mut self, read: &AlignedRead, chain: &[RawJunctionKey]) {
        let chrom_id = read.chrom_id;
        // 1. Update per-tile alt-allele statistics for every interior non-ref/ambig call.
        for &(pos, packed) in &read.snv_calls {
            let (ref_base, alt_code, qoff) = unpack_snv_call(packed);
            let t_pos = pos / TILE_SIZE;
            if self.flushed_before.is_some_and(|fb| (chrom_id, t_pos) < fb) {
                continue;
            }
            let tile = self.tile_mut(chrom_id, t_pos);
            let entry = tile.snv_alt_stats.entry(pos).or_insert(SnvAltAccum {
                ref_base,
                alt_counts: [0; 4],
                ambig_cnt: 0,
                min_qoff: u16::MAX,
                max_qoff: 0,
            });
            if alt_code < 4 {
                entry.alt_counts[alt_code as usize] =
                    entry.alt_counts[alt_code as usize].saturating_add(1);
                entry.min_qoff = entry.min_qoff.min(qoff);
                entry.max_qoff = entry.max_qoff.max(qoff);
            } else {
                entry.ambig_cnt = entry.ambig_cnt.saturating_add(1);
            }
        }

        // Fast skip for unpaired unspliced REF-only reads (zero SNV-junction or SNV-SNV link signal).
        let is_pair_eligible = read.is_paired
            && read.qname_hash != 0
            && read.mate_chrom_id == Some(chrom_id)
            && read
                .mate_start
                .is_some_and(|ms| read.start.abs_diff(ms) <= MAX_MATE_BRIDGE_SPAN);
        if !is_pair_eligible && chain.is_empty() && read.snv_calls.is_empty() {
            return;
        }

        // Ultra-fast zero-alloc path for paired unspliced REF-only reads (~85% of Illumina reads).
        if is_pair_eligible && chain.is_empty() && read.snv_calls.is_empty() {
            let (bs, be) = if read.blocks.len() == 1 {
                read.blocks[0]
            } else {
                (read.start, read.end)
            };
            if be < bs.saturating_add(2 * SNV_INTERIOR_MARGIN_U32 + 1) {
                return;
            }
            let ib = (bs + SNV_INTERIOR_MARGIN_U32, be - SNV_INTERIOR_MARGIN_U32);
            self.evict_stale_pending_snv_mates(chrom_id, read.start);
            let is_r1 = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R1Rev);
            let is_rev = matches!(read.raw_orient, RawOrient::R1Rev | RawOrient::R2Rev);
            let mate_start = read.mate_start.unwrap();
            let convergent_ok =
                read.is_proper_pair || is_convergent_mate_candidate(read.start, mate_start, is_rev);
            if !convergent_ok {
                return;
            }
            let hkey = (chrom_id, read.qname_hash);
            let can_fast_insert =
                read.start <= mate_start && self.pending_snv_mates.len() < MAX_PENDING_MATES;
            match self.pending_snv_mates.entry(hkey) {
                std::collections::hash_map::Entry::Occupied(occ) => {
                    let existing = occ.get();
                    let orient_compat = existing.is_r1 != is_r1
                        && (existing.is_proper || read.is_proper_pair || existing.is_rev != is_rev);
                    if orient_compat {
                        let mate = occ.remove();
                        match mate.payload {
                            PendingSnvPayload::UnsplicedRef(_, _) => {
                                // Both mates unspliced REF-only: drop immediately with zero merge work!
                                return;
                            }
                            PendingSnvPayload::Rich(rich) => {
                                self.merge_and_record_snv_pair(
                                    chrom_id,
                                    &rich.blocks,
                                    &rich.juncs,
                                    &rich.calls,
                                    &[ib],
                                    &[],
                                    &[],
                                );
                                return;
                            }
                        }
                    }
                }
                std::collections::hash_map::Entry::Vacant(vac) => {
                    if can_fast_insert {
                        vac.insert(PendingSnvMate {
                            start: read.start,
                            mate_start,
                            is_r1,
                            is_rev,
                            is_proper: read.is_proper_pair,
                            payload: PendingSnvPayload::UnsplicedRef(ib.0, ib.1),
                        });
                        self.push_pending_snv_order(chrom_id, read.start, hkey.1);
                        return;
                    }
                    if read.start > mate_start {
                        return;
                    }
                }
            }
            if read.start <= mate_start {
                self.insert_pending_snv_mate(
                    chrom_id,
                    hkey,
                    PendingSnvMate {
                        start: read.start,
                        mate_start,
                        is_r1,
                        is_rev,
                        is_proper: read.is_proper_pair,
                        payload: PendingSnvPayload::UnsplicedRef(ib.0, ib.1),
                    },
                );
            }
            return;
        }

        // 2. Build interior alignment intervals (>= 4 bp inside each aligned block).
        let mut blocks: SmallVec<[(u32, u32); 4]> = SmallVec::new();
        if read.blocks.is_empty() {
            if read.end >= read.start.saturating_add(2 * SNV_INTERIOR_MARGIN_U32 + 1) {
                blocks.push((
                    read.start + SNV_INTERIOR_MARGIN_U32,
                    read.end - SNV_INTERIOR_MARGIN_U32,
                ));
            }
        } else {
            for &(bs, be) in &read.blocks {
                if be >= bs.saturating_add(2 * SNV_INTERIOR_MARGIN_U32 + 1) {
                    blocks.push((bs + SNV_INTERIOR_MARGIN_U32, be - SNV_INTERIOR_MARGIN_U32));
                }
            }
        }
        if blocks.is_empty() && chain.is_empty() {
            return;
        }
        let mut calls: SmallVec<[(u32, u8); 2]> = SmallVec::with_capacity(read.snv_calls.len());
        for &(pos, packed) in &read.snv_calls {
            let (_r, alt_code, _q) = unpack_snv_call(packed);
            calls.push((pos, alt_code));
        }
        if calls.len() > 1 {
            calls.sort_unstable_by_key(|a| a.0);
        }

        self.evict_stale_pending_snv_mates(chrom_id, read.start);

        let is_r1 = matches!(read.raw_orient, RawOrient::R1Fwd | RawOrient::R1Rev);
        let is_rev = matches!(read.raw_orient, RawOrient::R1Rev | RawOrient::R2Rev);
        if is_pair_eligible {
            let mate_start = read.mate_start.unwrap();
            let convergent_ok =
                read.is_proper_pair || is_convergent_mate_candidate(read.start, mate_start, is_rev);
            if convergent_ok {
                let hkey = (chrom_id, read.qname_hash);
                let can_fast_insert =
                    read.start <= mate_start && self.pending_snv_mates.len() < MAX_PENDING_MATES;
                match self.pending_snv_mates.entry(hkey) {
                    std::collections::hash_map::Entry::Occupied(occ) => {
                        let existing = occ.get();
                        let orient_compat = existing.is_r1 != is_r1
                            && (existing.is_proper
                                || read.is_proper_pair
                                || existing.is_rev != is_rev);
                        if orient_compat {
                            let mate = occ.remove();
                            match mate.payload {
                                PendingSnvPayload::UnsplicedRef(ms, me) => {
                                    self.merge_and_record_snv_pair(
                                        chrom_id,
                                        &[(ms, me)],
                                        &[],
                                        &[],
                                        &blocks,
                                        chain,
                                        &calls,
                                    );
                                }
                                PendingSnvPayload::Rich(rich) => {
                                    self.merge_and_record_snv_pair(
                                        chrom_id,
                                        &rich.blocks,
                                        &rich.juncs,
                                        &rich.calls,
                                        &blocks,
                                        chain,
                                        &calls,
                                    );
                                }
                            }
                            return;
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(vac) => {
                        if can_fast_insert {
                            let mut juncs_sv: SmallVec<[RawJunctionKey; 2]> = SmallVec::new();
                            juncs_sv.extend_from_slice(chain);
                            vac.insert(PendingSnvMate {
                                start: read.start,
                                mate_start,
                                is_r1,
                                is_rev,
                                is_proper: read.is_proper_pair,
                                payload: PendingSnvPayload::Rich(Box::new(RichPendingSnvMate {
                                    blocks,
                                    juncs: juncs_sv,
                                    calls,
                                })),
                            });
                            self.push_pending_snv_order(chrom_id, read.start, hkey.1);
                            return;
                        }
                    }
                }

                if read.start <= mate_start {
                    let mut juncs_sv: SmallVec<[RawJunctionKey; 2]> = SmallVec::new();
                    juncs_sv.extend_from_slice(chain);
                    self.insert_pending_snv_mate(
                        chrom_id,
                        hkey,
                        PendingSnvMate {
                            start: read.start,
                            mate_start,
                            is_r1,
                            is_rev,
                            is_proper: read.is_proper_pair,
                            payload: PendingSnvPayload::Rich(Box::new(RichPendingSnvMate {
                                blocks,
                                juncs: juncs_sv,
                                calls,
                            })),
                        },
                    );
                    return;
                }
            }
        }

        self.record_snv_frag(chrom_id, &blocks, chain, &calls);
    }

    #[inline]
    fn emit_evicted_snv_mate(&mut self, chrom_id: usize, evicted: PendingSnvMate) {
        if let PendingSnvPayload::Rich(rich) = evicted.payload {
            self.record_snv_frag(chrom_id, &rich.blocks, &rich.juncs, &rich.calls);
        }
    }

    #[inline]
    fn push_pending_snv_order(&mut self, chrom_id: usize, start: u32, qhash: u64) {
        self.pending_snv_mates_order
            .push_back((chrom_id, start, qhash));
        let key_cs = (chrom_id, start);
        if self.min_pending_snv.is_none_or(|m| key_cs < m) {
            self.min_pending_snv = Some(key_cs);
        }
        if self.pending_snv_mates_order.len() >= self.pending_snv_prune_at {
            while let Some(&(oc, ostart, ohash)) = self.pending_snv_mates_order.front() {
                let is_live = self
                    .pending_snv_mates
                    .get(&(oc, ohash))
                    .is_some_and(|m| m.start == ostart);
                if is_live {
                    break;
                }
                self.pending_snv_mates_order.pop_front();
            }
            self.pending_snv_prune_at =
                (self.pending_snv_mates_order.len() + 4096).max(MAX_PENDING_MATES * 2);
            self.min_pending_snv = self
                .pending_snv_mates_order
                .front()
                .map(|&(c, s, _)| (c, s));
        }
    }

    fn insert_pending_snv_mate(
        &mut self,
        chrom_id: usize,
        hkey: (usize, u64),
        entry: PendingSnvMate,
    ) {
        if self.pending_snv_mates.len() >= MAX_PENDING_MATES {
            while let Some((oc, ostart, ohash)) = self.pending_snv_mates_order.pop_front() {
                let is_live = self
                    .pending_snv_mates
                    .get(&(oc, ohash))
                    .is_some_and(|m| m.start == ostart);
                if is_live {
                    if let Some(evicted) = self.pending_snv_mates.remove(&(oc, ohash)) {
                        self.emit_evicted_snv_mate(oc, evicted);
                    }
                    break;
                }
            }
        }
        let start = entry.start;
        let qhash = hkey.1;
        if let Some(prev) = self.pending_snv_mates.insert(hkey, entry) {
            self.emit_evicted_snv_mate(chrom_id, prev);
        }
        self.push_pending_snv_order(chrom_id, start, qhash);
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_and_record_snv_pair(
        &mut self,
        chrom_id: usize,
        blocks1: &[(u32, u32)],
        juncs1: &[RawJunctionKey],
        calls1: &[(u32, u8)],
        blocks2: &[(u32, u32)],
        juncs2: &[RawJunctionKey],
        calls2: &[(u32, u8)],
    ) {
        // Resolve overlapping-mate SNV conflicts: disagreeing bases (including REF vs ALT) -> AMBIG (4).
        let mut merged_calls: SmallVec<[(u32, u8); 4]> =
            SmallVec::with_capacity(calls1.len() + calls2.len());
        let mut i = 0usize;
        let mut j = 0usize;
        while i < calls1.len() || j < calls2.len() {
            if j >= calls2.len() || (i < calls1.len() && calls1[i].0 < calls2[j].0) {
                let (pos, c1) = calls1[i];
                let code = if pos_in_sorted_blocks(blocks2, pos) {
                    4 // mate2 covered pos as REF while mate1 called non-REF -> conflict
                } else {
                    c1
                };
                merged_calls.push((pos, code));
                i += 1;
            } else if i >= calls1.len() || calls2[j].0 < calls1[i].0 {
                let (pos, c2) = calls2[j];
                let code = if pos_in_sorted_blocks(blocks1, pos) {
                    4 // mate1 covered pos as REF while mate2 called non-REF -> conflict
                } else {
                    c2
                };
                merged_calls.push((pos, code));
                j += 1;
            } else {
                let (pos, c1) = calls1[i];
                let c2 = calls2[j].1;
                merged_calls.push((pos, if c1 == c2 { c1 } else { 4 }));
                i += 1;
                j += 1;
            }
        }

        // Merge & coalesce sorted interior blocks from both mates.
        let mut merged_blocks: SmallVec<[(u32, u32); 6]> =
            SmallVec::with_capacity(blocks1.len() + blocks2.len());
        merged_blocks.extend_from_slice(blocks1);
        merged_blocks.extend_from_slice(blocks2);
        if merged_blocks.len() > 1 {
            merged_blocks.sort_unstable_by_key(|b| b.0);
            let mut w = 0usize;
            for r in 0..merged_blocks.len() {
                let (s, e) = merged_blocks[r];
                if w > 0 && s <= merged_blocks[w - 1].1 {
                    merged_blocks[w - 1].1 = merged_blocks[w - 1].1.max(e);
                } else {
                    merged_blocks[w] = (s, e);
                    w += 1;
                }
            }
            merged_blocks.truncate(w);
        }

        let mut merged_juncs: SmallVec<[RawJunctionKey; 4]> =
            SmallVec::with_capacity(juncs1.len() + juncs2.len());
        merged_juncs.extend_from_slice(juncs1);
        merged_juncs.extend_from_slice(juncs2);
        if merged_juncs.len() > 1 {
            merged_juncs.sort_unstable();
            merged_juncs.dedup();
            // Reject mutually overlapping introns on a single fragment.
            if !merged_juncs.windows(2).all(|w| w[0].acceptor <= w[1].donor) {
                self.record_snv_frag(chrom_id, blocks1, juncs1, calls1);
                self.record_snv_frag(chrom_id, blocks2, juncs2, calls2);
                return;
            }
        }

        self.record_snv_frag(chrom_id, &merged_blocks, &merged_juncs, &merged_calls);
    }

    fn record_snv_frag(
        &mut self,
        chrom_id: usize,
        blocks: &[(u32, u32)],
        juncs: &[RawJunctionKey],
        calls: &[(u32, u8)],
    ) {
        // Drop unspliced REF-only fragments (~85% of reads): they carry zero SNV-junction links
        // and zero ALT alleles (while cis ALT-ALT and trans REF-ALT/ALT-REF pair links plus all
        // spliced REF/ALT links are 100% preserved!).
        if blocks.is_empty() || (juncs.is_empty() && calls.is_empty()) {
            return;
        }
        let t_left = blocks.first().unwrap().0 / TILE_SIZE;
        let t_right = blocks.last().unwrap().1.saturating_sub(1) / TILE_SIZE;
        if !self
            .flushed_before
            .is_some_and(|fb| (chrom_id, t_left) < fb)
        {
            self.tile_mut(chrom_id, t_left)
                .snv_frags
                .push_frag(blocks, juncs, calls);
        } else if t_right != t_left
            && !self
                .flushed_before
                .is_some_and(|fb| (chrom_id, t_right) < fb)
        {
            self.tile_mut(chrom_id, t_right)
                .snv_frags
                .push_frag(blocks, juncs, calls);
        }
    }

    fn evict_stale_pending_snv_mates(&mut self, chrom_id: usize, read_start: u32) {
        let cutoff = read_start.saturating_sub(MAX_MATE_BRIDGE_SPAN);
        if self
            .min_pending_snv
            .is_some_and(|(mc, ms)| mc < chrom_id || (mc == chrom_id && ms < cutoff))
        {
            while let Some(&(c, start, hash)) = self.pending_snv_mates_order.front() {
                if c > chrom_id || (c == chrom_id && start >= cutoff) {
                    break;
                }
                self.pending_snv_mates_order.pop_front();
                let is_live = self
                    .pending_snv_mates
                    .get(&(c, hash))
                    .is_some_and(|m| m.start == start);
                if is_live {
                    if let Some(evicted) = self.pending_snv_mates.remove(&(c, hash)) {
                        self.emit_evicted_snv_mate(c, evicted);
                    }
                }
            }
            while let Some(&(c, start, hash)) = self.pending_snv_mates_order.front() {
                let is_live = self
                    .pending_snv_mates
                    .get(&(c, hash))
                    .is_some_and(|m| m.start == start);
                if is_live {
                    break;
                }
                self.pending_snv_mates_order.pop_front();
            }
            self.pending_snv_prune_at =
                (self.pending_snv_mates_order.len() + 4096).max(MAX_PENDING_MATES * 2);
            self.min_pending_snv = self
                .pending_snv_mates_order
                .front()
                .map(|&(c, s, _)| (c, s));
        }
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
                let convergent_ok = read.is_proper_pair
                    || is_convergent_mate_candidate(read.start, mate_start, is_rev);

                if dist <= MAX_MATE_BRIDGE_SPAN && convergent_ok {
                    if read.qname_hash != 0 {
                        let hkey = (read.chrom_id, read.qname_hash);
                        if let std::collections::hash_map::Entry::Occupied(occ) =
                            self.pending_mates_hashed.entry(hkey)
                        {
                            let existing = occ.get();
                            let orient_compat = existing.is_r1 != is_r1
                                && (existing.is_proper
                                    || read.is_proper_pair
                                    || existing.is_rev != is_rev);
                            if orient_compat {
                                let mate = occ.remove();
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
                                    self.pending_mates_hashed_order.remove(&(oc, ostart, ohash));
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
                            self.pending_mates_hashed_order
                                .insert((read.chrom_id, read.start, read.qname_hash), ());
                            let key_cs = (read.chrom_id, read.start);
                            if self.min_pending_hashed.is_none_or(|m| key_cs < m) {
                                self.min_pending_hashed = Some(key_cs);
                            }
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
                            self.pending_mates_coord
                                .entry(key)
                                .or_default()
                                .push(PendingMate {
                                    is_r1,
                                    is_rev,
                                    is_proper: read.is_proper_pair,
                                    chain,
                                });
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

        if self
            .min_pending_hashed
            .is_some_and(|(mc, ms)| mc < chrom_id || (mc == chrom_id && ms < cutoff))
        {
            if let Some((&(c, start, _), _)) = self.pending_mates_hashed_order.first_key_value() {
                if c < chrom_id || (c == chrom_id && start < cutoff) {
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
                }
            }
            self.min_pending_hashed = self
                .pending_mates_hashed_order
                .first_key_value()
                .map(|(&(c, s, _), _)| (c, s));
        }

        if !self.pending_mates_coord.is_empty() {
            if let Some((&(c, left, _), _)) = self.pending_mates_coord.first_key_value() {
                if c < chrom_id || (c == chrom_id && left < cutoff) {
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
            let acc = self.tile_mut(chrom_id, t0);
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
                self.tile_mut(chrom_id, t).cov_intervals[orient_idx].push((s, e, weight));
            }
        }
    }

    #[inline]
    fn push_frag_span_interval(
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
                self.tile_mut(chrom_id, t).frag_span_intervals[orient_idx].push((s, e, weight));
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
        let prepared = self.take_flush_before(chrom_id, tile_idx);
        prepared.insert_into(store)
    }

    /// Lock-free extraction and finalization of all tiles strictly preceding `(chrom_id, tile_idx)`.
    pub fn take_flush_before(&mut self, chrom_id: usize, tile_idx: u32) -> PreparedRnaFlush {
        let raw = self.take_raw_flush_before(chrom_id, tile_idx);
        PreparedRnaFlush {
            sample_idx: raw.sample_idx,
            tiles: raw.tiles.into_iter().map(RawRnaTile::finalize).collect(),
            cross_tile_phased: raw.cross_tile_phased,
            bridges: raw.bridges,
        }
    }

    /// Extract unfinalized tiles strictly preceding `(chrom_id, tile_idx)` for inline or parallel finalization.
    pub fn take_raw_flush_before(&mut self, chrom_id: usize, tile_idx: u32) -> RawRnaFlush {
        let cutoff_pos = tile_idx.saturating_mul(TILE_SIZE);

        if self
            .min_pending_hashed
            .is_some_and(|(mc, ms)| mc < chrom_id || (mc == chrom_id && ms < cutoff_pos))
        {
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
            self.min_pending_hashed = self
                .pending_mates_hashed_order
                .first_key_value()
                .map(|(&(c, s, _), _)| (c, s));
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

        if self
            .min_pending_snv
            .is_some_and(|(mc, ms)| mc < chrom_id || (mc == chrom_id && ms < cutoff_pos))
        {
            let mut keep_cross_boundary: Vec<(usize, u32, u64)> = Vec::new();
            while let Some(&(c, start, hash)) = self.pending_snv_mates_order.front() {
                if c > chrom_id || (c == chrom_id && start >= cutoff_pos) {
                    break;
                }
                self.pending_snv_mates_order.pop_front();
                let live_mate_start = self
                    .pending_snv_mates
                    .get(&(c, hash))
                    .and_then(|pm| (pm.start == start).then_some(pm.mate_start));
                let Some(ms) = live_mate_start else {
                    continue;
                };
                if c == chrom_id && ms >= cutoff_pos {
                    keep_cross_boundary.push((c, start, hash));
                    continue;
                }
                if let Some(evicted) = self.pending_snv_mates.remove(&(c, hash)) {
                    self.emit_evicted_snv_mate(c, evicted);
                }
            }
            for item in keep_cross_boundary.into_iter().rev() {
                self.pending_snv_mates_order.push_front(item);
            }
            self.min_pending_snv = self
                .pending_snv_mates_order
                .front()
                .map(|&(c, s, _)| (c, s));
        }

        if self.cur_key.is_some_and(|k| k < (chrom_id, tile_idx)) {
            self.flush_cur_tile();
        }
        let keys_to_flush: Vec<(usize, u32)> = self
            .tiles
            .keys()
            .copied()
            .take_while(|&k| k < (chrom_id, tile_idx))
            .collect();

        let mut tiles = Vec::with_capacity(keys_to_flush.len());
        let mut cross_tile_phased = Vec::new();
        for (c, t) in keys_to_flush {
            if let Some(accum) = self.tiles.remove(&(c, t)) {
                tiles.push(RawRnaTile {
                    chrom_id: c,
                    tile_idx: t,
                    accum,
                });
            }
            if let Some(cross) = self.cross_tile_phased.remove(&(c, t)) {
                for (chain, cnt) in cross {
                    cross_tile_phased.push((c, chain, cnt));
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
        let mut bridges = Vec::with_capacity(bridge_keys.len());
        for k in bridge_keys {
            if let Some(b) = self.bridges.remove(&k) {
                bridges.push(b);
            }
        }

        RawRnaFlush {
            sample_idx: self.sample_idx,
            tiles,
            cross_tile_phased,
            bridges,
        }
    }

    /// Lock-free finalization of all remaining tiles, cross-tile phased subpaths, and bridges.
    pub fn take_finish(self) -> PreparedRnaFlush {
        let raw = self.take_raw_finish();
        PreparedRnaFlush {
            sample_idx: raw.sample_idx,
            tiles: raw.tiles.into_iter().map(RawRnaTile::finalize).collect(),
            cross_tile_phased: raw.cross_tile_phased,
            bridges: raw.bridges,
        }
    }

    /// Extract all remaining unfinalized tiles, cross-tile phased subpaths, and bridges.
    pub fn take_raw_finish(mut self) -> RawRnaFlush {
        self.drain_all_pending_mates();
        self.flush_cur_tile();

        let tiles = std::mem::take(&mut self.tiles)
            .into_iter()
            .map(|((c, t), accum)| RawRnaTile {
                chrom_id: c,
                tile_idx: t,
                accum,
            })
            .collect();

        let mut cross_tile_phased = Vec::new();
        let cross = std::mem::take(&mut self.cross_tile_phased);
        for ((c, _), map) in cross {
            for (chain, cnt) in map {
                cross_tile_phased.push((c, chain, cnt));
            }
        }

        let bridges = std::mem::take(&mut self.bridges).into_values().collect();
        RawRnaFlush {
            sample_idx: self.sample_idx,
            tiles,
            cross_tile_phased,
            bridges,
        }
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

        let snv_order = std::mem::take(&mut self.pending_snv_mates_order);
        let mut snv_map = std::mem::take(&mut self.pending_snv_mates);
        self.min_pending_snv = None;
        for (c, start, hash) in snv_order {
            let is_live = snv_map.get(&(c, hash)).is_some_and(|m| m.start == start);
            if is_live {
                if let Some(evicted) = snv_map.remove(&(c, hash)) {
                    self.emit_evicted_snv_mate(c, evicted);
                }
            }
        }
    }

    /// Finalizes all remaining tiles, cross-tile phased subpaths, and bridges into `store`.
    pub fn finish_into_store(self, store: &mut SketchStore) -> Result<()> {
        let prepared = self.take_finish();
        prepared.insert_into(store)
    }

    /// Standalone finalization returning `(chrom_id, tile_idx, SampleTileSketch)` and bridges.
    pub fn finish(mut self) -> (Vec<(usize, u32, SampleTileSketch)>, Vec<CrossTileBridge>) {
        self.drain_all_pending_mates();
        self.flush_cur_tile();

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

fn shrink_if_oversized<T>(v: &mut Vec<T>) {
    if v.capacity() > v.len().saturating_mul(2).saturating_add(64) {
        v.shrink_to_fit();
    }
}

fn finalize_rna_tile(accum: RnaTileAccum) -> SampleTileSketch {
    let mut cov_rle: [Vec<(u32, u32, f32)>; 4] = Default::default();
    for (idx, intervals) in accum.cov_intervals.into_iter().enumerate() {
        cov_rle[idx] = compress_intervals_to_rle_owned(intervals);
        shrink_if_oversized(&mut cov_rle[idx]);
    }

    let mut frag_span_rle: [Vec<(u32, u32, f32)>; 4] = Default::default();
    for (idx, intervals) in accum.frag_span_intervals.into_iter().enumerate() {
        if !intervals.is_empty() {
            frag_span_rle[idx] = compress_intervals_to_rle_owned(intervals);
            shrink_if_oversized(&mut frag_span_rle[idx]);
        }
    }

    let mut starts_5p = aggregate_read_ends(accum.starts_5p);
    shrink_if_oversized(&mut starts_5p);

    let mut ends_3p = aggregate_read_ends(accum.ends_3p);
    shrink_if_oversized(&mut ends_3p);

    let mut polya_clips_plus = aggregate_read_ends(accum.polya_clips_plus);
    shrink_if_oversized(&mut polya_clips_plus);

    let mut polya_clips_minus = aggregate_read_ends(accum.polya_clips_minus);
    shrink_if_oversized(&mut polya_clips_minus);

    let mut junctions: Vec<(RawJunctionKey, JunctionStats)> = accum.junctions.into_iter().collect();
    junctions.sort_unstable_by_key(|a| a.0);
    shrink_if_oversized(&mut junctions);

    let mut phased_subpaths: Vec<(SmallVec<[u32; 4]>, u32)> = Vec::new();
    if !accum.raw_subpaths.is_empty() && !junctions.is_empty() {
        phased_subpaths.reserve(accum.raw_subpaths.len());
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
                phased_subpaths.push((idx_chain, cnt));
            }
        }
        if phased_subpaths.len() > 1 {
            phased_subpaths.sort_unstable_by(|a, b| a.0.as_slice().cmp(b.0.as_slice()));
            let mut write = 0usize;
            for read in 0..phased_subpaths.len() {
                if write > 0 && phased_subpaths[write - 1].0 == phased_subpaths[read].0 {
                    phased_subpaths[write - 1].1 += phased_subpaths[read].1;
                } else {
                    if write != read {
                        phased_subpaths.swap(write, read);
                    }
                    write += 1;
                }
            }
            phased_subpaths.truncate(write);
        }
        phased_subpaths.shrink_to_fit();
    }

    let (snv_sites, snv_junc_links, snv_pair_links) =
        finalize_tile_snvs(accum.snv_alt_stats, accum.snv_frags, &cov_rle, &junctions);

    SampleTileSketch {
        cov_rle,
        frag_span_rle,
        polya_clips_plus,
        polya_clips_minus,
        starts_5p,
        ends_3p,
        junctions,
        phased_subpaths,
        snv_sites,
        snv_junc_links,
        snv_pair_links,
    }
}

#[inline]
fn pos_in_sorted_blocks(blocks: &[(u32, u32)], pos: u32) -> bool {
    for &(s, e) in blocks {
        if pos < s {
            return false;
        }
        if pos < e {
            return true;
        }
    }
    false
}

/// Call verified heterozygous SNVs and extract fragment-level SNV-junction & SNV-SNV links.
fn finalize_tile_snvs(
    alt_stats: FastHashMap<u32, SnvAltAccum>,
    frags: SnvFragArena,
    cov_rle: &[Vec<(u32, u32, f32)>; 4],
    junctions: &[(RawJunctionKey, JunctionStats)],
) -> (Vec<TileSnvSite>, Vec<TileSnvJuncLink>, Vec<TileSnvPairLink>) {
    if alt_stats.is_empty() || frags.frags.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // 1. Filter candidate alt positions (minimum alt depth, read-position diversity, biallelic).
    let mut raw_cands: Vec<(u32, u8, u8, u32, u32, u32)> = Vec::new();
    for (pos, st) in alt_stats {
        let mut best_alt = 0u8;
        let mut best_cnt = 0u32;
        let mut sum_alt = 0u32;
        for (code, &cnt) in st.alt_counts.iter().enumerate() {
            if code as u8 == st.ref_base {
                continue;
            }
            sum_alt = sum_alt.saturating_add(cnt);
            if cnt > best_cnt {
                best_cnt = cnt;
                best_alt = code as u8;
            }
        }
        // Require >=3 high-Q alt calls, >=3 bp read-offset spread (rejects splice-border/PCR artifacts),
        // and >=95% dominance of a single alt allele among non-ref high-Q calls.
        if best_cnt < 3
            || st.max_qoff.saturating_sub(st.min_qoff) < 3
            || best_cnt.saturating_mul(20) < sum_alt.saturating_mul(19)
        {
            continue;
        }
        raw_cands.push((
            pos,
            st.ref_base,
            best_alt,
            best_cnt,
            sum_alt.saturating_sub(best_cnt),
            st.ambig_cnt,
        ));
    }
    if raw_cands.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    raw_cands.sort_unstable_by_key(|c| c.0);

    // 2. Linear 4-pointer merge scan against cov_rle[0..4] to verify heterozygous SNVs directly
    //    (depth >= 10, ref >= 3, alt >= 3, MAF >= 0.20, biallelic >= 95%), rejecting sequencing
    //    noise and homozygous ALT variants before touching fragment links.
    let mut rle_ptrs = [0usize; 4];
    let mut snv_sites: Vec<TileSnvSite> = Vec::new();
    for (pos, ref_base, alt_base, alt_cnt, other_alt, ambig_cnt) in raw_cands {
        let mut cov_sum = 0.0f32;
        for o in 0..4 {
            let rle = &cov_rle[o];
            let ptr = &mut rle_ptrs[o];
            while *ptr < rle.len() && rle[*ptr].1 <= pos {
                *ptr += 1;
            }
            if *ptr < rle.len() && rle[*ptr].0 <= pos && pos < rle[*ptr].1 {
                cov_sum += rle[*ptr].2;
            }
        }
        let tot_cov = cov_sum.round() as u32;
        let non_ref = alt_cnt.saturating_add(other_alt).saturating_add(ambig_cnt);
        let ref_cnt = tot_cov.saturating_sub(non_ref);
        let tot = ref_cnt.saturating_add(alt_cnt);
        let all_called = tot.saturating_add(other_alt);
        if ref_cnt < 3
            || alt_cnt < 3
            || tot < 10
            || ref_cnt.min(alt_cnt).saturating_mul(5) < tot
            || tot.saturating_mul(20) < all_called.saturating_mul(19)
        {
            continue;
        }
        snv_sites.push(TileSnvSite {
            pos,
            ref_base,
            alt_base,
            ref_cnt,
            alt_cnt,
        });
    }
    if snv_sites.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    snv_sites.shrink_to_fit();

    // 3. Single fragment scan over retained (spliced or alt-carrying) fragments against verified
    //    het SNVs to build exact SNV-junction links and SNV-SNV pair co-occurrence links.
    let n_sites = snv_sites.len();
    let first_snv_pos = snv_sites[0].pos;
    let last_snv_pos = snv_sites[n_sites - 1].pos;
    let mut junc_links: FastHashMap<(usize, u32), (u32, u32)> = FastHashMap::default();
    let mut pair_links: FastHashMap<(usize, usize), [u32; 4]> = FastHashMap::default();
    let mut obs: SmallVec<[(usize, u8); 4]> = SmallVec::new();

    for f in &frags.frags {
        if f.max_pos <= first_snv_pos || f.min_pos > last_snv_pos {
            continue;
        }
        let start_idx = snv_sites.partition_point(|s| s.pos < f.min_pos);
        if start_idx >= n_sites || snv_sites[start_idx].pos >= f.max_pos {
            continue;
        }
        let f_blocks =
            &frags.blocks[f.block_off as usize..f.block_off as usize + f.block_len as usize];
        let c_start = f.call_off as usize;
        let c_end = c_start + f.call_len as usize;
        let f_call_pos = &frags.call_pos[c_start..c_end];
        let f_call_code = &frags.call_code[c_start..c_end];
        obs.clear();
        let mut ci = start_idx;
        while ci < n_sites && snv_sites[ci].pos < f.max_pos {
            let site = &snv_sites[ci];
            if pos_in_sorted_blocks(f_blocks, site.pos) {
                match f_call_pos.iter().position(|&p| p == site.pos) {
                    None => obs.push((ci, 0)),                                       // REF
                    Some(k) if f_call_code[k] == site.alt_base => obs.push((ci, 1)), // ALT
                    _ => {}                                                          // 3rd / AMBIG
                }
            }
            ci += 1;
        }
        if obs.is_empty() {
            continue;
        }

        if f.junc_len > 0 && !junctions.is_empty() {
            let f_juncs =
                &frags.juncs[f.junc_off as usize..f.junc_off as usize + f.junc_len as usize];
            for rk in f_juncs {
                if let Ok(j_idx) = junctions.binary_search_by(|(k, _)| k.cmp(rk)) {
                    let j_u32 = j_idx as u32;
                    for &(sci, allele) in &obs {
                        let e = junc_links.entry((sci, j_u32)).or_insert((0, 0));
                        if allele == 0 {
                            e.0 = e.0.saturating_add(1);
                        } else {
                            e.1 = e.1.saturating_add(1);
                        }
                    }
                }
            }
        }

        if obs.len() >= 2 {
            for a in 0..obs.len() {
                let (c1, a1) = obs[a];
                for &(c2, a2) in &obs[a + 1..] {
                    let slot = ((a1 as usize) << 1) | (a2 as usize);
                    let e = pair_links.entry((c1, c2)).or_insert([0; 4]);
                    e[slot] = e[slot].saturating_add(1);
                }
            }
        }
    }

    let mut snv_junc_links: Vec<TileSnvJuncLink> = junc_links
        .into_iter()
        .filter_map(|((ci, junc_idx), (ref_cnt, alt_cnt))| {
            if ref_cnt.saturating_add(alt_cnt) >= 2 {
                Some(TileSnvJuncLink {
                    snv_pos: snv_sites[ci].pos,
                    junc_idx,
                    ref_cnt,
                    alt_cnt,
                })
            } else {
                None
            }
        })
        .collect();
    snv_junc_links.sort_unstable_by_key(|l| (l.snv_pos, l.junc_idx));
    snv_junc_links.shrink_to_fit();

    let mut snv_pair_links: Vec<TileSnvPairLink> = pair_links
        .into_iter()
        .filter_map(|((c1, c2), c)| {
            let sum = c[0]
                .saturating_add(c[1])
                .saturating_add(c[2])
                .saturating_add(c[3]);
            if sum >= 2 {
                Some(TileSnvPairLink {
                    pos1: snv_sites[c1].pos,
                    pos2: snv_sites[c2].pos,
                    c00: c[0],
                    c01: c[1],
                    c10: c[2],
                    c11: c[3],
                })
            } else {
                None
            }
        })
        .collect();
    snv_pair_links.sort_unstable_by_key(|p| (p.pos1, p.pos2));
    snv_pair_links.shrink_to_fit();

    (snv_sites, snv_junc_links, snv_pair_links)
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
    if !raw.is_sorted_by_key(|a| (a.0, a.1)) {
        raw.sort_unstable_by_key(|a| (a.0, a.1));
    }
    let mut write = 0usize;
    for read in 0..raw.len() {
        let (pos, orient, cnt) = raw[read];
        if cnt <= 0.0 {
            continue;
        }
        if write > 0 && raw[write - 1].0 == pos && raw[write - 1].1 == orient {
            raw[write - 1].2 += cnt;
        } else {
            raw[write] = (pos, orient, cnt);
            write += 1;
        }
    }
    raw.truncate(write);
    raw
}

/// Compresses owned overlapping weighted intervals `[start, end, weight)` into a sorted,
/// non-overlapping RLE vector via linear two-pointer sorted start/end sweep (no `BinaryHeap`).
pub fn compress_intervals_to_rle_owned(
    mut intervals: Vec<(u32, u32, f32)>,
) -> Vec<(u32, u32, f32)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    let mut all_valid = true;
    let mut is_sorted = true;
    let mut all_exact_int = true;
    let mut prev_s = 0u32;
    for &(s, e, w) in &intervals {
        if !(s < e && w > 0.0 && w.is_finite()) {
            all_valid = false;
        } else if all_exact_int {
            let wi = w as u32;
            if !((1.0..=16_777_215.0).contains(&w) && (wi as f32) == w) {
                all_exact_int = false;
            }
        }
        if s < prev_s {
            is_sorted = false;
        }
        prev_s = s;
    }
    if !all_valid {
        intervals.retain(|&(s, e, w)| s < e && w > 0.0 && w.is_finite());
        if intervals.is_empty() {
            return Vec::new();
        }
        is_sorted = intervals.is_sorted_by_key(|a| a.0);
        all_exact_int = intervals
            .iter()
            .all(|&(_, _, w)| (1.0..=16_777_215.0).contains(&w) && ((w as u32) as f32) == w);
    }
    if !is_sorted {
        intervals.sort_unstable_by_key(|a| a.0);
    }

    let n = intervals.len();
    let mut out: Vec<(u32, u32, f32)> = Vec::with_capacity((n / 4).clamp(16, 8192));

    if all_exact_int {
        let mut ends: Vec<(u32, u32)> = intervals.iter().map(|&(_, e, w)| (e, w as u32)).collect();
        if !ends.is_sorted_by_key(|a| a.0) {
            ends.sort_unstable_by_key(|a| a.0);
        }
        let mut i = 0usize;
        let mut j = 0usize;
        let mut depth: u64 = 0;

        while i < n || j < n {
            if i == j && i < n {
                let (s, e, w) = intervals[i];
                if i + 1 == n || intervals[i + 1].0 >= e {
                    if let Some(last) = out.last_mut() {
                        if last.1 == s && (last.2 - w).abs() <= 1e-6 {
                            last.1 = e;
                            i += 1;
                            j += 1;
                            continue;
                        }
                    }
                    out.push((s, e, w));
                    i += 1;
                    j += 1;
                    continue;
                }
            }

            let next_s = if i < n { intervals[i].0 } else { u32::MAX };
            let next_e = if j < n { ends[j].0 } else { u32::MAX };
            let pos = next_s.min(next_e);

            while j < n && ends[j].0 == pos {
                depth = depth.saturating_sub(ends[j].1 as u64);
                j += 1;
            }
            while i < n && intervals[i].0 == pos {
                depth += (intervals[i].2 as u32) as u64;
                i += 1;
            }
            if i == j {
                depth = 0;
                continue;
            }

            let after_s = if i < n { intervals[i].0 } else { u32::MAX };
            let after_e = if j < n { ends[j].0 } else { u32::MAX };
            let next_pos = after_s.min(after_e);

            if pos < next_pos && depth > 0 {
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
        return out;
    }

    let mut ends: Vec<(u32, f32)> = intervals.iter().map(|&(_, e, w)| (e, w)).collect();
    if !ends.is_sorted_by_key(|a| a.0) {
        ends.sort_unstable_by_key(|a| a.0);
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut depth: f64 = 0.0;

    while i < n || j < n {
        if i == j && i < n {
            let (s, e, w) = intervals[i];
            if i + 1 == n || intervals[i + 1].0 >= e {
                if (w as f64) > 1e-7 {
                    if let Some(last) = out.last_mut() {
                        if last.1 == s && (last.2 - w).abs() <= 1e-6 {
                            last.1 = e;
                            i += 1;
                            j += 1;
                            continue;
                        }
                    }
                    out.push((s, e, w));
                }
                i += 1;
                j += 1;
                continue;
            }
        }

        let next_s = if i < n { intervals[i].0 } else { u32::MAX };
        let next_e = if j < n { ends[j].0 } else { u32::MAX };
        let pos = next_s.min(next_e);

        while j < n && ends[j].0 == pos {
            depth -= ends[j].1 as f64;
            j += 1;
        }
        while i < n && intervals[i].0 == pos {
            depth += intervals[i].2 as f64;
            i += 1;
        }
        if i == j {
            depth = 0.0;
            continue;
        }

        let after_s = if i < n { intervals[i].0 } else { u32::MAX };
        let after_e = if j < n { ends[j].0 } else { u32::MAX };
        let next_pos = after_s.min(after_e);

        if pos < next_pos && depth > 1e-7 {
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

    out
}

/// Compresses arbitrary overlapping weighted intervals `[start, end, weight)` into a sorted,
/// non-overlapping RLE vector where adjacent segments with identical depths coalesce cleanly.
pub fn compress_intervals_to_rle(intervals: &[(u32, u32, f32)]) -> Vec<(u32, u32, f32)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    compress_intervals_to_rle_owned(intervals.to_vec())
}

/// Sums multiple sorted non-overlapping RLE slices into a single coalesced RLE vector.
pub fn sum_rle_slices(slices: &[&[(u32, u32, f32)]]) -> Vec<(u32, u32, f32)> {
    let mut non_empty_idx: Option<usize> = None;
    let mut non_empty_count = 0usize;
    let mut total_len = 0usize;
    for (i, s) in slices.iter().enumerate() {
        if !s.is_empty() {
            non_empty_idx = Some(i);
            non_empty_count += 1;
            total_len += s.len();
        }
    }
    if total_len == 0 {
        return Vec::new();
    }
    if non_empty_count == 1 {
        let slice = slices[non_empty_idx.unwrap()];
        let mut clean = true;
        let mut prev_end = 0u32;
        let mut prev_d = 0.0f32;
        for (idx, &(s, e, w)) in slice.iter().enumerate() {
            if s >= e || w <= 1e-7 || !w.is_finite() {
                clean = false;
                break;
            }
            if idx > 0 && (s < prev_end || (s == prev_end && (prev_d - w).abs() <= 1e-6)) {
                clean = false;
                break;
            }
            prev_end = e;
            prev_d = w;
        }
        if clean {
            return slice.to_vec();
        }
    }
    if non_empty_count == 2 {
        let mut pair = [&[][..]; 2];
        let mut p_idx = 0usize;
        for s in slices {
            if !s.is_empty() {
                pair[p_idx] = s;
                p_idx += 1;
            }
        }
        if let Some(merged) = try_merge_two_disjoint_rle(pair[0], pair[1]) {
            return merged;
        }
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

fn is_clean_sorted_rle(s: &[(u32, u32, f32)]) -> bool {
    let mut prev_e = 0u32;
    for &(st, en, w) in s {
        if st >= en || st < prev_e || w <= 0.0 || !w.is_finite() {
            return false;
        }
        prev_e = en;
    }
    true
}

fn try_merge_two_disjoint_rle(
    a: &[(u32, u32, f32)],
    b: &[(u32, u32, f32)],
) -> Option<Vec<(u32, u32, f32)>> {
    if !is_clean_sorted_rle(a) || !is_clean_sorted_rle(b) {
        return None;
    }
    let mut out: Vec<(u32, u32, f32)> = Vec::with_capacity((a.len() + b.len()).max(16));
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut pos = 0u32;

    while ia < a.len() || ib < b.len() {
        let cur_a = a.get(ia).copied();
        let cur_b = b.get(ib).copied();
        let next_start = match (cur_a, cur_b) {
            (Some((sa, _, _)), Some((sb, _, _))) => {
                let a_start = sa.max(pos);
                let b_start = sb.max(pos);
                a_start.min(b_start)
            }
            (Some((sa, _, _)), None) => sa.max(pos),
            (None, Some((sb, _, _))) => sb.max(pos),
            (None, None) => break,
        };
        pos = next_start;

        let in_a = cur_a.filter(|&(sa, ea, _)| sa <= pos && pos < ea);
        let in_b = cur_b.filter(|&(sb, eb, _)| sb <= pos && pos < eb);

        let end_a = match (in_a, cur_a) {
            (Some((_, ea, _)), _) => ea,
            (None, Some((sa, _, _))) => sa,
            (None, None) => u32::MAX,
        };
        let end_b = match (in_b, cur_b) {
            (Some((_, eb, _)), _) => eb,
            (None, Some((sb, _, _))) => sb,
            (None, None) => u32::MAX,
        };
        let next_pos = end_a.min(end_b);
        if next_pos > pos {
            let depth = in_a.map_or(0.0, |x| x.2 as f64) + in_b.map_or(0.0, |x| x.2 as f64);
            if depth > 1e-7 {
                let d32 = depth as f32;
                if let Some(last) = out.last_mut() {
                    if last.1 == pos && (last.2 - d32).abs() <= 1e-6 {
                        last.1 = next_pos;
                    } else {
                        out.push((pos, next_pos, d32));
                    }
                } else {
                    out.push((pos, next_pos, d32));
                }
            }
            pos = next_pos;
        }
        if let Some((_, ea, _)) = cur_a {
            if ea <= pos {
                ia += 1;
            }
        }
        if let Some((_, eb, _)) = cur_b {
            if eb <= pos {
                ib += 1;
            }
        }
    }
    Some(out)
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

    /// Projects proper-pair unspliced `frag_span_rle` for a single target `strand` under `mode`.
    pub fn sense_frag_span_rle(&self, strand: Strand, mode: StrandMode) -> Vec<(u32, u32, f32)> {
        if self.frag_span_rle.iter().all(|v| v.is_empty()) {
            return Vec::new();
        }
        if mode == StrandMode::Unstranded || strand == Strand::Unstranded {
            return sum_rle_slices(&[
                &self.frag_span_rle[0],
                &self.frag_span_rle[1],
                &self.frag_span_rle[2],
                &self.frag_span_rle[3],
            ]);
        }
        let mut slices: SmallVec<[&[RleSeg]; 4]> = SmallVec::new();
        for (idx, rle) in self.frag_span_rle.iter().enumerate() {
            if rle.is_empty() {
                continue;
            }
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

    /// Projects sparse 3' poly(A)/poly(T) soft-clip positions `(pos, count)` for biological 3'
    /// TES on `strand` under `mode`. Returns empty for `Strand::Unstranded`.
    pub fn resolved_polya_clips_3p(&self, strand: Strand, mode: StrandMode) -> Vec<(u32, f32)> {
        match strand {
            Strand::Plus => project_read_ends(&self.polya_clips_plus, Strand::Plus, mode),
            Strand::Minus => project_read_ends(&self.polya_clips_minus, Strand::Minus, mode),
            Strand::Unstranded => Vec::new(),
        }
    }

    /// Projects raw splice junctions into strand-resolved `JunctionKey` entries, merging any
    /// duplicate keys and sorting deterministically by `JunctionKey`.
    pub fn resolved_junctions(&self, mode: StrandMode) -> Vec<(JunctionKey, JunctionStats)> {
        if self.junctions.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(JunctionKey, JunctionStats)> = Vec::with_capacity(self.junctions.len());
        for (raw_key, stats) in &self.junctions {
            let strand = resolve_junction_strand(raw_key, stats, mode);
            let jk = JunctionKey {
                donor: raw_key.donor,
                acceptor: raw_key.acceptor,
                strand,
            };
            out.push((jk, stats.clone()));
        }
        // `self.junctions` is already sorted by (donor, acceptor, xs_strand); stable TimSort runs in
        // near-O(N) while preserving exact xs_strand merge order for equal JunctionKeys.
        out.sort_by_key(|a| a.0);
        let mut write = 0usize;
        for read in 0..out.len() {
            if write > 0 && out[write - 1].0 == out[read].0 {
                let st = out[read].1.clone();
                out[write - 1].1.merge(&st);
            } else {
                if write != read {
                    out.swap(write, read);
                }
                write += 1;
            }
        }
        out.truncate(write);
        out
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
