//! `SketchStore` with deterministic zstd disk spill and Pass 2 `TileGroup` merging.

use crate::sketch::codec::{
    decode_nascent_tile_zst, decode_sample_tile_zst, encode_nascent_tile_zst,
    encode_sample_tile_zst, estimate_nascent_tile_bytes, estimate_sample_tile_bytes,
};
use crate::sketch::long_read::{
    decode_long_read_tile_zst, encode_long_read_tile_zst, estimate_long_read_tile_bytes,
    is_long_read_tile_empty, merge_two_long_read_tiles,
};
use crate::sketch::nascent::merge_sorted_pos_vals;
use crate::sketch::rna::{concat_coalesce_rle, merge_sorted_read_ends, sum_rle_slices, RlePair};
use crate::types::{
    ChromRegistry, CohortCalibration, CrossTileBridge, JunctionKey, JunctionStats,
    LongReadTileSketch, NascentTileSketch, RawJunctionKey, SampleTileSketch, Strand, StrandMode,
    TileGroup, TileSketch, TILE_SIZE,
};
use anyhow::{bail, Context, Result};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// Maximum 2 Mb tiles merged into a single `TileGroup` when connected only by unspliced
/// boundary coverage (`6 Mb`), preventing deep chromosomes from collapsing into one large group.
pub const MAX_TILES_PER_GROUP: usize = 3;

/// Hard cap on tiles merged into a single `TileGroup` even across spanning splice junctions
/// (`12 Mb`), bounding Pass-2 RSS while still covering >2.3 Mb human genes without clipping.
pub const MAX_JUNC_GROUP_TILES: usize = 6;

/// Default in-memory sketch budget (`16 GiB`) before spilling completed tiles to zstd on disk.
pub const DEFAULT_SPILL_BYTES: usize = 16 * 1024 * 1024 * 1024;

enum StoredSampleTile {
    InMemory {
        sketch: SampleTileSketch,
        est_bytes: usize,
    },
    Spilled(PathBuf),
}

type CrossTilePhasedStoreMap =
    BTreeMap<(usize, usize), BTreeMap<SmallVec<[RawJunctionKey; 4]>, u32>>;

enum StoredNascentTile {
    InMemory {
        sketch: Box<NascentTileSketch>,
        est_bytes: usize,
    },
    Spilled(PathBuf),
}

enum StoredLongReadTile {
    InMemory {
        sketch: LongReadTileSketch,
        est_bytes: usize,
    },
    Spilled(PathBuf),
}

/// Manages completed per-sample RNA, nascent, and long-read `TileSketch`es across all chromosomes,
/// spilling least-needed / largest in-memory sketches to `zstd`-compressed files inside a
/// `tempfile::TempDir` whenever `in_memory_bytes > spill_bytes_limit`.
pub struct SketchStore {
    num_rna: usize,
    num_nascent: usize,
    num_long_reads: usize,
    spill_dir: TempDir,
    spill_bytes_limit: usize,
    in_memory_bytes: usize,
    rna_tiles: BTreeMap<(usize, u32, usize), StoredSampleTile>,
    nascent_tiles: BTreeMap<(usize, u32, usize), StoredNascentTile>,
    long_read_tiles: BTreeMap<(usize, u32, usize), StoredLongReadTile>,
    bridges: BTreeMap<(usize, u32), CrossTileBridge>,
    cross_tile_phased: CrossTilePhasedStoreMap,
    chrom_lens: BTreeMap<usize, u32>,
}

impl SketchStore {
    /// Creates a `SketchStore` using the default `DEFAULT_SPILL_BYTES` (`16 GiB`) limit.
    pub fn new(num_rna: usize, num_nascent: usize) -> Result<Self> {
        Self::with_spill_limit(num_rna, num_nascent, DEFAULT_SPILL_BYTES)
    }

    /// Creates a `SketchStore` with a configurable spill threshold in bytes (useful for testing).
    pub fn with_spill_limit(
        num_rna: usize,
        num_nascent: usize,
        spill_bytes_limit: usize,
    ) -> Result<Self> {
        let spill_dir = tempfile::Builder::new()
            .prefix("confluence_sketch_")
            .tempdir()
            .context("failed to create temporary directory for tile spill")?;
        Ok(Self {
            num_rna,
            num_nascent,
            num_long_reads: 0,
            spill_dir,
            spill_bytes_limit,
            in_memory_bytes: 0,
            rna_tiles: BTreeMap::new(),
            nascent_tiles: BTreeMap::new(),
            long_read_tiles: BTreeMap::new(),
            bridges: BTreeMap::new(),
            cross_tile_phased: BTreeMap::new(),
            chrom_lens: BTreeMap::new(),
        })
    }

    /// Configures the expected number of long-read samples in this store (builder style).
    pub fn with_long_reads(mut self, num_long_reads: usize) -> Self {
        self.num_long_reads = self.num_long_reads.max(num_long_reads);
        self
    }

    /// Updates the expected number of long-read samples in this store.
    pub fn set_num_long_reads(&mut self, num_long_reads: usize) {
        self.num_long_reads = self.num_long_reads.max(num_long_reads);
    }

    #[inline]
    pub fn num_long_reads(&self) -> usize {
        self.num_long_reads
    }

    /// Registers chromosome lengths from `ChromRegistry` so `TileGroup.end` and boundary checks
    /// stay exact at chromosome ends.
    pub fn register_chrom_lengths(&mut self, chrom_reg: &ChromRegistry) {
        for (cid, &(_, len)) in chrom_reg.chroms.iter().enumerate() {
            if len > 0 {
                self.set_chrom_len(cid, len);
            }
        }
    }

    pub fn set_chrom_len(&mut self, chrom_id: usize, len: u32) {
        let entry = self.chrom_lens.entry(chrom_id).or_insert(0);
        if len > *entry {
            *entry = len;
        }
    }

    #[inline]
    pub fn in_memory_bytes(&self) -> usize {
        self.in_memory_bytes
    }

    #[inline]
    pub fn spill_bytes_limit(&self) -> usize {
        self.spill_bytes_limit
    }

    /// Lowers (or updates) the spill budget and immediately spills in-memory tiles until
    /// `in_memory_bytes <= budget` (e.g. `0` or `64 MB` before Pass 2 begins).
    pub fn flush_spill_to_budget(&mut self, budget: usize) -> Result<()> {
        self.spill_bytes_limit = budget;
        self.maybe_spill()
    }

    #[inline]
    pub fn spill_dir_path(&self) -> &Path {
        self.spill_dir.path()
    }

    pub fn spilled_tile_count(&self) -> usize {
        let rna_spilled = self
            .rna_tiles
            .values()
            .filter(|t| matches!(t, StoredSampleTile::Spilled(_)))
            .count();
        let nasc_spilled = self
            .nascent_tiles
            .values()
            .filter(|t| matches!(t, StoredNascentTile::Spilled(_)))
            .count();
        let lr_spilled = self
            .long_read_tiles
            .values()
            .filter(|t| matches!(t, StoredLongReadTile::Spilled(_)))
            .count();
        rna_spilled + nasc_spilled + lr_spilled
    }

    pub fn bridges(&self) -> impl Iterator<Item = &CrossTileBridge> {
        self.bridges.values()
    }

    pub fn insert_bridge(&mut self, bridge: CrossTileBridge) {
        if bridge.boundary_pos == 0 {
            return;
        }
        self.bridges
            .entry((bridge.chrom_id, bridge.boundary_pos))
            .and_modify(|existing| {
                existing.has_spanning_junction |= bridge.has_spanning_junction;
                existing.has_boundary_cov |= bridge.has_boundary_cov;
            })
            .or_insert(bridge);
    }

    pub fn insert_cross_tile_phased(
        &mut self,
        chrom_id: usize,
        sample_idx: usize,
        chain: SmallVec<[RawJunctionKey; 4]>,
        count: u32,
    ) {
        if chain.len() < 2 || count == 0 {
            return;
        }
        let map = self
            .cross_tile_phased
            .entry((chrom_id, sample_idx))
            .or_default();
        *map.entry(chain).or_insert(0) += count;
    }

    /// Inserts a finalized per-sample RNA tile sketch, spilling to zstd disk if needed.
    pub fn insert_rna_sample_tile(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: SampleTileSketch,
    ) -> Result<()> {
        if sample_idx >= self.num_rna {
            self.num_rna = sample_idx + 1;
        }
        if is_rna_tile_empty(&sketch) {
            return Ok(());
        }

        let key = (chrom_id, tile_idx, sample_idx);
        let merged = if let Some(prev) = self.rna_tiles.remove(&key) {
            let mut prev_sketch = match prev {
                StoredSampleTile::InMemory {
                    sketch: s,
                    est_bytes,
                } => {
                    self.in_memory_bytes = self.in_memory_bytes.saturating_sub(est_bytes);
                    s
                }
                StoredSampleTile::Spilled(path) => {
                    let f = File::open(&path)?;
                    let s = decode_sample_tile_zst(BufReader::new(f))?;
                    let _ = std::fs::remove_file(&path);
                    s
                }
            };
            merge_two_sample_tiles(&mut prev_sketch, sketch);
            prev_sketch
        } else {
            sketch
        };

        let est_bytes = estimate_sample_tile_bytes(&merged);
        self.in_memory_bytes += est_bytes;
        self.rna_tiles.insert(
            key,
            StoredSampleTile::InMemory {
                sketch: merged,
                est_bytes,
            },
        );
        self.maybe_spill()
    }

    /// Inserts a finalized per-sample nascent tile sketch, spilling to zstd disk if needed.
    pub fn insert_nascent_sample_tile(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: NascentTileSketch,
    ) -> Result<()> {
        if sample_idx >= self.num_nascent {
            self.num_nascent = sample_idx + 1;
        }
        if is_nascent_tile_empty(&sketch) {
            return Ok(());
        }

        let key = (chrom_id, tile_idx, sample_idx);
        let merged = if let Some(prev) = self.nascent_tiles.remove(&key) {
            let mut prev_sketch = match prev {
                StoredNascentTile::InMemory {
                    sketch: s,
                    est_bytes,
                } => {
                    self.in_memory_bytes = self.in_memory_bytes.saturating_sub(est_bytes);
                    *s
                }
                StoredNascentTile::Spilled(path) => {
                    let f = File::open(&path)?;
                    let s = decode_nascent_tile_zst(BufReader::new(f))?;
                    let _ = std::fs::remove_file(&path);
                    s
                }
            };
            merge_two_nascent_tiles(&mut prev_sketch, &sketch);
            prev_sketch
        } else {
            sketch
        };

        let est_bytes = estimate_nascent_tile_bytes(&merged);
        self.in_memory_bytes += est_bytes;
        self.nascent_tiles.insert(
            key,
            StoredNascentTile::InMemory {
                sketch: Box::new(merged),
                est_bytes,
            },
        );
        self.maybe_spill()
    }

    /// Inserts a finalized per-sample long-read tile sketch, spilling to zstd disk if needed.
    pub fn insert_long_read_sample_tile(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: LongReadTileSketch,
    ) -> Result<()> {
        if sample_idx >= self.num_long_reads {
            self.num_long_reads = sample_idx + 1;
        }
        if is_long_read_tile_empty(&sketch) {
            return Ok(());
        }

        let key = (chrom_id, tile_idx, sample_idx);
        let merged = if let Some(prev) = self.long_read_tiles.remove(&key) {
            let mut prev_sketch = match prev {
                StoredLongReadTile::InMemory {
                    sketch: s,
                    est_bytes,
                } => {
                    self.in_memory_bytes = self.in_memory_bytes.saturating_sub(est_bytes);
                    s
                }
                StoredLongReadTile::Spilled(path) => {
                    let f = File::open(&path)?;
                    let s = decode_long_read_tile_zst(BufReader::new(f))?;
                    let _ = std::fs::remove_file(&path);
                    s
                }
            };
            merge_two_long_read_tiles(&mut prev_sketch, &sketch);
            prev_sketch
        } else {
            sketch
        };

        let est_bytes = estimate_long_read_tile_bytes(&merged);
        self.in_memory_bytes += est_bytes;
        self.long_read_tiles.insert(
            key,
            StoredLongReadTile::InMemory {
                sketch: merged,
                est_bytes,
            },
        );
        self.maybe_spill()
    }

    /// Alias for `insert_long_read_sample_tile`.
    pub fn add_long_read_tile(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: LongReadTileSketch,
    ) -> Result<()> {
        self.insert_long_read_sample_tile(chrom_id, tile_idx, sample_idx, sketch)
    }

    /// Inserts a full multi-sample `TileSketch`.
    pub fn insert_tile(&mut self, tile: TileSketch) -> Result<()> {
        if tile.end > 0 {
            self.set_chrom_len(tile.chrom_id, tile.end);
        }
        for (s, rna) in tile.rna_samples.into_iter().enumerate() {
            self.insert_rna_sample_tile(tile.chrom_id, tile.tile_idx, s, rna)?;
        }
        for (m, nasc) in tile.nascent_samples.into_iter().enumerate() {
            self.insert_nascent_sample_tile(tile.chrom_id, tile.tile_idx, m, nasc)?;
        }
        for (l, lr) in tile.long_read_samples.into_iter().enumerate() {
            self.insert_long_read_sample_tile(tile.chrom_id, tile.tile_idx, l, lr)?;
        }
        Ok(())
    }

    fn maybe_spill(&mut self) -> Result<()> {
        if self.in_memory_bytes <= self.spill_bytes_limit {
            return Ok(());
        }

        #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
        enum Kind {
            Rna = 0,
            Nascent = 1,
            LongRead = 2,
        }

        let mut candidates: Vec<(usize, Kind, usize, u32, usize)> = Vec::new();
        for (&(c, t, s), entry) in &self.rna_tiles {
            if let StoredSampleTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::Rna, c, t, s));
            }
        }
        for (&(c, t, m), entry) in &self.nascent_tiles {
            if let StoredNascentTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::Nascent, c, t, m));
            }
        }
        for (&(c, t, l), entry) in &self.long_read_tiles {
            if let StoredLongReadTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::LongRead, c, t, l));
            }
        }

        // Spill largest tiles first, deterministic tie-breaking.
        candidates.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
        });

        for (_, kind, c, t, idx) in candidates {
            if self.in_memory_bytes <= self.spill_bytes_limit {
                break;
            }
            match kind {
                Kind::Rna => {
                    let key = (c, t, idx);
                    if let Some(StoredSampleTile::InMemory { sketch, est_bytes }) =
                        self.rna_tiles.remove(&key)
                    {
                        let path = self
                            .spill_dir
                            .path()
                            .join(format!("tile_rna_c{}_t{}_s{}.zst", c, t, idx));
                        let f = File::create(&path)?;
                        encode_sample_tile_zst(BufWriter::new(f), &sketch)?;
                        self.in_memory_bytes = self.in_memory_bytes.saturating_sub(est_bytes);
                        self.rna_tiles.insert(key, StoredSampleTile::Spilled(path));
                    }
                }
                Kind::Nascent => {
                    let key = (c, t, idx);
                    if let Some(StoredNascentTile::InMemory { sketch, est_bytes }) =
                        self.nascent_tiles.remove(&key)
                    {
                        let path = self
                            .spill_dir
                            .path()
                            .join(format!("tile_nasc_c{}_t{}_m{}.zst", c, t, idx));
                        let f = File::create(&path)?;
                        encode_nascent_tile_zst(BufWriter::new(f), &sketch)?;
                        self.in_memory_bytes = self.in_memory_bytes.saturating_sub(est_bytes);
                        self.nascent_tiles
                            .insert(key, StoredNascentTile::Spilled(path));
                    }
                }
                Kind::LongRead => {
                    let key = (c, t, idx);
                    if let Some(StoredLongReadTile::InMemory { sketch, est_bytes }) =
                        self.long_read_tiles.remove(&key)
                    {
                        let path = self
                            .spill_dir
                            .path()
                            .join(format!("tile_lr_c{}_t{}_l{}.zst", c, t, idx));
                        let f = File::create(&path)?;
                        encode_long_read_tile_zst(BufWriter::new(f), &sketch)?;
                        self.in_memory_bytes = self.in_memory_bytes.saturating_sub(est_bytes);
                        self.long_read_tiles
                            .insert(key, StoredLongReadTile::Spilled(path));
                    }
                }
            }
        }

        Ok(())
    }

    fn load_rna_sample_tile(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
    ) -> Result<Option<SampleTileSketch>> {
        match self.rna_tiles.get(&(chrom_id, tile_idx, sample_idx)) {
            None => Ok(None),
            Some(StoredSampleTile::InMemory { sketch, .. }) => Ok(Some(sketch.clone())),
            Some(StoredSampleTile::Spilled(path)) => {
                let f = File::open(path)
                    .with_context(|| format!("failed to open spilled RNA tile {:?}", path))?;
                let decoded = decode_sample_tile_zst(BufReader::new(f))?;
                Ok(Some(decoded))
            }
        }
    }

    fn load_nascent_sample_tile(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
    ) -> Result<Option<NascentTileSketch>> {
        match self.nascent_tiles.get(&(chrom_id, tile_idx, sample_idx)) {
            None => Ok(None),
            Some(StoredNascentTile::InMemory { sketch, .. }) => Ok(Some(sketch.as_ref().clone())),
            Some(StoredNascentTile::Spilled(path)) => {
                let f = File::open(path)
                    .with_context(|| format!("failed to open spilled nascent tile {:?}", path))?;
                let decoded = decode_nascent_tile_zst(BufReader::new(f))?;
                Ok(Some(decoded))
            }
        }
    }

    fn load_long_read_sample_tile(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
    ) -> Result<Option<LongReadTileSketch>> {
        match self.long_read_tiles.get(&(chrom_id, tile_idx, sample_idx)) {
            None => Ok(None),
            Some(StoredLongReadTile::InMemory { sketch, .. }) => Ok(Some(sketch.clone())),
            Some(StoredLongReadTile::Spilled(path)) => {
                let f = File::open(path)
                    .with_context(|| format!("failed to open spilled long-read tile {:?}", path))?;
                let decoded = decode_long_read_tile_zst(BufReader::new(f))?;
                Ok(Some(decoded))
            }
        }
    }

    /// Loads (decompressing if spilled) a full `TileSketch` for `(chrom_id, tile_idx)`.
    pub fn load_tile(&self, chrom_id: usize, tile_idx: u32) -> Result<TileSketch> {
        let start = tile_idx.saturating_mul(TILE_SIZE);
        let raw_end = tile_idx.saturating_add(1).saturating_mul(TILE_SIZE);
        let end = match self.chrom_lens.get(&chrom_id).copied().filter(|&l| l > 0) {
            Some(len) => raw_end.min(len),
            None => raw_end,
        };

        let mut rna_samples = Vec::with_capacity(self.num_rna);
        for s in 0..self.num_rna {
            rna_samples.push(
                self.load_rna_sample_tile(chrom_id, tile_idx, s)?
                    .unwrap_or_default(),
            );
        }

        let mut nascent_samples = Vec::with_capacity(self.num_nascent);
        for m in 0..self.num_nascent {
            nascent_samples.push(
                self.load_nascent_sample_tile(chrom_id, tile_idx, m)?
                    .unwrap_or_default(),
            );
        }

        let mut long_read_samples = Vec::with_capacity(self.num_long_reads);
        for l in 0..self.num_long_reads {
            long_read_samples.push(
                self.load_long_read_sample_tile(chrom_id, tile_idx, l)?
                    .unwrap_or_default(),
            );
        }

        Ok(TileSketch {
            chrom_id,
            tile_idx,
            start,
            end,
            rna_samples,
            nascent_samples,
            long_read_samples,
        })
    }

    /// Builds connected components of adjacent `tile_idx`es bridged by `CrossTileBridge`s,
    /// returning deterministic `(chrom_id, tile_indices)` groups so >200 kb genes/introns
    /// spanning multiple 2 Mb tiles merge seamlessly with zero clipping.
    pub fn build_tile_groups(&self, chrom_reg: &ChromRegistry) -> Vec<(usize, Vec<u32>)> {
        let mut all_chroms: BTreeSet<usize> = BTreeSet::new();
        for cid in 0..chrom_reg.num_chroms() {
            all_chroms.insert(cid);
        }
        for &(cid, _, _) in self.rna_tiles.keys() {
            all_chroms.insert(cid);
        }
        for &(cid, _, _) in self.nascent_tiles.keys() {
            all_chroms.insert(cid);
        }
        for &(cid, _, _) in self.long_read_tiles.keys() {
            all_chroms.insert(cid);
        }
        for &(cid, _) in self.bridges.keys() {
            all_chroms.insert(cid);
        }

        let mut groups = Vec::new();
        for chrom_id in all_chroms {
            let mut active_tiles: BTreeSet<u32> = BTreeSet::new();
            for (&(c, t, _), _) in self
                .rna_tiles
                .range((chrom_id, 0, 0)..=(chrom_id, u32::MAX, usize::MAX))
            {
                if c == chrom_id {
                    active_tiles.insert(t);
                }
            }
            for (&(c, t, _), _) in self
                .nascent_tiles
                .range((chrom_id, 0, 0)..=(chrom_id, u32::MAX, usize::MAX))
            {
                if c == chrom_id {
                    active_tiles.insert(t);
                }
            }
            for (&(c, t, _), _) in self
                .long_read_tiles
                .range((chrom_id, 0, 0)..=(chrom_id, u32::MAX, usize::MAX))
            {
                if c == chrom_id {
                    active_tiles.insert(t);
                }
            }

            let chrom_len = chrom_reg
                .len_of(chrom_id)
                .filter(|&l| l > 0)
                .or_else(|| self.chrom_lens.get(&chrom_id).copied().filter(|&l| l > 0))
                .unwrap_or(0);

            let mut bridged_right_tiles: BTreeSet<u32> = BTreeSet::new();
            let mut spanning_junction_right_tiles: BTreeSet<u32> = BTreeSet::new();
            for (&(c, bpos), bridge) in self.bridges.range((chrom_id, 0)..=(chrom_id, u32::MAX)) {
                if c != chrom_id || (!bridge.has_spanning_junction && !bridge.has_boundary_cov) {
                    continue;
                }
                if bpos == 0 || bpos % TILE_SIZE != 0 {
                    continue;
                }
                if chrom_len > 0 && bpos >= chrom_len {
                    continue;
                }
                let k = bpos / TILE_SIZE;
                if chrom_len == 0 && !active_tiles.contains(&k) && !bridge.has_spanning_junction {
                    continue;
                }
                bridged_right_tiles.insert(k);
                if bridge.has_spanning_junction {
                    spanning_junction_right_tiles.insert(k);
                }
                active_tiles.insert(k - 1);
                active_tiles.insert(k);
            }

            if active_tiles.is_empty() {
                continue;
            }

            let mut cur_group: Vec<u32> = Vec::new();
            for t in active_tiles {
                if let Some(&prev) = cur_group.last() {
                    let is_bridged = t == prev + 1 && bridged_right_tiles.contains(&t);
                    let is_junc_bridged = spanning_junction_right_tiles.contains(&t);
                    if is_bridged
                        && cur_group.len() < MAX_JUNC_GROUP_TILES
                        && (cur_group.len() < MAX_TILES_PER_GROUP || is_junc_bridged)
                    {
                        cur_group.push(t);
                        continue;
                    }
                    groups.push((chrom_id, std::mem::take(&mut cur_group)));
                }
                cur_group.push(t);
            }
            if !cur_group.is_empty() {
                groups.push((chrom_id, cur_group));
            }
        }

        groups
    }

    /// Loads (decompressing from zstd if spilled) and merges the tiles in `tile_indices`
    /// into one contiguous `TileGroup` ready for `BoundaryNet` and `SpliceGraph`.
    pub fn materialize_tile_group(
        &self,
        chrom_id: usize,
        tile_indices: &[u32],
        calib: &CohortCalibration,
    ) -> Result<TileGroup> {
        if tile_indices.is_empty() {
            bail!("cannot materialize empty tile_indices for chrom_id {chrom_id}");
        }

        let mut sorted_tiles = tile_indices.to_vec();
        sorted_tiles.sort_unstable();
        sorted_tiles.dedup();

        let start = sorted_tiles[0].saturating_mul(TILE_SIZE);
        let raw_end = sorted_tiles
            .last()
            .unwrap()
            .saturating_add(1)
            .saturating_mul(TILE_SIZE);
        let end = match self.chrom_lens.get(&chrom_id).copied().filter(|&l| l > 0) {
            Some(len) => raw_end.min(len),
            None => raw_end,
        };

        let n_rna = self.num_rna.max(calib.num_rna());
        let n_nasc = self.num_nascent.max(calib.num_nascent());
        let n_lr = self.num_long_reads.max(calib.num_long_reads());

        let mut rna_samples = Vec::with_capacity(n_rna);
        for s in 0..n_rna {
            let mut merged = SampleTileSketch::default();
            let mut subpath_agg: BTreeMap<SmallVec<[u32; 4]>, u32> = BTreeMap::new();

            for &t in &sorted_tiles {
                if let Some(tile_s) = self.load_rna_sample_tile(chrom_id, t, s)? {
                    for o in 0..4 {
                        concat_coalesce_rle(&mut merged.cov_rle[o], &tile_s.cov_rle[o]);
                    }
                    merge_sorted_read_ends(&mut merged.starts_5p, &tile_s.starts_5p);
                    merge_sorted_read_ends(&mut merged.ends_3p, &tile_s.ends_3p);

                    let junc_offset = merged.junctions.len() as u32;
                    let can_append_direct = merged
                        .junctions
                        .last()
                        .zip(tile_s.junctions.first())
                        .map(|(a, b)| a.0 < b.0)
                        .unwrap_or(true);

                    if can_append_direct {
                        merged.junctions.extend(tile_s.junctions);
                        for (chain, cnt) in tile_s.phased_subpaths {
                            let shifted: SmallVec<[u32; 4]> =
                                chain.into_iter().map(|idx| idx + junc_offset).collect();
                            *subpath_agg.entry(shifted).or_insert(0) += cnt;
                        }
                    } else {
                        // Fallback when tiles aren't strictly disjoint in junction donor space:
                        // lift existing index chains back to RawJunctionKey before merging junctions.
                        let old_keys: Vec<RawJunctionKey> =
                            merged.junctions.iter().map(|(k, _)| *k).collect();
                        let mut raw_existing: Vec<(SmallVec<[RawJunctionKey; 4]>, u32)> =
                            Vec::with_capacity(subpath_agg.len());
                        for (chain, cnt) in std::mem::take(&mut subpath_agg) {
                            let rk_chain: SmallVec<[RawJunctionKey; 4]> = chain
                                .into_iter()
                                .filter_map(|idx| old_keys.get(idx as usize).copied())
                                .collect();
                            if rk_chain.len() >= 2 {
                                raw_existing.push((rk_chain, cnt));
                            }
                        }

                        let mut jmap: BTreeMap<RawJunctionKey, JunctionStats> =
                            merged.junctions.into_iter().collect();
                        for (k, st) in &tile_s.junctions {
                            jmap.entry(*k)
                                .and_modify(|e| e.merge(st))
                                .or_insert_with(|| st.clone());
                        }
                        merged.junctions = jmap.into_iter().collect();

                        for (rk_chain, cnt) in raw_existing {
                            let remapped: SmallVec<[u32; 4]> = rk_chain
                                .into_iter()
                                .filter_map(|rk| {
                                    merged
                                        .junctions
                                        .binary_search_by(|(mk, _)| mk.cmp(&rk))
                                        .ok()
                                        .map(|ni| ni as u32)
                                })
                                .collect();
                            if remapped.len() >= 2 {
                                *subpath_agg.entry(remapped).or_insert(0) += cnt;
                            }
                        }
                        for (chain, cnt) in tile_s.phased_subpaths {
                            let remapped: SmallVec<[u32; 4]> = chain
                                .into_iter()
                                .filter_map(|idx| {
                                    let rk = &tile_s.junctions.get(idx as usize)?.0;
                                    merged
                                        .junctions
                                        .binary_search_by(|(mk, _)| mk.cmp(rk))
                                        .ok()
                                        .map(|ni| ni as u32)
                                })
                                .collect();
                            if remapped.len() >= 2 {
                                *subpath_agg.entry(remapped).or_insert(0) += cnt;
                            }
                        }
                    }
                }
            }

            // Resolve cross-tile phased subpaths spanning across tiles in this TileGroup.
            if let Some(cross_map) = self.cross_tile_phased.get(&(chrom_id, s)) {
                for (raw_chain, &cnt) in cross_map {
                    let mut idx_chain: SmallVec<[u32; 4]> =
                        SmallVec::with_capacity(raw_chain.len());
                    let mut all_found = true;
                    for rk in raw_chain {
                        if let Ok(pos) = merged.junctions.binary_search_by(|(k, _)| k.cmp(rk)) {
                            idx_chain.push(pos as u32);
                        } else {
                            all_found = false;
                            break;
                        }
                    }
                    if all_found && idx_chain.len() >= 2 {
                        *subpath_agg.entry(idx_chain).or_insert(0) += cnt;
                    }
                }
            }

            merged.phased_subpaths = subpath_agg.into_iter().collect();
            rna_samples.push(merged);
        }

        let mut nascent_samples = Vec::with_capacity(n_nasc);
        for m in 0..n_nasc {
            let mut merged = NascentTileSketch::default();
            for &t in &sorted_tiles {
                if let Some(tile_m) = self.load_nascent_sample_tile(chrom_id, t, m)? {
                    merge_two_nascent_tiles(&mut merged, &tile_m);
                }
            }
            nascent_samples.push(merged);
        }

        let mut long_read_samples = Vec::with_capacity(n_lr);
        for l in 0..n_lr {
            let mut merged = LongReadTileSketch::default();
            for &t in &sorted_tiles {
                if let Some(tile_l) = self.load_long_read_sample_tile(chrom_id, t, l)? {
                    merge_two_long_read_tiles(&mut merged, &tile_l);
                }
            }
            long_read_samples.push(merged);
        }

        Ok(TileGroup {
            chrom_id,
            start,
            end,
            tile_indices: sorted_tiles,
            rna_samples,
            nascent_samples,
            long_read_samples,
        })
    }
}

fn is_rna_tile_empty(s: &SampleTileSketch) -> bool {
    s.cov_rle.iter().all(|v| v.is_empty())
        && s.starts_5p.is_empty()
        && s.ends_3p.is_empty()
        && s.junctions.is_empty()
        && s.phased_subpaths.is_empty()
}

fn is_nascent_tile_empty(n: &NascentTileSketch) -> bool {
    n.plus_5p_1bp.is_empty()
        && n.minus_5p_1bp.is_empty()
        && n.plus_3p_1bp.is_empty()
        && n.minus_3p_1bp.is_empty()
        && n.plus_body_1bp.is_empty()
        && n.minus_body_1bp.is_empty()
        && n.plus_5p_10bp.is_empty()
        && n.minus_5p_10bp.is_empty()
        && n.plus_3p_10bp.is_empty()
        && n.minus_3p_10bp.is_empty()
        && n.plus_body_10bp.is_empty()
        && n.minus_body_10bp.is_empty()
}

fn merge_two_sample_tiles(dst: &mut SampleTileSketch, src: SampleTileSketch) {
    for o in 0..4 {
        if !src.cov_rle[o].is_empty() {
            dst.cov_rle[o] = sum_rle_slices(&[&dst.cov_rle[o], &src.cov_rle[o]]);
        }
    }
    merge_sorted_read_ends(&mut dst.starts_5p, &src.starts_5p);
    merge_sorted_read_ends(&mut dst.ends_3p, &src.ends_3p);

    if !src.junctions.is_empty() || !src.phased_subpaths.is_empty() {
        let old_dst_junctions = std::mem::take(&mut dst.junctions);
        let mut jmap: BTreeMap<RawJunctionKey, JunctionStats> =
            old_dst_junctions.iter().cloned().collect();
        for (k, st) in &src.junctions {
            jmap.entry(*k)
                .and_modify(|e| e.merge(st))
                .or_insert_with(|| st.clone());
        }
        dst.junctions = jmap.into_iter().collect();

        let mut subpath_agg: BTreeMap<SmallVec<[u32; 4]>, u32> = BTreeMap::new();
        for (chain, cnt) in std::mem::take(&mut dst.phased_subpaths) {
            let remapped: SmallVec<[u32; 4]> = chain
                .into_iter()
                .filter_map(|i| {
                    let k = &old_dst_junctions.get(i as usize)?.0;
                    dst.junctions
                        .binary_search_by(|(mk, _)| mk.cmp(k))
                        .ok()
                        .map(|ni| ni as u32)
                })
                .collect();
            if remapped.len() >= 2 {
                *subpath_agg.entry(remapped).or_insert(0) += cnt;
            }
        }
        for (chain, cnt) in src.phased_subpaths {
            let remapped: SmallVec<[u32; 4]> = chain
                .into_iter()
                .filter_map(|i| {
                    let k = &src.junctions.get(i as usize)?.0;
                    dst.junctions
                        .binary_search_by(|(mk, _)| mk.cmp(k))
                        .ok()
                        .map(|ni| ni as u32)
                })
                .collect();
            if remapped.len() >= 2 {
                *subpath_agg.entry(remapped).or_insert(0) += cnt;
            }
        }
        dst.phased_subpaths = subpath_agg.into_iter().collect();
    }
}

fn merge_two_nascent_tiles(dst: &mut NascentTileSketch, src: &NascentTileSketch) {
    merge_sorted_pos_vals(&mut dst.plus_5p_1bp, &src.plus_5p_1bp);
    merge_sorted_pos_vals(&mut dst.minus_5p_1bp, &src.minus_5p_1bp);
    merge_sorted_pos_vals(&mut dst.plus_3p_1bp, &src.plus_3p_1bp);
    merge_sorted_pos_vals(&mut dst.minus_3p_1bp, &src.minus_3p_1bp);
    merge_sorted_pos_vals(&mut dst.plus_body_1bp, &src.plus_body_1bp);
    merge_sorted_pos_vals(&mut dst.minus_body_1bp, &src.minus_body_1bp);

    merge_sorted_pos_vals(&mut dst.plus_5p_10bp, &src.plus_5p_10bp);
    merge_sorted_pos_vals(&mut dst.minus_5p_10bp, &src.minus_5p_10bp);
    merge_sorted_pos_vals(&mut dst.plus_3p_10bp, &src.plus_3p_10bp);
    merge_sorted_pos_vals(&mut dst.minus_3p_10bp, &src.minus_3p_10bp);
    merge_sorted_pos_vals(&mut dst.plus_body_10bp, &src.plus_body_10bp);
    merge_sorted_pos_vals(&mut dst.minus_body_10bp, &src.minus_body_10bp);
}

// ---------------------------------------------------------------------------
// TileGroup Projection Helpers (using CohortCalibration)
// ---------------------------------------------------------------------------

impl TileGroup {
    #[inline]
    fn rna_strand_mode(&self, sample_idx: usize, calib: &CohortCalibration) -> StrandMode {
        calib
            .rna
            .get(sample_idx)
            .map(|c| c.strand_mode)
            .unwrap_or(StrandMode::Unstranded)
    }

    pub fn rna_sense_antisense_cov(
        &self,
        sample_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> RlePair {
        match self.rna_samples.get(sample_idx) {
            Some(s) => s.sense_antisense_cov_rle(strand, self.rna_strand_mode(sample_idx, calib)),
            None => (Vec::new(), Vec::new()),
        }
    }

    pub fn rna_resolved_starts_5p(
        &self,
        sample_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Vec<(u32, f32)> {
        match self.rna_samples.get(sample_idx) {
            Some(s) => s.resolved_starts_5p(strand, self.rna_strand_mode(sample_idx, calib)),
            None => Vec::new(),
        }
    }

    pub fn rna_resolved_ends_3p(
        &self,
        sample_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Vec<(u32, f32)> {
        match self.rna_samples.get(sample_idx) {
            Some(s) => s.resolved_ends_3p(strand, self.rna_strand_mode(sample_idx, calib)),
            None => Vec::new(),
        }
    }

    pub fn rna_resolved_junctions(
        &self,
        sample_idx: usize,
        calib: &CohortCalibration,
    ) -> Vec<(JunctionKey, JunctionStats)> {
        match self.rna_samples.get(sample_idx) {
            Some(s) => s.resolved_junctions(self.rna_strand_mode(sample_idx, calib)),
            None => Vec::new(),
        }
    }

    pub fn nascent_active_1bp(
        &self,
        nasc_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Vec<(u32, f32)> {
        match (
            self.nascent_samples.get(nasc_idx),
            calib.nascent.get(nasc_idx),
        ) {
            (Some(n), Some(nc)) => n.resolved_signal_1bp(strand, nc.polarity, nc.resolution),
            _ => Vec::new(),
        }
    }

    /// Zero-copy slice lookup of 1-bp active nascent signal for `Strand::Plus` or `Strand::Minus`.
    /// Returns `None` for `Strand::Unstranded` or out-of-range sample indices.
    pub fn nascent_active_1bp_slice(
        &self,
        nasc_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Option<&[(u32, f32)]> {
        match (
            self.nascent_samples.get(nasc_idx),
            calib.nascent.get(nasc_idx),
        ) {
            (Some(n), Some(nc)) => n.resolved_signal_1bp_slice(strand, nc.polarity, nc.resolution),
            _ => None,
        }
    }

    pub fn nascent_active_10bp(
        &self,
        nasc_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Vec<(u32, f32)> {
        match (
            self.nascent_samples.get(nasc_idx),
            calib.nascent.get(nasc_idx),
        ) {
            (Some(n), Some(nc)) => n.resolved_signal_10bp(strand, nc.polarity, nc.resolution),
            _ => Vec::new(),
        }
    }
}
