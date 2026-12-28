//! `SketchStore` with deterministic zstd disk spill and Pass 2 `TileGroup` merging.

use crate::sketch::codec::{
    decode_nascent_tile_zst_slice, decode_sample_tile_zst_slice, encode_nascent_tile_zst_vec,
    encode_sample_tile_zst_vec, estimate_nascent_tile_bytes, estimate_sample_tile_bytes,
};
use crate::sketch::long_read::{
    decode_long_read_tile_zst_slice, encode_long_read_tile_zst_vec, estimate_long_read_tile_bytes,
    is_long_read_tile_empty, merge_two_long_read_tiles,
};
use crate::sketch::nascent::merge_sorted_pos_vals;
use crate::sketch::rna::{concat_coalesce_rle, merge_sorted_read_ends, sum_rle_slices, RlePair};
use crate::types::{
    ChromRegistry, CohortCalibration, CrossTileBridge, JunctionKey, JunctionStats,
    LongReadTileSketch, NascentTileSketch, RawJunctionKey, SampleTileSketch, Strand, StrandMode,
    TileGroup, TileSketch, TileSnvJuncLink, TileSnvPairLink, TileSnvSite, TILE_SIZE,
};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use tempfile::TempDir;

/// Maximum 2 Mb tiles merged into a single `TileGroup` when connected only by unspliced
/// boundary coverage (`6 Mb`), preventing deep chromosomes from collapsing into one large group.
pub const MAX_TILES_PER_GROUP: usize = 3;

/// Hard cap on tiles merged into a single `TileGroup` even across spanning splice junctions
/// (`12 Mb`), bounding Pass-2 RSS while still covering >2.3 Mb human genes without clipping.
pub const MAX_JUNC_GROUP_TILES: usize = 6;

/// Default in-memory sketch budget (`16 GiB`) before spilling completed tiles to zstd on disk.
pub const DEFAULT_SPILL_BYTES: usize = 16 * 1024 * 1024 * 1024;

#[allow(clippy::large_enum_variant)]
enum StoredSampleTile {
    InMemory {
        sketch: Box<SampleTileSketch>,
        est_bytes: usize,
    },
    Spilled {
        path: PathBuf,
        work_weight: usize,
    },
}

#[inline]
fn rna_tile_work_weight(sketch: &SampleTileSketch, est_bytes: usize) -> usize {
    est_bytes
        .saturating_add(sketch.junctions.len().saturating_mul(256))
        .saturating_add(sketch.phased_subpaths.len().saturating_mul(128))
}

#[inline]
fn long_read_tile_work_weight(sketch: &LongReadTileSketch, est_bytes: usize) -> usize {
    est_bytes
        .saturating_add(sketch.chains.len().saturating_mul(128))
        .saturating_add(sketch.junctions.len().saturating_mul(256))
}

type CrossTilePhasedStoreMap =
    BTreeMap<(usize, usize), BTreeMap<SmallVec<[RawJunctionKey; 4]>, u32>>;

enum StoredNascentTile {
    InMemory {
        sketch: Box<NascentTileSketch>,
        est_bytes: usize,
    },
    Spilled {
        path: PathBuf,
        work_weight: usize,
    },
}

enum StoredLongReadTile {
    InMemory {
        sketch: LongReadTileSketch,
        est_bytes: usize,
    },
    Spilled {
        path: PathBuf,
        work_weight: usize,
    },
}

/// Manages completed per-sample RNA, nascent, and long-read `TileSketch`es across all chromosomes,
/// spilling least-needed / largest in-memory sketches to `zstd`-compressed files inside a
/// `tempfile::TempDir` whenever `in_memory_bytes > spill_bytes_limit`.
pub struct SketchStore {
    num_rna: AtomicUsize,
    num_nascent: AtomicUsize,
    num_long_reads: AtomicUsize,
    spill_dir: TempDir,
    spill_bytes_limit: AtomicUsize,
    in_memory_bytes: AtomicUsize,
    spill_mtx: Mutex<()>,
    rna_tiles: Mutex<BTreeMap<(usize, u32, usize), StoredSampleTile>>,
    nascent_tiles: Mutex<BTreeMap<(usize, u32, usize), StoredNascentTile>>,
    long_read_tiles: Mutex<BTreeMap<(usize, u32, usize), StoredLongReadTile>>,
    bridges: Mutex<BTreeMap<(usize, u32), CrossTileBridge>>,
    cross_tile_phased: Mutex<CrossTilePhasedStoreMap>,
    chrom_lens: Mutex<BTreeMap<usize, u32>>,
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
            num_rna: AtomicUsize::new(num_rna),
            num_nascent: AtomicUsize::new(num_nascent),
            num_long_reads: AtomicUsize::new(0),
            spill_dir,
            spill_bytes_limit: AtomicUsize::new(spill_bytes_limit),
            in_memory_bytes: AtomicUsize::new(0),
            spill_mtx: Mutex::new(()),
            rna_tiles: Mutex::new(BTreeMap::new()),
            nascent_tiles: Mutex::new(BTreeMap::new()),
            long_read_tiles: Mutex::new(BTreeMap::new()),
            bridges: Mutex::new(BTreeMap::new()),
            cross_tile_phased: Mutex::new(BTreeMap::new()),
            chrom_lens: Mutex::new(BTreeMap::new()),
        })
    }

    /// Configures the expected number of long-read samples in this store (builder style).
    pub fn with_long_reads(self, num_long_reads: usize) -> Self {
        self.num_long_reads
            .fetch_max(num_long_reads, Ordering::Relaxed);
        self
    }

    /// Updates the expected number of long-read samples in this store.
    pub fn set_num_long_reads(&mut self, num_long_reads: usize) {
        self.num_long_reads
            .fetch_max(num_long_reads, Ordering::Relaxed);
    }

    #[inline]
    pub fn num_long_reads(&self) -> usize {
        self.num_long_reads.load(Ordering::Relaxed)
    }

    /// Registers chromosome lengths from `ChromRegistry` so `TileGroup.end` and boundary checks
    /// stay exact at chromosome ends.
    pub fn register_chrom_lengths(&self, chrom_reg: &ChromRegistry) {
        for (cid, &(_, len)) in chrom_reg.chroms.iter().enumerate() {
            if len > 0 {
                self.set_chrom_len_concurrent(cid, len);
            }
        }
    }

    pub fn set_chrom_len(&mut self, chrom_id: usize, len: u32) {
        self.set_chrom_len_concurrent(chrom_id, len);
    }

    pub fn set_chrom_len_concurrent(&self, chrom_id: usize, len: u32) {
        let mut guard = self.chrom_lens.lock().unwrap();
        let entry = guard.entry(chrom_id).or_insert(0);
        if len > *entry {
            *entry = len;
        }
    }

    #[inline]
    pub fn in_memory_bytes(&self) -> usize {
        self.in_memory_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn spill_bytes_limit(&self) -> usize {
        self.spill_bytes_limit.load(Ordering::Relaxed)
    }

    /// Lowers (or updates) the spill budget and immediately spills in-memory tiles in parallel
    /// until `in_memory_bytes <= budget` (e.g. `0` or `64 MB` before Pass 2 begins).
    pub fn flush_spill_to_budget(&mut self, budget: usize) -> Result<()> {
        self.spill_bytes_limit.store(budget, Ordering::Relaxed);
        let cur = self.in_memory_bytes.load(Ordering::Relaxed);
        if cur <= budget {
            return Ok(());
        }

        #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
        enum Kind {
            Rna = 0,
            Nascent = 1,
            LongRead = 2,
        }
        #[allow(clippy::large_enum_variant)]
        enum PoppedTile {
            Rna {
                key: (usize, u32, usize),
                sketch: Box<SampleTileSketch>,
                est_bytes: usize,
            },
            Nascent {
                key: (usize, u32, usize),
                sketch: Box<NascentTileSketch>,
                est_bytes: usize,
            },
            LongRead {
                key: (usize, u32, usize),
                sketch: LongReadTileSketch,
                est_bytes: usize,
            },
        }

        let mut candidates: Vec<(usize, Kind, usize, u32, usize)> = Vec::new();
        for (&(c, t, s), entry) in self.rna_tiles.get_mut().unwrap().iter() {
            if let StoredSampleTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::Rna, c, t, s));
            }
        }
        for (&(c, t, m), entry) in self.nascent_tiles.get_mut().unwrap().iter() {
            if let StoredNascentTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::Nascent, c, t, m));
            }
        }
        for (&(c, t, l), entry) in self.long_read_tiles.get_mut().unwrap().iter() {
            if let StoredLongReadTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::LongRead, c, t, l));
            }
        }
        candidates.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
        });

        let mut rem_bytes = cur;
        let mut to_spill: Vec<PoppedTile> = Vec::new();
        for (_, kind, c, t, idx) in candidates {
            if rem_bytes <= budget {
                break;
            }
            let key = (c, t, idx);
            match kind {
                Kind::Rna => {
                    if let Some(StoredSampleTile::InMemory { sketch, est_bytes }) =
                        self.rna_tiles.get_mut().unwrap().remove(&key)
                    {
                        rem_bytes = rem_bytes.saturating_sub(est_bytes);
                        to_spill.push(PoppedTile::Rna {
                            key,
                            sketch,
                            est_bytes,
                        });
                    }
                }
                Kind::Nascent => {
                    if let Some(StoredNascentTile::InMemory { sketch, est_bytes }) =
                        self.nascent_tiles.get_mut().unwrap().remove(&key)
                    {
                        rem_bytes = rem_bytes.saturating_sub(est_bytes);
                        to_spill.push(PoppedTile::Nascent {
                            key,
                            sketch,
                            est_bytes,
                        });
                    }
                }
                Kind::LongRead => {
                    if let Some(StoredLongReadTile::InMemory { sketch, est_bytes }) =
                        self.long_read_tiles.get_mut().unwrap().remove(&key)
                    {
                        rem_bytes = rem_bytes.saturating_sub(est_bytes);
                        to_spill.push(PoppedTile::LongRead {
                            key,
                            sketch,
                            est_bytes,
                        });
                    }
                }
            }
        }

        struct EncodedSpillTile {
            kind: Kind,
            key: (usize, u32, usize),
            path: PathBuf,
            est_bytes: usize,
            work_weight: usize,
        }

        let spill_dir = self.spill_dir.path();
        let encoded: Vec<EncodedSpillTile> = to_spill
            .into_par_iter()
            .map(|item| -> Result<EncodedSpillTile> {
                match item {
                    PoppedTile::Rna {
                        key: key @ (c, t, idx),
                        sketch,
                        est_bytes,
                    } => {
                        let work_weight = rna_tile_work_weight(&sketch, est_bytes);
                        let path = spill_dir.join(format!("tile_rna_c{}_t{}_s{}.zst", c, t, idx));
                        let bytes = encode_sample_tile_zst_vec(&sketch)?;
                        std::fs::write(&path, &bytes)?;
                        Ok(EncodedSpillTile {
                            kind: Kind::Rna,
                            key,
                            path,
                            est_bytes,
                            work_weight,
                        })
                    }
                    PoppedTile::Nascent {
                        key: key @ (c, t, idx),
                        sketch,
                        est_bytes,
                    } => {
                        let path = spill_dir.join(format!("tile_nasc_c{}_t{}_m{}.zst", c, t, idx));
                        let bytes = encode_nascent_tile_zst_vec(&sketch)?;
                        std::fs::write(&path, &bytes)?;
                        Ok(EncodedSpillTile {
                            kind: Kind::Nascent,
                            key,
                            path,
                            est_bytes,
                            work_weight: est_bytes,
                        })
                    }
                    PoppedTile::LongRead {
                        key: key @ (c, t, idx),
                        sketch,
                        est_bytes,
                    } => {
                        let work_weight = long_read_tile_work_weight(&sketch, est_bytes);
                        let path = spill_dir.join(format!("tile_lr_c{}_t{}_l{}.zst", c, t, idx));
                        let bytes = encode_long_read_tile_zst_vec(&sketch)?;
                        std::fs::write(&path, &bytes)?;
                        Ok(EncodedSpillTile {
                            kind: Kind::LongRead,
                            key,
                            path,
                            est_bytes,
                            work_weight,
                        })
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;

        for item in encoded {
            self.in_memory_bytes
                .fetch_sub(item.est_bytes, Ordering::Relaxed);
            match item.kind {
                Kind::Rna => {
                    self.rna_tiles.get_mut().unwrap().insert(
                        item.key,
                        StoredSampleTile::Spilled {
                            path: item.path,
                            work_weight: item.work_weight,
                        },
                    );
                }
                Kind::Nascent => {
                    self.nascent_tiles.get_mut().unwrap().insert(
                        item.key,
                        StoredNascentTile::Spilled {
                            path: item.path,
                            work_weight: item.work_weight,
                        },
                    );
                }
                Kind::LongRead => {
                    self.long_read_tiles.get_mut().unwrap().insert(
                        item.key,
                        StoredLongReadTile::Spilled {
                            path: item.path,
                            work_weight: item.work_weight,
                        },
                    );
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn spill_dir_path(&self) -> &Path {
        self.spill_dir.path()
    }

    pub fn spilled_tile_count(&self) -> usize {
        let rna_spilled = self
            .rna_tiles
            .lock()
            .unwrap()
            .values()
            .filter(|t| matches!(t, StoredSampleTile::Spilled { .. }))
            .count();
        let nasc_spilled = self
            .nascent_tiles
            .lock()
            .unwrap()
            .values()
            .filter(|t| matches!(t, StoredNascentTile::Spilled { .. }))
            .count();
        let lr_spilled = self
            .long_read_tiles
            .lock()
            .unwrap()
            .values()
            .filter(|t| matches!(t, StoredLongReadTile::Spilled { .. }))
            .count();
        rna_spilled + nasc_spilled + lr_spilled
    }

    /// Deterministic estimated work weight for scheduling complex splice/dense tile groups first (LPT).
    pub fn tile_group_work_weight(&self, chrom_id: usize, tile_indices: &[u32]) -> usize {
        let mut total = 0usize;
        let rna = self.rna_tiles.lock().unwrap();
        let nasc = self.nascent_tiles.lock().unwrap();
        let lr = self.long_read_tiles.lock().unwrap();
        for &tile_idx in tile_indices {
            for (_, v) in rna.range((chrom_id, tile_idx, 0)..=(chrom_id, tile_idx, usize::MAX)) {
                total = total.saturating_add(match v {
                    StoredSampleTile::InMemory { sketch, est_bytes } => {
                        rna_tile_work_weight(sketch, *est_bytes)
                    }
                    StoredSampleTile::Spilled { work_weight, .. } => *work_weight,
                });
            }
            for (_, v) in nasc.range((chrom_id, tile_idx, 0)..=(chrom_id, tile_idx, usize::MAX)) {
                total = total.saturating_add(match v {
                    StoredNascentTile::InMemory { est_bytes, .. } => *est_bytes,
                    StoredNascentTile::Spilled { work_weight, .. } => *work_weight,
                });
            }
            for (_, v) in lr.range((chrom_id, tile_idx, 0)..=(chrom_id, tile_idx, usize::MAX)) {
                total = total.saturating_add(match v {
                    StoredLongReadTile::InMemory { sketch, est_bytes } => {
                        long_read_tile_work_weight(sketch, *est_bytes)
                    }
                    StoredLongReadTile::Spilled { work_weight, .. } => *work_weight,
                });
            }
        }
        total
    }

    pub fn bridges(&self) -> Vec<CrossTileBridge> {
        self.bridges.lock().unwrap().values().cloned().collect()
    }

    pub fn insert_bridge(&mut self, bridge: CrossTileBridge) {
        self.insert_bridge_concurrent(bridge);
    }

    pub fn insert_bridge_concurrent(&self, bridge: CrossTileBridge) {
        if bridge.boundary_pos == 0 {
            return;
        }
        self.bridges
            .lock()
            .unwrap()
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
        self.insert_cross_tile_phased_concurrent(chrom_id, sample_idx, chain, count);
    }

    pub fn insert_cross_tile_phased_concurrent(
        &self,
        chrom_id: usize,
        sample_idx: usize,
        chain: SmallVec<[RawJunctionKey; 4]>,
        count: u32,
    ) {
        if chain.len() < 2 || count == 0 {
            return;
        }
        let mut guard = self.cross_tile_phased.lock().unwrap();
        let map = guard.entry((chrom_id, sample_idx)).or_default();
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
        self.insert_rna_sample_tile_concurrent(chrom_id, tile_idx, sample_idx, sketch)
    }

    /// Thread-safe concurrent insertion of a finalized per-sample RNA tile sketch.
    pub fn insert_rna_sample_tile_concurrent(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: SampleTileSketch,
    ) -> Result<()> {
        self.num_rna.fetch_max(sample_idx + 1, Ordering::Relaxed);
        if is_rna_tile_empty(&sketch) {
            return Ok(());
        }

        let key = (chrom_id, tile_idx, sample_idx);
        let prev_opt = self.rna_tiles.lock().unwrap().remove(&key);
        let merged = if let Some(prev) = prev_opt {
            let mut prev_sketch = match prev {
                StoredSampleTile::InMemory {
                    sketch: s,
                    est_bytes,
                } => {
                    self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                    *s
                }
                StoredSampleTile::Spilled { path, .. } => {
                    let bytes = std::fs::read(&path)?;
                    let s = decode_sample_tile_zst_slice(&bytes)?;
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
        self.in_memory_bytes.fetch_add(est_bytes, Ordering::Relaxed);
        self.rna_tiles.lock().unwrap().insert(
            key,
            StoredSampleTile::InMemory {
                sketch: Box::new(merged),
                est_bytes,
            },
        );
        self.maybe_spill_shared()
    }

    /// Inserts a finalized per-sample nascent tile sketch, spilling to zstd disk if needed.
    pub fn insert_nascent_sample_tile(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: NascentTileSketch,
    ) -> Result<()> {
        self.insert_nascent_sample_tile_concurrent(chrom_id, tile_idx, sample_idx, sketch)
    }

    /// Thread-safe concurrent insertion of a finalized per-sample nascent tile sketch.
    pub fn insert_nascent_sample_tile_concurrent(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: NascentTileSketch,
    ) -> Result<()> {
        self.num_nascent
            .fetch_max(sample_idx + 1, Ordering::Relaxed);
        if is_nascent_tile_empty(&sketch) {
            return Ok(());
        }

        let key = (chrom_id, tile_idx, sample_idx);
        let prev_opt = self.nascent_tiles.lock().unwrap().remove(&key);
        let merged = if let Some(prev) = prev_opt {
            let mut prev_sketch = match prev {
                StoredNascentTile::InMemory {
                    sketch: s,
                    est_bytes,
                } => {
                    self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                    *s
                }
                StoredNascentTile::Spilled { path, .. } => {
                    let bytes = std::fs::read(&path)?;
                    let s = decode_nascent_tile_zst_slice(&bytes)?;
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
        self.in_memory_bytes.fetch_add(est_bytes, Ordering::Relaxed);
        self.nascent_tiles.lock().unwrap().insert(
            key,
            StoredNascentTile::InMemory {
                sketch: Box::new(merged),
                est_bytes,
            },
        );
        self.maybe_spill_shared()
    }

    /// Inserts a finalized per-sample long-read tile sketch, spilling to zstd disk if needed.
    pub fn insert_long_read_sample_tile(
        &mut self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: LongReadTileSketch,
    ) -> Result<()> {
        self.insert_long_read_sample_tile_concurrent(chrom_id, tile_idx, sample_idx, sketch)
    }

    /// Thread-safe concurrent insertion of a finalized per-sample long-read tile sketch.
    pub fn insert_long_read_sample_tile_concurrent(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
        sketch: LongReadTileSketch,
    ) -> Result<()> {
        self.num_long_reads
            .fetch_max(sample_idx + 1, Ordering::Relaxed);
        if is_long_read_tile_empty(&sketch) {
            return Ok(());
        }

        let key = (chrom_id, tile_idx, sample_idx);
        let prev_opt = self.long_read_tiles.lock().unwrap().remove(&key);
        let merged = if let Some(prev) = prev_opt {
            let mut prev_sketch = match prev {
                StoredLongReadTile::InMemory {
                    sketch: s,
                    est_bytes,
                } => {
                    self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                    s
                }
                StoredLongReadTile::Spilled { path, .. } => {
                    let bytes = std::fs::read(&path)?;
                    let s = decode_long_read_tile_zst_slice(&bytes)?;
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
        self.in_memory_bytes.fetch_add(est_bytes, Ordering::Relaxed);
        self.long_read_tiles.lock().unwrap().insert(
            key,
            StoredLongReadTile::InMemory {
                sketch: merged,
                est_bytes,
            },
        );
        self.maybe_spill_shared()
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

    fn maybe_spill_shared(&self) -> Result<()> {
        let limit = self.spill_bytes_limit.load(Ordering::Relaxed);
        if self.in_memory_bytes.load(Ordering::Relaxed) <= limit {
            return Ok(());
        }
        let _spill_guard = self.spill_mtx.lock().unwrap();
        let limit = self.spill_bytes_limit.load(Ordering::Relaxed);
        if self.in_memory_bytes.load(Ordering::Relaxed) <= limit {
            return Ok(());
        }

        #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
        enum Kind {
            Rna = 0,
            Nascent = 1,
            LongRead = 2,
        }

        let mut candidates: Vec<(usize, Kind, usize, u32, usize)> = Vec::new();
        for (&(c, t, s), entry) in self.rna_tiles.lock().unwrap().iter() {
            if let StoredSampleTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::Rna, c, t, s));
            }
        }
        for (&(c, t, m), entry) in self.nascent_tiles.lock().unwrap().iter() {
            if let StoredNascentTile::InMemory { est_bytes, .. } = entry {
                candidates.push((*est_bytes, Kind::Nascent, c, t, m));
            }
        }
        for (&(c, t, l), entry) in self.long_read_tiles.lock().unwrap().iter() {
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

        let target_bytes = limit.saturating_mul(4) / 5;
        for (_, kind, c, t, idx) in candidates {
            if self.in_memory_bytes.load(Ordering::Relaxed) <= target_bytes {
                break;
            }
            match kind {
                Kind::Rna => {
                    let key = (c, t, idx);
                    let popped = {
                        let mut rna_map = self.rna_tiles.lock().unwrap();
                        match rna_map.remove(&key) {
                            Some(StoredSampleTile::InMemory { sketch, est_bytes }) => {
                                Some((sketch, est_bytes))
                            }
                            Some(other) => {
                                rna_map.insert(key, other);
                                None
                            }
                            None => None,
                        }
                    };
                    if let Some((sketch, est_bytes)) = popped {
                        let work_weight = rna_tile_work_weight(&sketch, est_bytes);
                        let path = self
                            .spill_dir
                            .path()
                            .join(format!("tile_rna_c{}_t{}_s{}.zst", c, t, idx));
                        let bytes = encode_sample_tile_zst_vec(&sketch)?;
                        std::fs::write(&path, &bytes)?;
                        self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                        self.rna_tiles
                            .lock()
                            .unwrap()
                            .insert(key, StoredSampleTile::Spilled { path, work_weight });
                    }
                }
                Kind::Nascent => {
                    let key = (c, t, idx);
                    let popped = {
                        let mut nasc_map = self.nascent_tiles.lock().unwrap();
                        match nasc_map.remove(&key) {
                            Some(StoredNascentTile::InMemory { sketch, est_bytes }) => {
                                Some((sketch, est_bytes))
                            }
                            Some(other) => {
                                nasc_map.insert(key, other);
                                None
                            }
                            None => None,
                        }
                    };
                    if let Some((sketch, est_bytes)) = popped {
                        let path = self
                            .spill_dir
                            .path()
                            .join(format!("tile_nasc_c{}_t{}_m{}.zst", c, t, idx));
                        let bytes = encode_nascent_tile_zst_vec(&sketch)?;
                        std::fs::write(&path, &bytes)?;
                        self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                        self.nascent_tiles.lock().unwrap().insert(
                            key,
                            StoredNascentTile::Spilled {
                                path,
                                work_weight: est_bytes,
                            },
                        );
                    }
                }
                Kind::LongRead => {
                    let key = (c, t, idx);
                    let popped = {
                        let mut lr_map = self.long_read_tiles.lock().unwrap();
                        match lr_map.remove(&key) {
                            Some(StoredLongReadTile::InMemory { sketch, est_bytes }) => {
                                Some((sketch, est_bytes))
                            }
                            Some(other) => {
                                lr_map.insert(key, other);
                                None
                            }
                            None => None,
                        }
                    };
                    if let Some((sketch, est_bytes)) = popped {
                        let work_weight = long_read_tile_work_weight(&sketch, est_bytes);
                        let path = self
                            .spill_dir
                            .path()
                            .join(format!("tile_lr_c{}_t{}_l{}.zst", c, t, idx));
                        let bytes = encode_long_read_tile_zst_vec(&sketch)?;
                        std::fs::write(&path, &bytes)?;
                        self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                        self.long_read_tiles
                            .lock()
                            .unwrap()
                            .insert(key, StoredLongReadTile::Spilled { path, work_weight });
                    }
                }
            }
        }

        Ok(())
    }

    /// Visits all nascent tiles of `sample_idx` (or only those intersecting `targets_by_chrom`)
    /// in deterministic `(chrom_id, tile_idx)` ascending order without evicting from the store.
    pub fn for_each_nascent_tile_in_targets<F>(
        &self,
        sample_idx: usize,
        targets_by_chrom: Option<&[Vec<(u32, u32)>]>,
        mut f: F,
    ) -> Result<()>
    where
        F: FnMut(usize, &NascentTileSketch),
    {
        let matching_keys: Vec<(usize, u32)> = {
            let guard = self.nascent_tiles.lock().unwrap();
            let mut keys = Vec::new();
            for &(c, t, m) in guard.keys() {
                if m != sample_idx {
                    continue;
                }
                if let Some(by_chrom) = targets_by_chrom {
                    let Some(ivs) = by_chrom.get(c) else {
                        continue;
                    };
                    if ivs.is_empty() {
                        continue;
                    }
                    let ts = t.saturating_mul(TILE_SIZE);
                    let te = t.saturating_add(1).saturating_mul(TILE_SIZE);
                    let idx = ivs.partition_point(|&(_, e)| e <= ts);
                    if idx >= ivs.len() || ivs[idx].0 >= te {
                        continue;
                    }
                }
                keys.push((c, t));
            }
            keys
        };

        for (c, t) in matching_keys {
            let spilled_path: Option<PathBuf> = {
                let guard = self.nascent_tiles.lock().unwrap();
                match guard.get(&(c, t, sample_idx)) {
                    Some(StoredNascentTile::InMemory { sketch, .. }) => {
                        f(c, sketch.as_ref());
                        None
                    }
                    Some(StoredNascentTile::Spilled { path, .. }) => Some(path.clone()),
                    None => None,
                }
            };
            if let Some(path) = spilled_path {
                let bytes = std::fs::read(&path)
                    .with_context(|| format!("failed to read spilled nascent tile {:?}", path))?;
                let decoded = decode_nascent_tile_zst_slice(&bytes)?;
                f(c, &decoded);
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
        let guard = self.rna_tiles.lock().unwrap();
        match guard.get(&(chrom_id, tile_idx, sample_idx)) {
            None => Ok(None),
            Some(StoredSampleTile::InMemory { sketch, .. }) => Ok(Some(sketch.as_ref().clone())),
            Some(StoredSampleTile::Spilled { path, .. }) => {
                let p = path.clone();
                drop(guard);
                let bytes = std::fs::read(&p)
                    .with_context(|| format!("failed to read spilled RNA tile {:?}", p))?;
                let decoded = decode_sample_tile_zst_slice(&bytes)?;
                Ok(Some(decoded))
            }
        }
    }

    fn take_rna_sample_tile(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
    ) -> Result<Option<SampleTileSketch>> {
        let removed = self
            .rna_tiles
            .lock()
            .unwrap()
            .remove(&(chrom_id, tile_idx, sample_idx));
        match removed {
            None => Ok(None),
            Some(StoredSampleTile::InMemory { sketch, est_bytes }) => {
                self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                Ok(Some(*sketch))
            }
            Some(StoredSampleTile::Spilled { path, .. }) => {
                let bytes = std::fs::read(&path)
                    .with_context(|| format!("failed to read spilled RNA tile {:?}", path))?;
                let decoded = decode_sample_tile_zst_slice(&bytes)?;
                let _ = std::fs::remove_file(&path);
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
        let guard = self.nascent_tiles.lock().unwrap();
        match guard.get(&(chrom_id, tile_idx, sample_idx)) {
            None => Ok(None),
            Some(StoredNascentTile::InMemory { sketch, .. }) => Ok(Some(sketch.as_ref().clone())),
            Some(StoredNascentTile::Spilled { path, .. }) => {
                let p = path.clone();
                drop(guard);
                let bytes = std::fs::read(&p)
                    .with_context(|| format!("failed to read spilled nascent tile {:?}", p))?;
                let decoded = decode_nascent_tile_zst_slice(&bytes)?;
                Ok(Some(decoded))
            }
        }
    }

    fn take_nascent_sample_tile(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
    ) -> Result<Option<NascentTileSketch>> {
        let removed = self
            .nascent_tiles
            .lock()
            .unwrap()
            .remove(&(chrom_id, tile_idx, sample_idx));
        match removed {
            None => Ok(None),
            Some(StoredNascentTile::InMemory { sketch, est_bytes }) => {
                self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                Ok(Some(*sketch))
            }
            Some(StoredNascentTile::Spilled { path, .. }) => {
                let bytes = std::fs::read(&path)
                    .with_context(|| format!("failed to read spilled nascent tile {:?}", path))?;
                let decoded = decode_nascent_tile_zst_slice(&bytes)?;
                let _ = std::fs::remove_file(&path);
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
        let guard = self.long_read_tiles.lock().unwrap();
        match guard.get(&(chrom_id, tile_idx, sample_idx)) {
            None => Ok(None),
            Some(StoredLongReadTile::InMemory { sketch, .. }) => Ok(Some(sketch.clone())),
            Some(StoredLongReadTile::Spilled { path, .. }) => {
                let p = path.clone();
                drop(guard);
                let bytes = std::fs::read(&p)
                    .with_context(|| format!("failed to read spilled long-read tile {:?}", p))?;
                let decoded = decode_long_read_tile_zst_slice(&bytes)?;
                Ok(Some(decoded))
            }
        }
    }

    fn take_long_read_sample_tile(
        &self,
        chrom_id: usize,
        tile_idx: u32,
        sample_idx: usize,
    ) -> Result<Option<LongReadTileSketch>> {
        let removed = self
            .long_read_tiles
            .lock()
            .unwrap()
            .remove(&(chrom_id, tile_idx, sample_idx));
        match removed {
            None => Ok(None),
            Some(StoredLongReadTile::InMemory { sketch, est_bytes }) => {
                self.in_memory_bytes.fetch_sub(est_bytes, Ordering::Relaxed);
                Ok(Some(sketch))
            }
            Some(StoredLongReadTile::Spilled { path, .. }) => {
                let bytes = std::fs::read(&path)
                    .with_context(|| format!("failed to read spilled long-read tile {:?}", path))?;
                let decoded = decode_long_read_tile_zst_slice(&bytes)?;
                let _ = std::fs::remove_file(&path);
                Ok(Some(decoded))
            }
        }
    }

    /// Loads (decompressing if spilled) a full `TileSketch` for `(chrom_id, tile_idx)`.
    pub fn load_tile(&self, chrom_id: usize, tile_idx: u32) -> Result<TileSketch> {
        let start = tile_idx.saturating_mul(TILE_SIZE);
        let raw_end = tile_idx.saturating_add(1).saturating_mul(TILE_SIZE);
        let end = match self
            .chrom_lens
            .lock()
            .unwrap()
            .get(&chrom_id)
            .copied()
            .filter(|&l| l > 0)
        {
            Some(len) => raw_end.min(len),
            None => raw_end,
        };

        let n_rna = self.num_rna.load(Ordering::Relaxed);
        let mut rna_samples = Vec::with_capacity(n_rna);
        for s in 0..n_rna {
            rna_samples.push(
                self.load_rna_sample_tile(chrom_id, tile_idx, s)?
                    .unwrap_or_default(),
            );
        }

        let n_nasc = self.num_nascent.load(Ordering::Relaxed);
        let mut nascent_samples = Vec::with_capacity(n_nasc);
        for m in 0..n_nasc {
            nascent_samples.push(
                self.load_nascent_sample_tile(chrom_id, tile_idx, m)?
                    .unwrap_or_default(),
            );
        }

        let n_lr = self.num_long_reads.load(Ordering::Relaxed);
        let mut long_read_samples = Vec::with_capacity(n_lr);
        for l in 0..n_lr {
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
        for &(cid, _, _) in self.rna_tiles.lock().unwrap().keys() {
            all_chroms.insert(cid);
        }
        for &(cid, _, _) in self.nascent_tiles.lock().unwrap().keys() {
            all_chroms.insert(cid);
        }
        for &(cid, _, _) in self.long_read_tiles.lock().unwrap().keys() {
            all_chroms.insert(cid);
        }
        for &(cid, _) in self.bridges.lock().unwrap().keys() {
            all_chroms.insert(cid);
        }

        let mut groups = Vec::new();
        for chrom_id in all_chroms {
            let mut active_tiles: BTreeSet<u32> = BTreeSet::new();
            for (&(c, t, _), _) in self
                .rna_tiles
                .lock()
                .unwrap()
                .range((chrom_id, 0, 0)..=(chrom_id, u32::MAX, usize::MAX))
            {
                if c == chrom_id {
                    active_tiles.insert(t);
                }
            }
            for (&(c, t, _), _) in self
                .nascent_tiles
                .lock()
                .unwrap()
                .range((chrom_id, 0, 0)..=(chrom_id, u32::MAX, usize::MAX))
            {
                if c == chrom_id {
                    active_tiles.insert(t);
                }
            }
            for (&(c, t, _), _) in self
                .long_read_tiles
                .lock()
                .unwrap()
                .range((chrom_id, 0, 0)..=(chrom_id, u32::MAX, usize::MAX))
            {
                if c == chrom_id {
                    active_tiles.insert(t);
                }
            }

            let chrom_len = chrom_reg
                .len_of(chrom_id)
                .filter(|&l| l > 0)
                .or_else(|| {
                    self.chrom_lens
                        .lock()
                        .unwrap()
                        .get(&chrom_id)
                        .copied()
                        .filter(|&l| l > 0)
                })
                .unwrap_or(0);

            let mut bridged_right_tiles: BTreeSet<u32> = BTreeSet::new();
            let mut spanning_junction_right_tiles: BTreeSet<u32> = BTreeSet::new();
            for (&(c, bpos), bridge) in self
                .bridges
                .lock()
                .unwrap()
                .range((chrom_id, 0)..=(chrom_id, u32::MAX))
            {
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
        self.materialize_tile_group_inner(chrom_id, tile_indices, calib, false)
    }

    /// Consuming Pass-2 variant of `materialize_tile_group`: takes ownership of each tile
    /// out of `SketchStore` (freeing memory & deleting any `.zst` spill file immediately)
    /// without cloning in-memory sketches.
    pub fn take_and_materialize_tile_group(
        &self,
        chrom_id: usize,
        tile_indices: &[u32],
        calib: &CohortCalibration,
    ) -> Result<TileGroup> {
        self.materialize_tile_group_inner(chrom_id, tile_indices, calib, true)
    }

    fn materialize_tile_group_inner(
        &self,
        chrom_id: usize,
        tile_indices: &[u32],
        calib: &CohortCalibration,
        evict: bool,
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
        let end = match self
            .chrom_lens
            .lock()
            .unwrap()
            .get(&chrom_id)
            .copied()
            .filter(|&l| l > 0)
        {
            Some(len) => raw_end.min(len),
            None => raw_end,
        };

        let n_rna = self.num_rna.load(Ordering::Relaxed).max(calib.num_rna());
        let n_nasc = self
            .num_nascent
            .load(Ordering::Relaxed)
            .max(calib.num_nascent());
        let n_lr = self
            .num_long_reads
            .load(Ordering::Relaxed)
            .max(calib.num_long_reads());

        let mut rna_samples = Vec::with_capacity(n_rna);
        let single_tile = sorted_tiles.len() == 1;
        for s in 0..n_rna {
            let mut merged = SampleTileSketch::default();
            let mut has_merged = false;
            let mut subpath_agg: BTreeMap<SmallVec<[u32; 4]>, u32> = BTreeMap::new();

            for &t in &sorted_tiles {
                let tile_opt = if evict {
                    self.take_rna_sample_tile(chrom_id, t, s)?
                } else {
                    self.load_rna_sample_tile(chrom_id, t, s)?
                };
                if let Some(tile_s) = tile_opt {
                    if !has_merged {
                        has_merged = true;
                        merged.cov_rle = tile_s.cov_rle;
                        merged.frag_span_rle = tile_s.frag_span_rle;
                        merged.polya_clips_plus = tile_s.polya_clips_plus;
                        merged.polya_clips_minus = tile_s.polya_clips_minus;
                        merged.starts_5p = tile_s.starts_5p;
                        merged.ends_3p = tile_s.ends_3p;
                        merged.junctions = tile_s.junctions;
                        merged.snv_sites = tile_s.snv_sites;
                        merged.snv_junc_links = tile_s.snv_junc_links;
                        merged.snv_pair_links = tile_s.snv_pair_links;
                        if single_tile {
                            merged.phased_subpaths = tile_s.phased_subpaths;
                        } else {
                            for (chain, cnt) in tile_s.phased_subpaths {
                                *subpath_agg.entry(chain).or_insert(0) += cnt;
                            }
                        }
                        continue;
                    }
                    for o in 0..4 {
                        concat_coalesce_rle(&mut merged.cov_rle[o], &tile_s.cov_rle[o]);
                        concat_coalesce_rle(&mut merged.frag_span_rle[o], &tile_s.frag_span_rle[o]);
                    }
                    merge_sorted_read_ends(&mut merged.starts_5p, &tile_s.starts_5p);
                    merge_sorted_read_ends(&mut merged.ends_3p, &tile_s.ends_3p);
                    merge_snv_sites_into(&mut merged.snv_sites, &tile_s.snv_sites);
                    merge_snv_pair_links_into(&mut merged.snv_pair_links, &tile_s.snv_pair_links);
                    merge_sorted_read_ends(&mut merged.polya_clips_plus, &tile_s.polya_clips_plus);
                    merge_sorted_read_ends(
                        &mut merged.polya_clips_minus,
                        &tile_s.polya_clips_minus,
                    );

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
                        if !tile_s.snv_junc_links.is_empty() {
                            let shifted: Vec<TileSnvJuncLink> = tile_s
                                .snv_junc_links
                                .into_iter()
                                .map(|mut l| {
                                    l.junc_idx = l.junc_idx.saturating_add(junc_offset);
                                    l
                                })
                                .collect();
                            merge_snv_junc_links_into(&mut merged.snv_junc_links, &shifted);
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
                        let raw_existing_snv_links: Vec<(u32, RawJunctionKey, u32, u32)> =
                            std::mem::take(&mut merged.snv_junc_links)
                                .into_iter()
                                .filter_map(|l| {
                                    let rk = *old_keys.get(l.junc_idx as usize)?;
                                    Some((l.snv_pos, rk, l.ref_cnt, l.alt_cnt))
                                })
                                .collect();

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
                        if !raw_existing_snv_links.is_empty() || !tile_s.snv_junc_links.is_empty() {
                            let mut lmap: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
                            for (snv_pos, rk, rc, ac) in raw_existing_snv_links {
                                if let Ok(ni) =
                                    merged.junctions.binary_search_by(|(mk, _)| mk.cmp(&rk))
                                {
                                    let e = lmap.entry((snv_pos, ni as u32)).or_insert((0, 0));
                                    e.0 = e.0.saturating_add(rc);
                                    e.1 = e.1.saturating_add(ac);
                                }
                            }
                            for l in tile_s.snv_junc_links {
                                if let Some((rk, _)) = tile_s.junctions.get(l.junc_idx as usize) {
                                    if let Ok(ni) =
                                        merged.junctions.binary_search_by(|(mk, _)| mk.cmp(rk))
                                    {
                                        let e =
                                            lmap.entry((l.snv_pos, ni as u32)).or_insert((0, 0));
                                        e.0 = e.0.saturating_add(l.ref_cnt);
                                        e.1 = e.1.saturating_add(l.alt_cnt);
                                    }
                                }
                            }
                            merged.snv_junc_links = lmap
                                .into_iter()
                                .map(
                                    |((snv_pos, junc_idx), (ref_cnt, alt_cnt))| TileSnvJuncLink {
                                        snv_pos,
                                        junc_idx,
                                        ref_cnt,
                                        alt_cnt,
                                    },
                                )
                                .collect();
                        }
                    }
                }
            }

            // Resolve cross-tile phased subpaths spanning across tiles in this TileGroup.
            let cross_snapshot: Vec<(SmallVec<[RawJunctionKey; 4]>, u32)> = self
                .cross_tile_phased
                .lock()
                .unwrap()
                .get(&(chrom_id, s))
                .map(|m| m.iter().map(|(k, &v)| (k.clone(), v)).collect())
                .unwrap_or_default();
            if !cross_snapshot.is_empty() {
                if subpath_agg.is_empty() && !merged.phased_subpaths.is_empty() {
                    for (chain, cnt) in std::mem::take(&mut merged.phased_subpaths) {
                        *subpath_agg.entry(chain).or_insert(0) += cnt;
                    }
                }
                for (raw_chain, cnt) in cross_snapshot {
                    let mut idx_chain: SmallVec<[u32; 4]> =
                        SmallVec::with_capacity(raw_chain.len());
                    let mut all_found = true;
                    for rk in &raw_chain {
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

            if !subpath_agg.is_empty() {
                merged.phased_subpaths = subpath_agg.into_iter().collect();
            }
            rna_samples.push(merged);
        }

        let mut nascent_samples = Vec::with_capacity(n_nasc);
        for m in 0..n_nasc {
            let mut merged = NascentTileSketch::default();
            let mut has_merged = false;
            let nc_opt = calib.nascent.get(m);
            for &t in &sorted_tiles {
                let tile_opt = if evict {
                    self.take_nascent_sample_tile(chrom_id, t, m)?
                } else {
                    self.load_nascent_sample_tile(chrom_id, t, m)?
                };
                if let Some(mut tile_m) = tile_opt {
                    if let Some(nc) = nc_opt {
                        tile_m.prune_unused(nc.polarity, nc.resolution);
                    }
                    if !has_merged {
                        merged = tile_m;
                        has_merged = true;
                    } else {
                        merge_two_nascent_tiles(&mut merged, &tile_m);
                    }
                }
            }
            nascent_samples.push(merged);
        }

        let mut long_read_samples = Vec::with_capacity(n_lr);
        for l in 0..n_lr {
            let mut merged = LongReadTileSketch::default();
            let mut has_merged = false;
            for &t in &sorted_tiles {
                let tile_opt = if evict {
                    self.take_long_read_sample_tile(chrom_id, t, l)?
                } else {
                    self.load_long_read_sample_tile(chrom_id, t, l)?
                };
                if let Some(tile_l) = tile_opt {
                    if !has_merged {
                        merged = tile_l;
                        has_merged = true;
                    } else {
                        merge_two_long_read_tiles(&mut merged, &tile_l);
                    }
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
        && s.frag_span_rle.iter().all(|v| v.is_empty())
        && s.polya_clips_plus.is_empty()
        && s.polya_clips_minus.is_empty()
        && s.starts_5p.is_empty()
        && s.ends_3p.is_empty()
        && s.junctions.is_empty()
        && s.phased_subpaths.is_empty()
        && s.snv_sites.is_empty()
        && s.snv_junc_links.is_empty()
        && s.snv_pair_links.is_empty()
}

fn merge_snv_sites_into(dst: &mut Vec<TileSnvSite>, src: &[TileSnvSite]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() || dst.last().unwrap().pos < src.first().unwrap().pos {
        dst.extend_from_slice(src);
        return;
    }
    let mut map: BTreeMap<u32, TileSnvSite> = dst.iter().map(|s| (s.pos, *s)).collect();
    for s in src {
        map.entry(s.pos)
            .and_modify(|e| {
                if e.alt_base == s.alt_base && e.ref_base == s.ref_base {
                    e.ref_cnt = e.ref_cnt.saturating_add(s.ref_cnt);
                    e.alt_cnt = e.alt_cnt.saturating_add(s.alt_cnt);
                } else if s.ref_cnt.saturating_add(s.alt_cnt) > e.ref_cnt.saturating_add(e.alt_cnt)
                {
                    *e = *s;
                }
            })
            .or_insert(*s);
    }
    *dst = map.into_values().collect();
}

fn merge_snv_junc_links_into(dst: &mut Vec<TileSnvJuncLink>, src: &[TileSnvJuncLink]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty()
        || (dst.last().unwrap().snv_pos, dst.last().unwrap().junc_idx)
            < (src.first().unwrap().snv_pos, src.first().unwrap().junc_idx)
    {
        dst.extend_from_slice(src);
        return;
    }
    let mut map: BTreeMap<(u32, u32), (u32, u32)> = dst
        .iter()
        .map(|l| ((l.snv_pos, l.junc_idx), (l.ref_cnt, l.alt_cnt)))
        .collect();
    for l in src {
        let e = map.entry((l.snv_pos, l.junc_idx)).or_insert((0, 0));
        e.0 = e.0.saturating_add(l.ref_cnt);
        e.1 = e.1.saturating_add(l.alt_cnt);
    }
    *dst = map
        .into_iter()
        .map(
            |((snv_pos, junc_idx), (ref_cnt, alt_cnt))| TileSnvJuncLink {
                snv_pos,
                junc_idx,
                ref_cnt,
                alt_cnt,
            },
        )
        .collect();
}

fn merge_snv_pair_links_into(dst: &mut Vec<TileSnvPairLink>, src: &[TileSnvPairLink]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty()
        || (dst.last().unwrap().pos1, dst.last().unwrap().pos2)
            < (src.first().unwrap().pos1, src.first().unwrap().pos2)
    {
        dst.extend_from_slice(src);
        return;
    }
    let mut map: BTreeMap<(u32, u32), [u32; 4]> = dst
        .iter()
        .map(|p| ((p.pos1, p.pos2), [p.c00, p.c01, p.c10, p.c11]))
        .collect();
    for p in src {
        let e = map.entry((p.pos1, p.pos2)).or_insert([0; 4]);
        e[0] = e[0].saturating_add(p.c00);
        e[1] = e[1].saturating_add(p.c01);
        e[2] = e[2].saturating_add(p.c10);
        e[3] = e[3].saturating_add(p.c11);
    }
    *dst = map
        .into_iter()
        .map(|((pos1, pos2), c)| TileSnvPairLink {
            pos1,
            pos2,
            c00: c[0],
            c01: c[1],
            c10: c[2],
            c11: c[3],
        })
        .collect();
}

fn is_nascent_tile_empty(n: &NascentTileSketch) -> bool {
    n.plus_5p_1bp.is_empty()
        && n.minus_5p_1bp.is_empty()
        && n.plus_3p_1bp.is_empty()
        && n.minus_3p_1bp.is_empty()
        && n.plus_body_1bp.is_empty()
        && n.minus_body_1bp.is_empty()
        && n.plus_body_rle.is_empty()
        && n.minus_body_rle.is_empty()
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
        if !src.frag_span_rle[o].is_empty() {
            merge_rle_into(&mut dst.frag_span_rle[o], &src.frag_span_rle[o]);
        }
    }
    merge_sorted_read_ends(&mut dst.starts_5p, &src.starts_5p);
    merge_sorted_read_ends(&mut dst.ends_3p, &src.ends_3p);
    merge_snv_sites_into(&mut dst.snv_sites, &src.snv_sites);
    merge_snv_pair_links_into(&mut dst.snv_pair_links, &src.snv_pair_links);
    merge_sorted_read_ends(&mut dst.polya_clips_plus, &src.polya_clips_plus);
    merge_sorted_read_ends(&mut dst.polya_clips_minus, &src.polya_clips_minus);

    if !src.junctions.is_empty()
        || !src.phased_subpaths.is_empty()
        || !src.snv_junc_links.is_empty()
    {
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

        if !dst.snv_junc_links.is_empty() || !src.snv_junc_links.is_empty() {
            let mut lmap: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
            for l in std::mem::take(&mut dst.snv_junc_links) {
                if let Some((k, _)) = old_dst_junctions.get(l.junc_idx as usize) {
                    if let Ok(ni) = dst.junctions.binary_search_by(|(mk, _)| mk.cmp(k)) {
                        let e = lmap.entry((l.snv_pos, ni as u32)).or_insert((0, 0));
                        e.0 = e.0.saturating_add(l.ref_cnt);
                        e.1 = e.1.saturating_add(l.alt_cnt);
                    }
                }
            }
            for l in src.snv_junc_links {
                if let Some((k, _)) = src.junctions.get(l.junc_idx as usize) {
                    if let Ok(ni) = dst.junctions.binary_search_by(|(mk, _)| mk.cmp(k)) {
                        let e = lmap.entry((l.snv_pos, ni as u32)).or_insert((0, 0));
                        e.0 = e.0.saturating_add(l.ref_cnt);
                        e.1 = e.1.saturating_add(l.alt_cnt);
                    }
                }
            }
            dst.snv_junc_links = lmap
                .into_iter()
                .map(
                    |((snv_pos, junc_idx), (ref_cnt, alt_cnt))| TileSnvJuncLink {
                        snv_pos,
                        junc_idx,
                        ref_cnt,
                        alt_cnt,
                    },
                )
                .collect();
        }
    }
}

fn merge_rle_into(dst: &mut Vec<(u32, u32, f32)>, src: &[(u32, u32, f32)]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() || dst.last().unwrap().1 <= src.first().unwrap().0 {
        concat_coalesce_rle(dst, src);
    } else {
        *dst = sum_rle_slices(&[dst.as_slice(), src]);
    }
}

fn merge_two_nascent_tiles(dst: &mut NascentTileSketch, src: &NascentTileSketch) {
    merge_sorted_pos_vals(&mut dst.plus_5p_1bp, &src.plus_5p_1bp);
    merge_sorted_pos_vals(&mut dst.minus_5p_1bp, &src.minus_5p_1bp);
    merge_sorted_pos_vals(&mut dst.plus_3p_1bp, &src.plus_3p_1bp);
    merge_sorted_pos_vals(&mut dst.minus_3p_1bp, &src.minus_3p_1bp);
    merge_sorted_pos_vals(&mut dst.plus_body_1bp, &src.plus_body_1bp);
    merge_sorted_pos_vals(&mut dst.minus_body_1bp, &src.minus_body_1bp);
    merge_rle_into(&mut dst.plus_body_rle, &src.plus_body_rle);
    merge_rle_into(&mut dst.minus_body_rle, &src.minus_body_rle);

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

    pub fn rna_sense_frag_span(
        &self,
        sample_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Vec<(u32, u32, f32)> {
        match self.rna_samples.get(sample_idx) {
            Some(s) => s.sense_frag_span_rle(strand, self.rna_strand_mode(sample_idx, calib)),
            None => Vec::new(),
        }
    }

    pub fn rna_resolved_polya_clips_3p(
        &self,
        sample_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Vec<(u32, f32)> {
        match self.rna_samples.get(sample_idx) {
            Some(s) => s.resolved_polya_clips_3p(strand, self.rna_strand_mode(sample_idx, calib)),
            None => Vec::new(),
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

    /// Zero-copy slice lookup of RLE-encoded 1-bp active body nascent signal for `Plus`/`Minus`.
    pub fn nascent_active_rle_slice(
        &self,
        nasc_idx: usize,
        strand: Strand,
        calib: &CohortCalibration,
    ) -> Option<&[(u32, u32, f32)]> {
        match (
            self.nascent_samples.get(nasc_idx),
            calib.nascent.get(nasc_idx),
        ) {
            (Some(n), Some(nc)) => n.resolved_signal_1bp_rle(strand, nc.polarity, nc.resolution),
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
