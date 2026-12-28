use anyhow::{bail, Context, Result};
use noodles::core::Region;
use noodles::fasta::{self, fai};
use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::types::ChromRegistry;

const FASTA_BLOCK_SIZE: u64 = 1024 * 1024; // 1 MiB sequence block
const FASTA_CACHE_SHARDS: usize = 16;
const FASTA_CACHE_WAYS: usize = 4; // 16 * 4 * 1 MiB = 64 MiB max RSS

#[derive(Clone, Copy)]
struct FaiLayout {
    len: u64,
    offset: u64,
    line_bases: u64,
    line_width: u64,
}

type FastaCacheSlot = Option<((usize, u64), Arc<Vec<u8>>)>;

#[derive(Default)]
struct BlockShard {
    entries: [FastaCacheSlot; FASTA_CACHE_WAYS],
    next_evict: usize,
}

/// Thread-safe indexed FASTA sequence store (`-f/--fasta`) with lock-free per-contig registry
/// and a bounded 64 MiB sharded 1-MiB block cache via `pread` (`O(1)` memory footprint).
pub struct FastaStore {
    path: PathBuf,
    index: fai::Index,
    fai_records: Vec<(String, u32)>,
    fai_layouts: Vec<FaiLayout>,
    name_to_fai: HashMap<String, usize>,
    slots: Vec<OnceLock<Option<Arc<Vec<u8>>>>>,
    raw_file: Option<File>,
    can_pread: bool,
    block_shards: Vec<Mutex<BlockShard>>,
    indexed_reader: Mutex<fasta::io::IndexedReader<fasta::io::BufReader<File>>>,
    lazy_repository: Mutex<Option<fasta::Repository>>,
    bound_once: OnceLock<Vec<Option<usize>>>,
    use_fallback: AtomicBool,
    fallback_id_to_fai: RwLock<Vec<Option<usize>>>,
}

impl FastaStore {
    /// Open a FASTA file, verifying that `<fa>.fai` exists and failing fast if missing.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.exists() {
            bail!("FASTA file does not exist: '{}'", path.display());
        }

        let fai_path = build_fai_path(&path);
        if !fai_path.exists() {
            bail!(
                "FASTA index '{}' is missing. Please index with `samtools faidx {}`.",
                fai_path.display(),
                path.display()
            );
        }

        let index = fai::fs::read(&fai_path)
            .with_context(|| format!("Failed to read FASTA index '{}'", fai_path.display()))?;

        let fai_records: Vec<(String, u32)> = index
            .as_ref()
            .iter()
            .map(|r| {
                let name = String::from_utf8_lossy(r.name()).into_owned();
                let len = u32::try_from(r.length()).unwrap_or(u32::MAX);
                (name, len)
            })
            .collect();

        let fai_layouts: Vec<FaiLayout> = index
            .as_ref()
            .iter()
            .map(|r| FaiLayout {
                len: r.length(),
                offset: r.position(),
                line_bases: r.line_base_count().get(),
                line_width: r.line_width().get(),
            })
            .collect();

        let mut name_to_fai = HashMap::with_capacity(fai_records.len());
        for (idx, (name, _)) in fai_records.iter().enumerate() {
            name_to_fai.insert(name.clone(), idx);
        }

        let slots = (0..fai_records.len()).map(|_| OnceLock::new()).collect();
        let default_map: Vec<Option<usize>> = (0..fai_records.len()).map(Some).collect();

        let lower = path.to_string_lossy().to_ascii_lowercase();
        let is_compressed = lower.ends_with(".gz") || lower.ends_with(".bgz");
        let raw_file = if cfg!(unix) && !is_compressed {
            File::open(&path).ok()
        } else {
            None
        };
        let can_pread = raw_file.is_some();
        let block_shards = (0..FASTA_CACHE_SHARDS)
            .map(|_| Mutex::new(BlockShard::default()))
            .collect();

        let indexed_reader = fasta::io::indexed_reader::Builder::default()
            .set_index(index.clone())
            .build_from_path(&path)
            .with_context(|| format!("Failed to open indexed FASTA '{}'", path.display()))?;

        Ok(Self {
            path,
            index,
            fai_records,
            fai_layouts,
            name_to_fai,
            slots,
            raw_file,
            can_pread,
            block_shards,
            indexed_reader: Mutex::new(indexed_reader),
            lazy_repository: Mutex::new(None),
            bound_once: OnceLock::new(),
            use_fallback: AtomicBool::new(false),
            fallback_id_to_fai: RwLock::new(default_map),
        })
    }

    /// Open a FASTA file and bind its `chrom_id` lookup table to `chrom_registry`.
    pub fn open_with_registry(
        path: impl AsRef<Path>,
        chrom_registry: &ChromRegistry,
    ) -> Result<Self> {
        let store = Self::open(path)?;
        store.bind_registry(chrom_registry);
        Ok(store)
    }

    /// Update the `chrom_id -> fai_idx` mapping from a `ChromRegistry`.
    /// Idempotent when called repeatedly with a matching (or prefix-matching) `ChromRegistry`,
    /// preserving the lock-free `OnceLock` fast path across Pass-2 worker threads.
    pub fn bind_registry(&self, chrom_registry: &ChromRegistry) {
        let mapping: Vec<Option<usize>> = chrom_registry
            .chroms
            .iter()
            .map(|(n, _)| self.name_to_fai.get(n).copied())
            .collect();

        if let Some(existing) = self.bound_once.get() {
            if *existing == mapping
                || (mapping.len() > existing.len()
                    && mapping[..existing.len()] == existing[..]
                    && mapping[existing.len()..].iter().all(|x| x.is_none()))
            {
                return;
            }
            let mut guard = self.fallback_id_to_fai.write().unwrap();
            *guard = mapping;
            self.use_fallback.store(true, Ordering::Release);
            return;
        }

        {
            let mut guard = self.fallback_id_to_fai.write().unwrap();
            *guard = mapping.clone();
        }
        if self.bound_once.set(mapping).is_err() {
            if let Some(existing) = self.bound_once.get() {
                let guard = self.fallback_id_to_fai.read().unwrap();
                if *guard == *existing {
                    return;
                }
            }
            self.use_fallback.store(true, Ordering::Release);
        }
    }

    /// Path to the FASTA file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Contig `(name, length)` pairs from the `.fai` index.
    pub fn fai_records(&self) -> &[(String, u32)] {
        &self.fai_records
    }

    /// Return a `noodles::fasta::Repository` suitable for CRAM decoding.
    pub fn fasta_repository(&self) -> fasta::Repository {
        let mut guard = self.lazy_repository.lock().unwrap();
        if let Some(repo) = guard.as_ref() {
            return repo.clone();
        }
        let repo = match fasta::io::indexed_reader::Builder::default()
            .set_index(self.index.clone())
            .build_from_path(&self.path)
        {
            Ok(r) => fasta::Repository::new(fasta::repository::adapters::IndexedReader::new(r)),
            Err(_) => fasta::Repository::default(),
        };
        *guard = Some(repo.clone());
        repo
    }

    /// Borrow an uppercase ASCII subsequence `[start, end)` by canonical `chrom_id`
    /// without allocating or cloning an `Arc`.
    #[inline]
    pub fn with_seq<R>(
        &self,
        chrom_id: usize,
        start: u32,
        end: u32,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        if start >= end {
            return None;
        }
        let fai_idx = self.fai_idx_for_chrom(chrom_id)?;
        self.with_seq_fai(fai_idx, start, end, f)
    }

    #[inline]
    fn with_seq_fai<R>(
        &self,
        fai_idx: usize,
        start: u32,
        end: u32,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        if start >= end {
            return None;
        }
        let layout = self.fai_layouts.get(fai_idx)?;
        let s = start as u64;
        if s >= layout.len {
            return None;
        }
        let e = (end as u64).min(layout.len);
        if s >= e {
            return None;
        }

        if let Some(arc) = self
            .slots
            .get(fai_idx)
            .and_then(|sl| sl.get())
            .and_then(|o| o.as_ref())
        {
            let su = s as usize;
            let eu = (e as usize).min(arc.len());
            if su < eu {
                return Some(f(&arc[su..eu]));
            }
            return None;
        }

        if self.can_pread && layout.line_bases > 0 && layout.line_width >= layout.line_bases {
            let b0 = s / FASTA_BLOCK_SIZE;
            let b1 = (e - 1) / FASTA_BLOCK_SIZE;
            if b0 == b1 {
                if let Some(blk) = self.load_block(fai_idx, b0, layout) {
                    let bs = b0 * FASTA_BLOCK_SIZE;
                    let ls = (s - bs) as usize;
                    let le = (e - bs) as usize;
                    if le <= blk.len() && ls < le {
                        return Some(f(&blk[ls..le]));
                    }
                }
            } else {
                let mut combined = Vec::with_capacity((e - s) as usize);
                let mut cur = s;
                let mut ok = true;
                while cur < e {
                    let bi = cur / FASTA_BLOCK_SIZE;
                    let bs = bi * FASTA_BLOCK_SIZE;
                    let be = (bs + FASTA_BLOCK_SIZE).min(e);
                    if let Some(blk) = self.load_block(fai_idx, bi, layout) {
                        let ls = (cur - bs) as usize;
                        let le = (be - bs) as usize;
                        if le <= blk.len() && ls < le {
                            combined.extend_from_slice(&blk[ls..le]);
                            cur = be;
                            continue;
                        }
                    }
                    ok = false;
                    break;
                }
                if ok && !combined.is_empty() {
                    return Some(f(&combined));
                }
            }
        }

        let seq = self.load_slot(fai_idx)?;
        let su = s as usize;
        if su >= seq.len() {
            return None;
        }
        let eu = (e as usize).min(seq.len());
        if su >= eu {
            return None;
        }
        Some(f(&seq[su..eu]))
    }

    fn load_block(
        &self,
        fai_idx: usize,
        block_idx: u64,
        layout: &FaiLayout,
    ) -> Option<Arc<Vec<u8>>> {
        let shard_idx =
            (fai_idx.wrapping_mul(1315423911) ^ (block_idx as usize)) & (FASTA_CACHE_SHARDS - 1);
        let key = (fai_idx, block_idx);
        {
            let guard = self.block_shards[shard_idx].lock().unwrap();
            for slot in guard.entries.iter().flatten() {
                if slot.0 == key {
                    return Some(Arc::clone(&slot.1));
                }
            }
        }

        let file = self.raw_file.as_ref()?;
        let blk_s = block_idx * FASTA_BLOCK_SIZE;
        let blk_e = (blk_s + FASTA_BLOCK_SIZE).min(layout.len);
        if blk_s >= blk_e {
            return None;
        }
        let lb = layout.line_bases;
        let lw = layout.line_width;
        let byte_start = layout.offset + (blk_s / lb) * lw + (blk_s % lb);
        let last_pos = blk_e - 1;
        let byte_end_excl = layout.offset + (last_pos / lb) * lw + (last_pos % lb) + 1;
        let raw_len = usize::try_from(byte_end_excl - byte_start).ok()?;

        let mut raw = vec![0u8; raw_len];
        #[cfg(unix)]
        {
            let mut read_total = 0usize;
            while read_total < raw_len {
                match file.read_at(&mut raw[read_total..], byte_start + read_total as u64) {
                    Ok(0) => return None,
                    Ok(n) => read_total += n,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return None,
                }
            }
        }
        #[cfg(not(unix))]
        {
            return None;
        }

        let out_len = (blk_e - blk_s) as usize;
        let mut seq = Vec::with_capacity(out_len);
        if lw == lb {
            seq.extend_from_slice(&raw);
            seq.make_ascii_uppercase();
        } else {
            let mut raw_off = 0usize;
            let mut rem = out_len;
            let first_take = ((lb - (blk_s % lb)) as usize).min(rem);
            if first_take > 0 {
                if raw_off + first_take > raw.len() {
                    return None;
                }
                seq.extend_from_slice(&raw[raw_off..raw_off + first_take]);
                rem -= first_take;
                if rem > 0 {
                    raw_off += first_take + ((lw - lb) as usize);
                }
            }
            let lb_us = lb as usize;
            let lw_us = lw as usize;
            while rem >= lb_us {
                if raw_off + lb_us > raw.len() {
                    return None;
                }
                seq.extend_from_slice(&raw[raw_off..raw_off + lb_us]);
                rem -= lb_us;
                if rem > 0 {
                    raw_off += lw_us;
                }
            }
            if rem > 0 {
                if raw_off + rem > raw.len() {
                    return None;
                }
                seq.extend_from_slice(&raw[raw_off..raw_off + rem]);
            }
            seq.make_ascii_uppercase();
        }

        let arc = Arc::new(seq);
        let mut guard = self.block_shards[shard_idx].lock().unwrap();
        for slot in guard.entries.iter().flatten() {
            if slot.0 == key {
                return Some(Arc::clone(&slot.1));
            }
        }
        let idx = guard.next_evict % FASTA_CACHE_WAYS;
        guard.next_evict = (idx + 1) % FASTA_CACHE_WAYS;
        guard.entries[idx] = Some((key, Arc::clone(&arc)));
        Some(arc)
    }

    /// Return a shared `Arc<Vec<u8>>` for the full uppercase contig sequence by canonical `chrom_id`.
    pub fn get_contig_arc(&self, chrom_id: usize) -> Option<Arc<Vec<u8>>> {
        let fai_idx = self.fai_idx_for_chrom(chrom_id)?;
        self.load_slot_arc(fai_idx).map(Arc::clone)
    }

    /// Return `(window_start_0based, Arc<Vec<u8>>)` covering `pos` on `chrom_id` for lock-free
    /// sequential Pass-1 streaming (1 MiB pread block or full contig fallback).
    pub fn get_seq_window_arc(&self, chrom_id: usize, pos: u32) -> Option<(u32, Arc<Vec<u8>>)> {
        let fai_idx = self.fai_idx_for_chrom(chrom_id)?;
        let layout = self.fai_layouts.get(fai_idx)?;
        let p = pos as u64;
        if p >= layout.len {
            return None;
        }
        if let Some(arc) = self
            .slots
            .get(fai_idx)
            .and_then(|sl| sl.get())
            .and_then(|o| o.as_ref())
        {
            return Some((0, Arc::clone(arc)));
        }
        if self.can_pread && layout.line_bases > 0 && layout.line_width >= layout.line_bases {
            let b_idx = p / FASTA_BLOCK_SIZE;
            if let Some(blk) = self.load_block(fai_idx, b_idx, layout) {
                return Some(((b_idx * FASTA_BLOCK_SIZE) as u32, blk));
            }
        }
        self.load_slot_arc(fai_idx).map(|arc| (0, Arc::clone(arc)))
    }

    /// Return a shared `Arc<Vec<u8>>` for the full uppercase contig sequence by contig name.
    pub fn get_contig_arc_by_name(&self, chrom_name: &str) -> Option<Arc<Vec<u8>>> {
        let fai_idx = *self.name_to_fai.get(chrom_name)?;
        self.load_slot_arc(fai_idx).map(Arc::clone)
    }

    /// Retrieve an uppercase ASCII subsequence `[start, end)` by canonical `chrom_id`.
    #[inline]
    pub fn get_seq(&self, chrom_id: usize, start: u32, end: u32) -> Option<Vec<u8>> {
        self.with_seq(chrom_id, start, end, |s| s.to_vec())
    }

    /// Retrieve an uppercase ASCII subsequence `[start, end)` using an explicit `ChromRegistry`.
    pub fn get_seq_with_registry(
        &self,
        chrom_registry: &ChromRegistry,
        chrom_id: usize,
        start: u32,
        end: u32,
    ) -> Option<Vec<u8>> {
        let name = chrom_registry.name(chrom_id)?;
        self.get_seq_by_name(name, start, end)
    }

    /// Retrieve an uppercase ASCII subsequence `[start, end)` by contig name.
    pub fn get_seq_by_name(&self, chrom_name: &str, start: u32, end: u32) -> Option<Vec<u8>> {
        if start >= end {
            return None;
        }
        let fai_idx = *self.name_to_fai.get(chrom_name)?;
        self.with_seq_fai(fai_idx, start, end, |s| s.to_vec())
    }

    #[inline]
    fn fai_idx_for_chrom(&self, chrom_id: usize) -> Option<usize> {
        if !self.use_fallback.load(Ordering::Acquire) {
            if let Some(map) = self.bound_once.get() {
                return map.get(chrom_id).copied().flatten();
            }
        }
        let guard = self.fallback_id_to_fai.read().unwrap();
        guard.get(chrom_id).copied().flatten()
    }

    #[inline]
    fn load_slot_arc(&self, fai_idx: usize) -> Option<&Arc<Vec<u8>>> {
        let slot = self.slots.get(fai_idx)?;
        let opt_arc = slot.get_or_init(|| {
            let chrom_name = self.fai_records[fai_idx].0.as_str();
            let region = Region::new(chrom_name.as_bytes(), ..);
            let mut reader = self.indexed_reader.lock().unwrap();
            let record = reader.query(&region).ok()?;
            let mut upper = record.sequence().as_ref().to_vec();
            upper.make_ascii_uppercase();
            Some(Arc::new(upper))
        });
        opt_arc.as_ref()
    }

    #[inline]
    fn load_slot(&self, fai_idx: usize) -> Option<&[u8]> {
        self.load_slot_arc(fai_idx).map(|arc| arc.as_slice())
    }
}

fn build_fai_path(src: &Path) -> PathBuf {
    let mut os: OsString = src.as_os_str().to_os_string();
    os.push(OsStr::new(".fai"));
    PathBuf::from(os)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn make_test_fasta(dir: &TempDir) -> PathBuf {
        let fa = dir.path().join("test.fa");
        let fai = dir.path().join("test.fa.fai");
        let c1 = b"acgtAATAAAgt";
        let c2 = b"ccggTTATTAtt";
        {
            let mut f = File::create(&fa).unwrap();
            writeln!(f, ">chrA").unwrap();
            f.write_all(c1).unwrap();
            writeln!(f).unwrap();
            writeln!(f, ">chrB").unwrap();
            f.write_all(c2).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = File::create(&fai).unwrap();
            writeln!(f, "chrA\t{}\t6\t{}\t{}", c1.len(), c1.len(), c1.len() + 1).unwrap();
            writeln!(
                f,
                "chrB\t{}\t{}\t{}\t{}",
                c2.len(),
                6 + c1.len() + 1 + 6,
                c2.len(),
                c2.len() + 1
            )
            .unwrap();
        }
        fa
    }

    #[test]
    fn lock_free_fasta_store_with_seq_and_reordered_registry() {
        let dir = TempDir::new().unwrap();
        let fa = make_test_fasta(&dir);

        let mut reg = ChromRegistry::new();
        let id_b = reg.get_or_insert("chrB", 12);
        let id_missing = reg.get_or_insert("chrMissing", 100);
        let id_a = reg.get_or_insert("chrA", 12);

        let store = FastaStore::open_with_registry(&fa, &reg).unwrap();
        // Calling bind_registry a second time with the same registry must remain lock-free.
        store.bind_registry(&reg);
        assert!(!store.use_fallback.load(Ordering::Acquire));
        assert_eq!(store.get_seq(id_a, 0, 12), Some(b"ACGTAATAAAGT".to_vec()));
        assert_eq!(store.get_seq(id_a, 4, 20), Some(b"AATAAAGT".to_vec()));
        assert_eq!(store.get_seq(id_a, 5, 5), None);
        assert_eq!(store.get_seq(id_a, 12, 15), None);
        assert_eq!(store.get_seq(id_missing, 0, 5), None);
        assert_eq!(
            store.with_seq(id_b, 4, 10, |s| s.to_vec()),
            Some(b"TTATTA".to_vec())
        );
        assert_eq!(
            store.get_contig_arc(id_b).map(|a| a.as_ref().clone()),
            Some(b"CCGGTTATTATT".to_vec())
        );
        assert_eq!(store.get_seq_by_name("chrA", 0, 4), Some(b"ACGT".to_vec()));

        // Concurrent multi-thread queries across contigs
        let store = Arc::new(store);
        let handles: Vec<_> = (0..8)
            .map(|t| {
                let st = Arc::clone(&store);
                std::thread::spawn(move || {
                    for _ in 0..1000 {
                        if t % 2 == 0 {
                            assert_eq!(st.with_seq(id_a, 4, 10, |s| s == b"AATAAA"), Some(true));
                        } else {
                            assert_eq!(st.with_seq(id_b, 4, 10, |s| s == b"TTATTA"), Some(true));
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
