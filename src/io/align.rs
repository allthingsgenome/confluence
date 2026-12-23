use anyhow::{bail, Context, Result};
use noodles::bam;
use noodles::cram;
use noodles::fasta;
use noodles::sam::{
    self,
    alignment::record::{
        cigar::{op::Kind, Op},
        data::field::{Tag, Value},
        Flags,
    },
    header::record::value::map::header::tag::SORT_ORDER,
};
use smallvec::SmallVec;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};

use crate::io::fasta::FastaStore;
use crate::io::spec::is_bigwig_path;
use crate::types::{
    AlignedRead, ChromRegistry, LongReadInputSpec, NascentInputKind, NascentInputSpec, RawOrient,
    RnaInputSpec, Strand,
};

/// Minimum leading/trailing soft-clip length (bp) checked for non-genomic poly(A)/(T) tails.
pub const MIN_POLYA_SOFTCLIP_BP: u32 = 6;

/// Deterministic FNV-1a 64-bit hash for alignment read names (`QNAME`).
/// Returns `0` for empty names (reserved sentinel for synthetic reads without QNAME);
/// maps any accidental 0 hash collision on non-empty input to `1`.
#[inline]
pub fn fnv1a_hash_64(bytes: &[u8]) -> u64 {
    if bytes.is_empty() || bytes == b"*" {
        return 0;
    }
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

struct MissingRefAdapter;

impl fasta::repository::Adapter for MissingRefAdapter {
    fn get(&mut self, name: &[u8]) -> Option<io::Result<fasta::Record>> {
        Some(Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "CRAM file requires external reference sequence '{}' (no -f/--fasta supplied). Please pass -f <genome.fa>.",
                String::from_utf8_lossy(name)
            ),
        )))
    }
}

/// Build the canonical `ChromRegistry` from the primary RNA BAM/CRAM `@SQ` headers,
/// or from nascent BAM/CRAM/BigWig or FASTA `.fai` when `rna` is empty.
pub fn build_chrom_registry(
    rna: &[RnaInputSpec],
    nascent: &[NascentInputSpec],
    fasta: Option<&FastaStore>,
) -> Result<ChromRegistry> {
    let mut registry = ChromRegistry::new();

    for spec in rna {
        register_align_header(&spec.path, &mut registry)?;
    }

    for spec in nascent {
        match &spec.kind {
            NascentInputKind::Bam(p) | NascentInputKind::Cram(p) => {
                register_align_header(p, &mut registry)?;
            }
            NascentInputKind::PairedTracks { plus, minus } => {
                if is_bigwig_path(plus) {
                    register_bigwig_chroms(plus, &mut registry)?;
                }
                if is_bigwig_path(minus) {
                    register_bigwig_chroms(minus, &mut registry)?;
                }
            }
        }
    }

    if let Some(fa) = fasta {
        for (name, len) in fa.fai_records() {
            registry.get_or_insert(name, *len);
        }
        fa.bind_registry(&registry);
    }

    Ok(registry)
}

/// Register `@SQ` contigs from long-read BAM/CRAM inputs into an existing `ChromRegistry`.
pub fn register_long_read_chroms(
    long_reads: &[LongReadInputSpec],
    registry: &mut ChromRegistry,
) -> Result<()> {
    for spec in long_reads {
        register_align_header(&spec.path, registry)?;
    }
    Ok(())
}

/// Build the canonical `ChromRegistry` from RNA, long-read, nascent, and optional FASTA headers.
pub fn build_chrom_registry_with_long(
    rna: &[RnaInputSpec],
    long_reads: &[LongReadInputSpec],
    nascent: &[NascentInputSpec],
    fasta: Option<&FastaStore>,
) -> Result<ChromRegistry> {
    let mut registry = ChromRegistry::new();
    for spec in rna {
        register_align_header(&spec.path, &mut registry)?;
    }
    for spec in long_reads {
        register_align_header(&spec.path, &mut registry)?;
    }
    for spec in nascent {
        match &spec.kind {
            NascentInputKind::Bam(p) | NascentInputKind::Cram(p) => {
                register_align_header(p, &mut registry)?;
            }
            NascentInputKind::PairedTracks { plus, minus } => {
                if is_bigwig_path(plus) {
                    register_bigwig_chroms(plus, &mut registry)?;
                }
                if is_bigwig_path(minus) {
                    register_bigwig_chroms(minus, &mut registry)?;
                }
            }
        }
    }
    if let Some(fa) = fasta {
        for (name, len) in fa.fai_records() {
            registry.get_or_insert(name, *len);
        }
        fa.bind_registry(&registry);
    }
    Ok(registry)
}

fn register_align_header(path: &Path, registry: &mut ChromRegistry) -> Result<()> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let header = if lower.ends_with(".cram") {
        let mut reader = cram::io::Reader::new(BufReader::new(
            File::open(path)
                .with_context(|| format!("Failed to open CRAM '{}'", path.display()))?,
        ));
        reader
            .read_header()
            .with_context(|| format!("Failed to read CRAM header '{}'", path.display()))?
    } else {
        let mut reader = bam::io::Reader::new(
            File::open(path).with_context(|| format!("Failed to open BAM '{}'", path.display()))?,
        );
        reader
            .read_header()
            .with_context(|| format!("Failed to read BAM header '{}'", path.display()))?
    };

    for (name, seq) in header.reference_sequences() {
        let cname = String::from_utf8_lossy(name.as_ref());
        let len = u32::try_from(usize::from(seq.length())).unwrap_or(u32::MAX);
        registry.get_or_insert(&cname, len);
    }
    Ok(())
}

fn register_bigwig_chroms(path: &Path, registry: &mut ChromRegistry) -> Result<()> {
    let bw = bigtools::BigWigRead::open_file(path)
        .map_err(|e| anyhow::anyhow!("Failed to open BigWig '{}': {}", path.display(), e))?;
    for info in bw.chroms() {
        registry.get_or_insert(&info.name, info.length);
    }
    Ok(())
}

struct BamReaderState {
    reader: bam::io::Reader<noodles::bgzf::io::Reader<File>>,
    record: bam::Record,
}

struct CramReaderState {
    reader: cram::io::Reader<BufReader<File>>,
    header: sam::Header,
    repo: fasta::Repository,
    container: cram::io::reader::Container,
    pending: VecDeque<sam::alignment::RecordBuf>,
    eof: bool,
}

enum ReaderBackend {
    Bam(Box<BamReaderState>),
    Cram(Box<CramReaderState>),
}

pub const MAX_MULTIMAP_NH: u16 = 10;

/// Index-free coordinate-sorted sequential reader for BAM and CRAM files.
pub struct AlignmentStream {
    path: PathBuf,
    backend: ReaderBackend,
    local_to_canonical: Vec<usize>,
    last_pos: Option<(usize, u32)>,
    seen_unmapped_tail: bool,
    allow_multimap: bool,
    long_read_mode: bool,
}

impl AlignmentStream {
    /// Open a BAM or CRAM stream, validating sort order and mapping `@SQ` contigs into `chrom_registry`.
    /// Defaults to strict primary + `mapq >= 1` filtering (`allow_multimap = false`).
    pub fn open(
        path: impl AsRef<Path>,
        chrom_registry: &mut ChromRegistry,
        fasta: Option<&FastaStore>,
    ) -> Result<Self> {
        Self::open_with_multimap(path, chrom_registry, fasta, false)
    }

    /// Open a BAM or CRAM stream with configurable multi-mapper admission (`2 <= NH <= MAX_MULTIMAP_NH`).
    pub fn open_with_multimap(
        path: impl AsRef<Path>,
        chrom_registry: &mut ChromRegistry,
        fasta: Option<&FastaStore>,
        allow_multimap: bool,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let lower = path.to_string_lossy().to_ascii_lowercase();

        if lower.ends_with(".cram") {
            let repo = match fasta {
                Some(f) => f.fasta_repository(),
                None => fasta::Repository::new(MissingRefAdapter),
            };
            let file = File::open(&path)
                .with_context(|| format!("Failed to open CRAM '{}'", path.display()))?;
            let mut reader = cram::io::reader::Builder::default()
                .set_reference_sequence_repository(repo.clone())
                .build_from_reader(BufReader::with_capacity(256 * 1024, file));

            let header = reader
                .read_header()
                .with_context(|| format!("Failed to read CRAM header '{}'", path.display()))?;
            validate_header_sort_order(&header, &path)?;
            let local_to_canonical = map_header_contigs(&header, chrom_registry);

            Ok(Self {
                path,
                backend: ReaderBackend::Cram(Box::new(CramReaderState {
                    reader,
                    header,
                    repo,
                    container: cram::io::reader::Container::default(),
                    pending: VecDeque::new(),
                    eof: false,
                })),
                local_to_canonical,
                last_pos: None,
                seen_unmapped_tail: false,
                allow_multimap,
                long_read_mode: false,
            })
        } else {
            let file = File::open(&path)
                .with_context(|| format!("Failed to open BAM '{}'", path.display()))?;
            let mut reader = bam::io::Reader::new(file);
            let header = reader
                .read_header()
                .with_context(|| format!("Failed to read BAM header '{}'", path.display()))?;
            validate_header_sort_order(&header, &path)?;
            let local_to_canonical = map_header_contigs(&header, chrom_registry);

            Ok(Self {
                path,
                backend: ReaderBackend::Bam(Box::new(BamReaderState {
                    reader,
                    record: bam::Record::default(),
                })),
                local_to_canonical,
                last_pos: None,
                seen_unmapped_tail: false,
                allow_multimap,
                long_read_mode: false,
            })
        }
    }

    /// Open a coordinate-sorted long-read (PacBio HiFi / Iso-Seq, ONT cDNA / Direct RNA)
    /// BAM or CRAM stream, validating sort order and mapping `@SQ` contigs into `chrom_registry`.
    /// Always parses `ts`/`XS` strand tags (including on unspliced reads) and extracts poly(A)
    /// soft-clips and arbitrary-length CIGAR intron chains.
    pub fn open_long_read(
        path: impl AsRef<Path>,
        chrom_registry: &mut ChromRegistry,
        fasta: Option<&FastaStore>,
    ) -> Result<Self> {
        let mut stream = Self::open_with_multimap(path, chrom_registry, fasta, false)?;
        stream.long_read_mode = true;
        Ok(stream)
    }

    /// Open a coordinate-sorted long-read BAM or CRAM stream against an immutable `ChromRegistry`.
    pub fn open_long_read_readonly(
        path: impl AsRef<Path>,
        chrom_registry: &ChromRegistry,
        fasta: Option<&FastaStore>,
    ) -> Result<Self> {
        let mut clone_reg = chrom_registry.clone();
        Self::open_long_read(path, &mut clone_reg, fasta)
    }

    /// Enable or disable long-read parsing mode on this stream.
    pub fn with_long_read_mode(mut self, long_read_mode: bool) -> Self {
        self.long_read_mode = long_read_mode;
        self
    }

    /// Open a BAM or CRAM stream using an already-populated immutable `ChromRegistry`.
    pub fn open_readonly(
        path: impl AsRef<Path>,
        chrom_registry: &ChromRegistry,
        fasta: Option<&FastaStore>,
    ) -> Result<Self> {
        Self::open_readonly_with_multimap(path, chrom_registry, fasta, false)
    }

    /// Open a BAM or CRAM stream using an immutable `ChromRegistry` and explicit multi-mapper opt-in.
    pub fn open_readonly_with_multimap(
        path: impl AsRef<Path>,
        chrom_registry: &ChromRegistry,
        fasta: Option<&FastaStore>,
        allow_multimap: bool,
    ) -> Result<Self> {
        let mut clone_reg = chrom_registry.clone();
        Self::open_with_multimap(path, &mut clone_reg, fasta, allow_multimap)
    }

    /// Enable or disable multi-mapper admission (`2 <= NH <= MAX_MULTIMAP_NH`) on this stream.
    pub fn with_multimap(mut self, allow_multimap: bool) -> Self {
        self.allow_multimap = allow_multimap;
        self
    }

    /// Stream and process all valid primary alignments with `mapq >= 1`.
    pub fn stream_reads(
        &mut self,
        mut on_read: impl FnMut(AlignedRead) -> Result<()>,
    ) -> Result<()> {
        while let Some(read) = self.next_read()? {
            on_read(read)?;
        }
        Ok(())
    }

    /// Return the next valid primary `AlignedRead`, or `None` at EOF.
    /// Fails fast on unsorted records or missing external CRAM reference.
    pub fn next_read(&mut self) -> Result<Option<AlignedRead>> {
        loop {
            match &mut self.backend {
                ReaderBackend::Bam(bam_state) => {
                    let BamReaderState { reader, record } = bam_state.as_mut();
                    let n = reader.read_record(record).with_context(|| {
                        format!("Failed reading BAM record in '{}'", self.path.display())
                    })?;
                    if n == 0 {
                        return Ok(None);
                    }

                    let ref_id = match record.reference_sequence_id() {
                        Some(Ok(id)) => Some(id),
                        Some(Err(e)) => {
                            return Err(e).with_context(|| {
                                format!("Invalid ref_id in BAM '{}'", self.path.display())
                            })
                        }
                        None => None,
                    };
                    let start_1 = match record.alignment_start() {
                        Some(Ok(p)) => Some(usize::from(p)),
                        Some(Err(e)) => {
                            return Err(e).with_context(|| {
                                format!("Invalid alignment start in BAM '{}'", self.path.display())
                            })
                        }
                        None => None,
                    };

                    Self::validate_record_order(
                        &self.path,
                        &mut self.last_pos,
                        &mut self.seen_unmapped_tail,
                        ref_id,
                        start_1,
                    )?;

                    let flags = record.flags();
                    if !passes_base_align_filter(flags) {
                        continue;
                    }
                    let mapq = record.mapping_quality().map(|m| m.get()).unwrap_or(255);
                    let preparsed_aux = if self.allow_multimap {
                        if !flags.is_secondary() && mapq >= 1 {
                            None
                        } else {
                            let aux = parse_bam_aux(record, true);
                            if !(2..=MAX_MULTIMAP_NH).contains(&aux.nh) {
                                continue;
                            }
                            Some(aux)
                        }
                    } else {
                        if flags.is_secondary() || mapq < 1 {
                            continue;
                        }
                        None
                    };

                    let (Some(local_ref_id), Some(s1)) = (ref_id, start_1) else {
                        continue;
                    };
                    let chrom_id = *self.local_to_canonical.get(local_ref_id).ok_or_else(|| {
                        anyhow::anyhow!(
                            "BAM record references out-of-range ref_id {} in '{}'",
                            local_ref_id,
                            self.path.display()
                        )
                    })?;
                    let start = (s1.saturating_sub(1)) as u32;

                    if let Some(aligned) = extract_bam_aligned_read(
                        record,
                        chrom_id,
                        start,
                        flags,
                        mapq,
                        &self.local_to_canonical,
                        preparsed_aux,
                        self.long_read_mode,
                    )? {
                        return Ok(Some(aligned));
                    }
                }
                ReaderBackend::Cram(cram_state) => {
                    let CramReaderState {
                        reader,
                        header,
                        repo,
                        container,
                        pending,
                        eof,
                    } = cram_state.as_mut();
                    while pending.is_empty() {
                        if *eof {
                            return Ok(None);
                        }
                        let csize = reader.read_container(container).with_context(|| {
                            format!("Failed reading CRAM container in '{}'", self.path.display())
                        })?;
                        if csize == 0 {
                            *eof = true;
                            return Ok(None);
                        }
                        let comp_header = container.compression_header().with_context(|| {
                            format!(
                                "Failed reading CRAM compression header in '{}'",
                                self.path.display()
                            )
                        })?;
                        for slice_res in container.slices() {
                            let slice = slice_res.with_context(|| {
                                format!("Failed reading CRAM slice in '{}'", self.path.display())
                            })?;
                            let (core_src, ext_srcs) =
                                slice.decode_blocks().with_context(|| {
                                    format!(
                                        "Failed decoding CRAM slice blocks in '{}'",
                                        self.path.display()
                                    )
                                })?;
                            let recs = slice
                                .records(
                                    repo.clone(),
                                    header,
                                    &comp_header,
                                    &core_src,
                                    &ext_srcs,
                                )
                                .with_context(|| {
                                    format!(
                                        "Failed decoding CRAM records in '{}' (if external reference is required, pass -f <genome.fa>)",
                                        self.path.display()
                                    )
                                })?;
                            for rec in &recs {
                                let buf = sam::alignment::RecordBuf::try_from_alignment_record(
                                    header, &rec,
                                )
                                .with_context(|| {
                                    format!(
                                        "Failed converting CRAM record in '{}'",
                                        self.path.display()
                                    )
                                })?;
                                pending.push_back(buf);
                            }
                        }
                    }

                    let rec = pending.pop_front().unwrap();
                    let ref_id = rec.reference_sequence_id();
                    let start_1 = rec.alignment_start().map(usize::from);

                    Self::validate_record_order(
                        &self.path,
                        &mut self.last_pos,
                        &mut self.seen_unmapped_tail,
                        ref_id,
                        start_1,
                    )?;

                    let flags = rec.flags();
                    if !passes_base_align_filter(flags) {
                        continue;
                    }
                    let mapq = rec.mapping_quality().map(|m| m.get()).unwrap_or(255);
                    let preparsed_aux = if self.allow_multimap {
                        if !flags.is_secondary() && mapq >= 1 {
                            None
                        } else {
                            let aux = parse_cram_aux(&rec, true);
                            if !(2..=MAX_MULTIMAP_NH).contains(&aux.nh) {
                                continue;
                            }
                            Some(aux)
                        }
                    } else {
                        if flags.is_secondary() || mapq < 1 {
                            continue;
                        }
                        None
                    };

                    let (Some(local_ref_id), Some(s1)) = (ref_id, start_1) else {
                        continue;
                    };
                    let chrom_id = *self.local_to_canonical.get(local_ref_id).ok_or_else(|| {
                        anyhow::anyhow!(
                            "CRAM record references out-of-range ref_id {} in '{}'",
                            local_ref_id,
                            self.path.display()
                        )
                    })?;
                    let start = (s1.saturating_sub(1)) as u32;

                    if let Some(aligned) = extract_cram_aligned_read_inner(
                        &rec,
                        chrom_id,
                        start,
                        flags,
                        mapq,
                        &self.local_to_canonical,
                        preparsed_aux,
                        self.long_read_mode,
                    )? {
                        return Ok(Some(aligned));
                    }
                }
            }
        }
    }

    fn validate_record_order(
        path: &Path,
        last_pos: &mut Option<(usize, u32)>,
        seen_unmapped_tail: &mut bool,
        ref_id: Option<usize>,
        start_1: Option<usize>,
    ) -> Result<()> {
        match (ref_id, start_1) {
            (Some(rid), Some(s1)) => {
                if *seen_unmapped_tail {
                    bail!(
                        "Alignment file '{}' is not coordinate-sorted: positioned record ({}:{}) appeared after unplaced unmapped records.",
                        path.display(),
                        rid,
                        s1
                    );
                }
                let pos0 = s1.saturating_sub(1) as u32;
                if let Some((prev_rid, prev_pos)) = *last_pos {
                    if rid < prev_rid || (rid == prev_rid && pos0 < prev_pos) {
                        bail!(
                            "Alignment file '{}' is not coordinate-sorted: record at ref_id={} pos={} precedes previous ref_id={} pos={}. Please sort with `samtools sort`.",
                            path.display(),
                            rid,
                            pos0 + 1,
                            prev_rid,
                            prev_pos + 1
                        );
                    }
                }
                *last_pos = Some((rid, pos0));
            }
            (None, _) | (_, None) => {
                *seen_unmapped_tail = true;
            }
        }
        Ok(())
    }
}

fn validate_header_sort_order(header: &sam::Header, path: &Path) -> Result<()> {
    if let Some(hd) = header.header() {
        if let Some(so) = hd.other_fields().get(&SORT_ORDER) {
            let so_bytes = so.as_slice();
            if so_bytes == b"queryname" || so_bytes == b"unsorted" {
                bail!(
                    "Alignment file '{}' has @HD SO:{} (coordinate-sorted BAM/CRAM required). Please sort with `samtools sort`.",
                    path.display(),
                    String::from_utf8_lossy(so_bytes)
                );
            }
        }
    }
    Ok(())
}

fn map_header_contigs(header: &sam::Header, chrom_registry: &mut ChromRegistry) -> Vec<usize> {
    header
        .reference_sequences()
        .iter()
        .map(|(name, seq)| {
            let cname = String::from_utf8_lossy(name.as_ref());
            let len = u32::try_from(usize::from(seq.length())).unwrap_or(u32::MAX);
            chrom_registry.get_or_insert(&cname, len)
        })
        .collect()
}

#[inline]
fn passes_base_align_filter(flags: Flags) -> bool {
    !flags.is_supplementary()
        && !flags.is_unmapped()
        && !flags.is_qc_fail()
        && !flags.is_duplicate()
}

#[derive(Copy, Clone, Debug)]
struct ParsedAux {
    nh: u16,
    xs: Option<Strand>,
    ts: Option<Strand>,
    nm: Option<u16>,
}

impl Default for ParsedAux {
    fn default() -> Self {
        Self {
            nh: 1,
            xs: None,
            ts: None,
            nm: None,
        }
    }
}

/// Single-pass BAM auxiliary tag scanner.
/// Always extracts `NH`, `XS`, and `ts`; extracts `NM` only when `parse_nm` is true (spliced reads).
fn parse_bam_aux(record: &bam::Record, parse_nm: bool) -> ParsedAux {
    let mut aux = ParsedAux::default();
    let xs_tag = Tag::new(b'X', b'S');
    let ts_tag = Tag::new(b't', b's');
    for item in record.data().iter() {
        let Ok((tag, val)) = item else {
            break;
        };
        if tag == Tag::ALIGNMENT_HIT_COUNT {
            if let Some(n) = val.as_int() {
                aux.nh = n.clamp(1, u16::MAX as i64) as u16;
            }
        } else if tag == xs_tag {
            aux.xs = parse_strand_value(&val);
        } else if tag == ts_tag {
            aux.ts = parse_strand_value(&val);
        } else if parse_nm && tag == Tag::EDIT_DISTANCE {
            if let Some(n) = val.as_int() {
                aux.nm = Some(n.clamp(0, u16::MAX as i64) as u16);
            }
        }
    }
    aux
}

/// Single-pass CRAM (`RecordBuf`) auxiliary tag scanner.
fn parse_cram_aux(record: &sam::alignment::RecordBuf, parse_nm: bool) -> ParsedAux {
    use sam::alignment::record_buf::data::field::Value as BufVal;

    let mut aux = ParsedAux::default();
    let xs_tag = Tag::new(b'X', b'S');
    let ts_tag = Tag::new(b't', b's');

    let parse_buf_int = |v: &BufVal| -> Option<i64> {
        match v {
            BufVal::Int8(n) => Some(i64::from(*n)),
            BufVal::UInt8(n) => Some(i64::from(*n)),
            BufVal::Int16(n) => Some(i64::from(*n)),
            BufVal::UInt16(n) => Some(i64::from(*n)),
            BufVal::Int32(n) => Some(i64::from(*n)),
            BufVal::UInt32(n) => Some(i64::from(*n)),
            _ => None,
        }
    };
    let parse_buf_strand = |v: &BufVal| -> Option<Strand> {
        match v {
            BufVal::Character(b'+') => Some(Strand::Plus),
            BufVal::Character(b'-') => Some(Strand::Minus),
            BufVal::String(s) if s.as_slice() == b"+" => Some(Strand::Plus),
            BufVal::String(s) if s.as_slice() == b"-" => Some(Strand::Minus),
            _ => None,
        }
    };

    for (tag, val) in record.data().iter() {
        if tag == Tag::ALIGNMENT_HIT_COUNT {
            if let Some(n) = parse_buf_int(val) {
                aux.nh = n.clamp(1, u16::MAX as i64) as u16;
            }
        } else if tag == xs_tag {
            aux.xs = parse_buf_strand(val);
        } else if tag == ts_tag {
            aux.ts = parse_buf_strand(val);
        } else if parse_nm && tag == Tag::EDIT_DISTANCE {
            if let Some(n) = parse_buf_int(val) {
                aux.nm = Some(n.clamp(0, u16::MAX as i64) as u16);
            }
        }
    }
    aux
}

#[inline]
fn extract_raw_orient(flags: Flags) -> RawOrient {
    let is_rev = flags.is_reverse_complemented();
    if flags.is_segmented() && flags.is_last_segment() && !flags.is_first_segment() {
        if is_rev {
            RawOrient::R2Rev
        } else {
            RawOrient::R2Fwd
        }
    } else if is_rev {
        RawOrient::R1Rev
    } else {
        RawOrient::R1Fwd
    }
}

struct CigarParsed {
    end: u32,
    blocks: SmallVec<[(u32, u32); 4]>,
    introns: SmallVec<[(u32, u32); 3]>,
    left_overhangs: SmallVec<[u16; 3]>,
    right_overhangs: SmallVec<[u16; 3]>,
    x_mismatches: u32,
    leading_softclip: u32,
    trailing_softclip: u32,
}

fn parse_cigar_ops(start: u32, ops: impl Iterator<Item = io::Result<Op>>) -> Result<CigarParsed> {
    let mut cur = start;
    let mut cur_block_start: Option<u32> = None;
    let mut blocks: SmallVec<[(u32, u32); 4]> = SmallVec::new();
    let mut introns: SmallVec<[(u32, u32); 3]> = SmallVec::new();
    let mut prefix_aligned: SmallVec<[u32; 3]> = SmallVec::new();
    let mut aligned_query_so_far: u32 = 0;
    let mut x_mismatches: u32 = 0;
    let mut seen_aligned_op = false;
    let mut leading_softclip: u32 = 0;
    let mut trailing_softclip: u32 = 0;

    for op_res in ops {
        let op = op_res?;
        let len = op.len() as u32;
        match op.kind() {
            Kind::Match | Kind::SequenceMatch => {
                seen_aligned_op = true;
                trailing_softclip = 0;
                if cur_block_start.is_none() {
                    cur_block_start = Some(cur);
                }
                cur = cur.saturating_add(len);
                aligned_query_so_far = aligned_query_so_far.saturating_add(len);
            }
            Kind::SequenceMismatch => {
                seen_aligned_op = true;
                trailing_softclip = 0;
                if cur_block_start.is_none() {
                    cur_block_start = Some(cur);
                }
                cur = cur.saturating_add(len);
                aligned_query_so_far = aligned_query_so_far.saturating_add(len);
                x_mismatches = x_mismatches.saturating_add(len);
            }
            Kind::Deletion => {
                seen_aligned_op = true;
                trailing_softclip = 0;
                if cur_block_start.is_none() {
                    cur_block_start = Some(cur);
                }
                cur = cur.saturating_add(len);
            }
            Kind::Skip => {
                seen_aligned_op = true;
                trailing_softclip = 0;
                if let Some(bs) = cur_block_start.take() {
                    if cur > bs {
                        blocks.push((bs, cur));
                    }
                }
                let intron_start = cur;
                cur = cur.saturating_add(len);
                let intron_end = cur;
                if intron_end > intron_start {
                    introns.push((intron_start, intron_end));
                    prefix_aligned.push(aligned_query_so_far);
                }
            }
            Kind::Insertion => {
                seen_aligned_op = true;
                trailing_softclip = 0;
            }
            Kind::SoftClip => {
                if !seen_aligned_op {
                    leading_softclip = leading_softclip.saturating_add(len);
                } else {
                    trailing_softclip = trailing_softclip.saturating_add(len);
                }
            }
            Kind::HardClip | Kind::Pad => {}
        }
    }

    if let Some(bs) = cur_block_start.take() {
        if cur > bs {
            blocks.push((bs, cur));
        }
    }

    // Compute total aligned query bases on the left/right side of each splice junction
    // (capped at u16::MAX) so 3-15 bp micro-exons retain their full flanking anchor overhang.
    let total_aligned = aligned_query_so_far;
    let mut left_overhangs: SmallVec<[u16; 3]> = SmallVec::with_capacity(prefix_aligned.len());
    let mut right_overhangs: SmallVec<[u16; 3]> = SmallVec::with_capacity(prefix_aligned.len());
    for pref in prefix_aligned {
        let suf = total_aligned.saturating_sub(pref);
        left_overhangs.push(pref.min(u16::MAX as u32) as u16);
        right_overhangs.push(suf.min(u16::MAX as u32) as u16);
    }

    Ok(CigarParsed {
        end: cur,
        blocks,
        introns,
        left_overhangs,
        right_overhangs,
        x_mismatches,
        leading_softclip,
        trailing_softclip,
    })
}

/// Inspect leading/trailing soft-clips (`>= 6 bp`) of a BAM sequence for non-genomic
/// poly(T) at the left end (`>= 80% T` => `polya_softclip_5p`) or poly(A) at the right end
/// (`>= 80% A` => `polya_softclip_3p`). Returns `(polya_softclip_5p, polya_softclip_3p)`.
fn extract_bam_polya_softclips(
    record: &bam::Record,
    leading_sc: u32,
    trailing_sc: u32,
) -> (u16, u16) {
    if leading_sc < MIN_POLYA_SOFTCLIP_BP && trailing_sc < MIN_POLYA_SOFTCLIP_BP {
        return (0, 0);
    }
    let seq = record.sequence();
    let seq_len = seq.len();
    if seq_len == 0 {
        return (0, 0);
    }

    let polya_5p = if leading_sc >= MIN_POLYA_SOFTCLIP_BP && (leading_sc as usize) <= seq_len {
        let k = leading_sc as usize;
        let mut t_cnt = 0usize;
        for i in 0..k {
            if matches!(seq.get(i), Some(b'T' | b't')) {
                t_cnt += 1;
            }
        }
        if t_cnt.saturating_mul(5) >= k.saturating_mul(4) {
            leading_sc.min(u16::MAX as u32) as u16
        } else {
            0
        }
    } else {
        0
    };

    let polya_3p = if trailing_sc >= MIN_POLYA_SOFTCLIP_BP && (trailing_sc as usize) <= seq_len {
        let k = trailing_sc as usize;
        let start = seq_len - k;
        let mut a_cnt = 0usize;
        for i in start..seq_len {
            if matches!(seq.get(i), Some(b'A' | b'a')) {
                a_cnt += 1;
            }
        }
        if a_cnt.saturating_mul(5) >= k.saturating_mul(4) {
            trailing_sc.min(u16::MAX as u32) as u16
        } else {
            0
        }
    } else {
        0
    };

    (polya_5p, polya_3p)
}

/// Inspect leading/trailing soft-clips (`>= 6 bp`) of an ASCII DNA slice for poly(T)/poly(A) tails.
/// Returns `(polya_softclip_5p, polya_softclip_3p)`.
fn extract_slice_polya_softclips(seq: &[u8], leading_sc: u32, trailing_sc: u32) -> (u16, u16) {
    if leading_sc < MIN_POLYA_SOFTCLIP_BP && trailing_sc < MIN_POLYA_SOFTCLIP_BP {
        return (0, 0);
    }
    let seq_len = seq.len();
    if seq_len == 0 {
        return (0, 0);
    }

    let polya_5p = if leading_sc >= MIN_POLYA_SOFTCLIP_BP && (leading_sc as usize) <= seq_len {
        let k = leading_sc as usize;
        let t_cnt = seq[..k]
            .iter()
            .filter(|&&b| matches!(b, b'T' | b't'))
            .count();
        if t_cnt.saturating_mul(5) >= k.saturating_mul(4) {
            leading_sc.min(u16::MAX as u32) as u16
        } else {
            0
        }
    } else {
        0
    };

    let polya_3p = if trailing_sc >= MIN_POLYA_SOFTCLIP_BP && (trailing_sc as usize) <= seq_len {
        let k = trailing_sc as usize;
        let a_cnt = seq[seq_len - k..]
            .iter()
            .filter(|&&b| matches!(b, b'A' | b'a'))
            .count();
        if a_cnt.saturating_mul(5) >= k.saturating_mul(4) {
            trailing_sc.min(u16::MAX as u32) as u16
        } else {
            0
        }
    } else {
        0
    };

    (polya_5p, polya_3p)
}

fn parse_strand_value(val: &Value<'_>) -> Option<Strand> {
    match val {
        Value::Character(b'+') => Some(Strand::Plus),
        Value::Character(b'-') => Some(Strand::Minus),
        Value::String(s) => {
            let b: &[u8] = s.as_ref();
            if b == b"+" {
                Some(Strand::Plus)
            } else if b == b"-" {
                Some(Strand::Minus)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn resolve_xs_or_ts_strand(xs: Option<Strand>, ts: Option<Strand>, flags: Flags) -> Option<Strand> {
    xs.or_else(|| {
        ts.map(|s| {
            if flags.is_reverse_complemented() {
                s.flip()
            } else {
                s
            }
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn extract_bam_aligned_read(
    record: &bam::Record,
    chrom_id: usize,
    start: u32,
    flags: Flags,
    mapq: u8,
    local_to_canonical: &[usize],
    preparsed_aux: Option<ParsedAux>,
    _long_read_mode: bool,
) -> Result<Option<AlignedRead>> {
    let parsed = parse_cigar_ops(start, record.cigar().iter())?;
    if parsed.blocks.is_empty() || parsed.end <= start {
        return Ok(None);
    }

    let is_spliced = !parsed.introns.is_empty();
    let aux = preparsed_aux.unwrap_or_else(|| parse_bam_aux(record, is_spliced));
    let nh = aux.nh;
    let xs_strand = resolve_xs_or_ts_strand(aux.xs, aux.ts, flags);
    let mismatches = if is_spliced {
        aux.nm
            .unwrap_or_else(|| parsed.x_mismatches.min(u16::MAX as u32) as u16)
    } else {
        parsed.x_mismatches.min(u16::MAX as u32) as u16
    };

    let qname_hash = record
        .name()
        .map(|n| fnv1a_hash_64(n.as_ref()))
        .unwrap_or(0);
    let (polya_softclip_5p, polya_softclip_3p) =
        extract_bam_polya_softclips(record, parsed.leading_softclip, parsed.trailing_softclip);

    let mate_chrom_id = if flags.is_segmented() && !flags.is_mate_unmapped() {
        match record.mate_reference_sequence_id() {
            Some(Ok(m_rid)) => local_to_canonical.get(m_rid).copied(),
            _ => None,
        }
    } else {
        None
    };

    let mate_start = if mate_chrom_id.is_some() {
        match record.mate_alignment_start() {
            Some(Ok(p)) => Some((usize::from(p).saturating_sub(1)) as u32),
            _ => None,
        }
    } else {
        None
    };

    Ok(Some(AlignedRead {
        chrom_id,
        start,
        end: parsed.end,
        blocks: parsed.blocks,
        introns: parsed.introns,
        left_overhangs: parsed.left_overhangs,
        right_overhangs: parsed.right_overhangs,
        raw_orient: extract_raw_orient(flags),
        is_paired: flags.is_segmented(),
        is_proper_pair: flags.is_properly_segmented(),
        mate_chrom_id,
        mate_start,
        tlen: record.template_length(),
        mapq,
        nh,
        is_secondary: flags.is_secondary(),
        xs_strand,
        mismatches,
        qname_hash,
        polya_softclip_3p,
        polya_softclip_5p,
    }))
}

#[cfg(test)]
fn extract_cram_aligned_read(
    record: &sam::alignment::RecordBuf,
    chrom_id: usize,
    start: u32,
    flags: Flags,
    mapq: u8,
    local_to_canonical: &[usize],
) -> Result<Option<AlignedRead>> {
    extract_cram_aligned_read_inner(
        record,
        chrom_id,
        start,
        flags,
        mapq,
        local_to_canonical,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_cram_aligned_read_inner(
    record: &sam::alignment::RecordBuf,
    chrom_id: usize,
    start: u32,
    flags: Flags,
    mapq: u8,
    local_to_canonical: &[usize],
    preparsed_aux: Option<ParsedAux>,
    _long_read_mode: bool,
) -> Result<Option<AlignedRead>> {
    let ops = record.cigar().as_ref().iter().copied().map(Ok);
    let parsed = parse_cigar_ops(start, ops)?;
    if parsed.blocks.is_empty() || parsed.end <= start {
        return Ok(None);
    }

    let is_spliced = !parsed.introns.is_empty();
    let aux = preparsed_aux.unwrap_or_else(|| parse_cram_aux(record, is_spliced));
    let nh = aux.nh;
    let xs_strand = resolve_xs_or_ts_strand(aux.xs, aux.ts, flags);
    let mismatches = if is_spliced {
        aux.nm
            .unwrap_or_else(|| parsed.x_mismatches.min(u16::MAX as u32) as u16)
    } else {
        parsed.x_mismatches.min(u16::MAX as u32) as u16
    };

    let qname_hash = record
        .name()
        .map(|n| fnv1a_hash_64(n.as_ref()))
        .unwrap_or(0);
    let (polya_softclip_5p, polya_softclip_3p) = extract_slice_polya_softclips(
        record.sequence().as_ref(),
        parsed.leading_softclip,
        parsed.trailing_softclip,
    );

    let mate_chrom_id = if flags.is_segmented() && !flags.is_mate_unmapped() {
        record
            .mate_reference_sequence_id()
            .and_then(|m_rid| local_to_canonical.get(m_rid).copied())
    } else {
        None
    };

    let mate_start = if mate_chrom_id.is_some() {
        record
            .mate_alignment_start()
            .map(|p| (usize::from(p).saturating_sub(1)) as u32)
    } else {
        None
    };

    Ok(Some(AlignedRead {
        chrom_id,
        start,
        end: parsed.end,
        blocks: parsed.blocks,
        introns: parsed.introns,
        left_overhangs: parsed.left_overhangs,
        right_overhangs: parsed.right_overhangs,
        raw_orient: extract_raw_orient(flags),
        is_paired: flags.is_segmented(),
        is_proper_pair: flags.is_properly_segmented(),
        mate_chrom_id,
        mate_start,
        tlen: record.template_length(),
        mapq,
        nh,
        is_secondary: flags.is_secondary(),
        xs_strand,
        mismatches,
        qname_hash,
        polya_softclip_3p,
        polya_softclip_5p,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use noodles::core::Position;
    use noodles::sam::alignment::io::Write as AlignmentWrite;
    use noodles::sam::alignment::record_buf::{
        data::field::Value as BufValue, Cigar as BufCigar, Data as BufData, RecordBuf,
    };
    use noodles::sam::header::record::value::map::{
        Header as SamHeaderRecord, Map, ReferenceSequence,
    };
    use std::num::NonZeroUsize;
    use tempfile::TempDir;

    fn make_record_buf(
        flags: Flags,
        xs: Option<char>,
        ts: Option<char>,
        use_string_tag: bool,
    ) -> RecordBuf {
        let mut data = BufData::default();
        let make_val = |c: char| {
            if use_string_tag {
                BufValue::from(c.to_string())
            } else {
                BufValue::Character(c as u8)
            }
        };
        if let Some(x) = xs {
            data.insert(Tag::new(b'X', b'S'), make_val(x));
        }
        if let Some(t) = ts {
            data.insert(Tag::new(b't', b's'), make_val(t));
        }
        RecordBuf::builder()
            .set_name("r1")
            .set_flags(flags)
            .set_reference_sequence_id(0)
            .set_alignment_start(Position::try_from(101).unwrap())
            .set_cigar(BufCigar::from(vec![Op::new(Kind::Match, 50)]))
            .set_data(data)
            .build()
    }

    #[test]
    fn ts_tag_flips_on_reverse_complement_while_xs_keeps_priority_unflipped() {
        let fwd = Flags::empty();
        let rc = Flags::REVERSE_COMPLEMENTED;

        // 1. CRAM RecordBuf path (extract_cram_aligned_read)
        let cases = [
            (fwd, None, Some('+'), Some(Strand::Plus)),
            (fwd, None, Some('-'), Some(Strand::Minus)),
            (rc, None, Some('+'), Some(Strand::Minus)),
            (rc, None, Some('-'), Some(Strand::Plus)),
            (rc, Some('+'), None, Some(Strand::Plus)),
            (rc, Some('+'), Some('-'), Some(Strand::Plus)),
            (rc, Some('-'), Some('+'), Some(Strand::Minus)),
        ];
        for (flags, xs, ts, expected) in cases {
            for use_str in [false, true] {
                let rec = make_record_buf(flags, xs, ts, use_str);
                let aligned = extract_cram_aligned_read(&rec, 0, 100, flags, 60, &[0])
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    aligned.xs_strand, expected,
                    "CRAM path failed for flags={flags:?}, xs={xs:?}, ts={ts:?}, use_str={use_str}"
                );
            }
        }

        // 2. BAM path (AlignmentStream -> extract_bam_aligned_read)
        let dir = TempDir::new().unwrap();
        let bam_path = dir.path().join("ts_strand.bam");
        let mut hd = Map::<SamHeaderRecord>::default();
        hd.other_fields_mut()
            .insert(SORT_ORDER, "coordinate".into());
        let header = sam::Header::builder()
            .set_header(hd)
            .add_reference_sequence(
                "chr1",
                Map::<ReferenceSequence>::new(NonZeroUsize::new(5000).unwrap()),
            )
            .build();
        {
            let file = File::create(&bam_path).unwrap();
            let mut writer = bam::io::Writer::new(file);
            writer.write_header(&header).unwrap();
            for &(flags, xs, ts, _) in &cases {
                let rec = make_record_buf(flags, xs, ts, false);
                writer.write_alignment_record(&header, &rec).unwrap();
            }
            writer.try_finish().unwrap();
        }

        let mut reg = ChromRegistry::new();
        let mut stream = AlignmentStream::open(&bam_path, &mut reg, None).unwrap();
        let mut reads = Vec::new();
        stream
            .stream_reads(|r| {
                reads.push(r);
                Ok(())
            })
            .unwrap();
        assert_eq!(reads.len(), cases.len());
        for (idx, (&(flags, xs, ts, expected), read)) in cases.iter().zip(reads.iter()).enumerate()
        {
            assert_eq!(
                read.xs_strand, expected,
                "BAM path failed at index {idx} for flags={flags:?}, xs={xs:?}, ts={ts:?}"
            );
        }
    }

    #[test]
    fn micro_exon_uses_total_aligned_query_overhang_not_micro_block_len() {
        // 70M 500N 6M 600N 74M -> total aligned = 150 bp; 6 bp micro-exon must NOT have 6 bp overhang!
        let cigar = vec![
            Op::new(Kind::Match, 70),
            Op::new(Kind::Skip, 500),
            Op::new(Kind::Match, 6),
            Op::new(Kind::Skip, 600),
            Op::new(Kind::Match, 74),
        ];
        let rec = RecordBuf::builder()
            .set_name("micro_read")
            .set_flags(Flags::empty())
            .set_reference_sequence_id(0)
            .set_alignment_start(Position::try_from(1001).unwrap())
            .set_cigar(BufCigar::from(cigar.clone()))
            .build();

        // CRAM path
        let cram_r = extract_cram_aligned_read(&rec, 0, 1000, Flags::empty(), 60, &[0])
            .unwrap()
            .unwrap();
        assert_eq!(
            cram_r.blocks.as_slice(),
            &[(1000, 1070), (1570, 1576), (2176, 2250)]
        );
        assert_eq!(cram_r.introns.as_slice(), &[(1070, 1570), (1576, 2176)]);
        assert_eq!(cram_r.left_overhangs.as_slice(), &[70, 76]);
        assert_eq!(cram_r.right_overhangs.as_slice(), &[80, 74]);
        assert_eq!(cram_r.qname_hash, fnv1a_hash_64(b"micro_read"));
        assert_ne!(cram_r.qname_hash, 0);

        // BAM path round-trip
        let dir = TempDir::new().unwrap();
        let bam_path = dir.path().join("micro.bam");
        let mut hd = Map::<SamHeaderRecord>::default();
        hd.other_fields_mut()
            .insert(SORT_ORDER, "coordinate".into());
        let header = sam::Header::builder()
            .set_header(hd)
            .add_reference_sequence(
                "chr1",
                Map::<ReferenceSequence>::new(NonZeroUsize::new(10_000).unwrap()),
            )
            .build();
        {
            let file = File::create(&bam_path).unwrap();
            let mut writer = bam::io::Writer::new(file);
            writer.write_header(&header).unwrap();
            writer.write_alignment_record(&header, &rec).unwrap();
            writer.try_finish().unwrap();
        }
        let mut reg = ChromRegistry::new();
        let mut stream = AlignmentStream::open(&bam_path, &mut reg, None).unwrap();
        let bam_r = stream.next_read().unwrap().unwrap();
        assert_eq!(bam_r.left_overhangs.as_slice(), &[70, 76]);
        assert_eq!(bam_r.right_overhangs.as_slice(), &[80, 74]);
        assert_eq!(bam_r.qname_hash, fnv1a_hash_64(b"micro_read"));
    }

    #[test]
    fn polya_softclip_extraction_detects_trailing_a_and_leading_t_and_rejects_adapters() {
        use noodles::sam::alignment::record_buf::Sequence as BufSeq;

        let make_seq_rec = |name: &str, pos1: usize, ops: Vec<Op>, seq: &[u8]| -> RecordBuf {
            RecordBuf::builder()
                .set_name(name)
                .set_flags(Flags::empty())
                .set_reference_sequence_id(0)
                .set_alignment_start(Position::try_from(pos1).unwrap())
                .set_cigar(BufCigar::from(ops))
                .set_sequence(BufSeq::from(seq))
                .build()
        };

        // 1) + strand trailing 10S poly(A) (9/10 A = 90% >= 80%)
        let mut s1 = vec![b'C'; 40];
        s1.extend_from_slice(b"AAAAAGAAAA");
        let r_polya = make_seq_rec(
            "polya_3p",
            101,
            vec![Op::new(Kind::Match, 40), Op::new(Kind::SoftClip, 10)],
            &s1,
        );

        // 2) - strand leading 8S poly(T) preceded by 5H hard-clip (7/8 T = 87.5% >= 80%)
        let mut s2 = b"TTTCTTTT".to_vec();
        s2.extend(std::iter::repeat_n(b'G', 40));
        let r_polyt = make_seq_rec(
            "polyt_5p",
            121,
            vec![
                Op::new(Kind::HardClip, 5),
                Op::new(Kind::SoftClip, 8),
                Op::new(Kind::Match, 40),
            ],
            &s2,
        );

        // 3) Too short soft-clip (5S = AAAAA < 6 bp) -> must be 0
        let mut s3 = vec![b'G'; 40];
        s3.extend_from_slice(b"AAAAA");
        let r_short = make_seq_rec(
            "short_5s",
            141,
            vec![Op::new(Kind::Match, 40), Op::new(Kind::SoftClip, 5)],
            &s3,
        );

        // 4) Non-polyA adapter soft-clip (10S = AAAAAACCCC -> 60% A < 80%) -> must be 0
        let mut s4 = vec![b'G'; 40];
        s4.extend_from_slice(b"AAAAAACCCC");
        let r_adapter = make_seq_rec(
            "adapter_10s",
            161,
            vec![Op::new(Kind::Match, 40), Op::new(Kind::SoftClip, 10)],
            &s4,
        );

        // Test CRAM RecordBuf path directly
        let c1 = extract_cram_aligned_read(&r_polya, 0, 100, Flags::empty(), 60, &[0])
            .unwrap()
            .unwrap();
        assert_eq!((c1.polya_softclip_5p, c1.polya_softclip_3p), (0, 10));
        let c2 = extract_cram_aligned_read(&r_polyt, 0, 120, Flags::empty(), 60, &[0])
            .unwrap()
            .unwrap();
        assert_eq!((c2.polya_softclip_5p, c2.polya_softclip_3p), (8, 0));
        let c3 = extract_cram_aligned_read(&r_short, 0, 140, Flags::empty(), 60, &[0])
            .unwrap()
            .unwrap();
        assert_eq!((c3.polya_softclip_5p, c3.polya_softclip_3p), (0, 0));
        let c4 = extract_cram_aligned_read(&r_adapter, 0, 160, Flags::empty(), 60, &[0])
            .unwrap()
            .unwrap();
        assert_eq!((c4.polya_softclip_5p, c4.polya_softclip_3p), (0, 0));

        // Test BAM streaming path (4-bit packed BAM sequence)
        let dir = TempDir::new().unwrap();
        let bam_path = dir.path().join("polya.bam");
        let mut hd = Map::<SamHeaderRecord>::default();
        hd.other_fields_mut()
            .insert(SORT_ORDER, "coordinate".into());
        let header = sam::Header::builder()
            .set_header(hd)
            .add_reference_sequence(
                "chr1",
                Map::<ReferenceSequence>::new(NonZeroUsize::new(5000).unwrap()),
            )
            .build();
        {
            let file = File::create(&bam_path).unwrap();
            let mut writer = bam::io::Writer::new(file);
            writer.write_header(&header).unwrap();
            for rec in [&r_polya, &r_polyt, &r_short, &r_adapter] {
                writer.write_alignment_record(&header, rec).unwrap();
            }
            writer.try_finish().unwrap();
        }
        let mut reg = ChromRegistry::new();
        let mut stream = AlignmentStream::open_long_read(&bam_path, &mut reg, None).unwrap();
        let mut reads = Vec::new();
        stream
            .stream_reads(|r| {
                reads.push(r);
                Ok(())
            })
            .unwrap();
        assert_eq!(reads.len(), 4);
        assert_eq!((reads[0].polya_softclip_5p, reads[0].polya_softclip_3p), (0, 10));
        assert_eq!((reads[1].polya_softclip_5p, reads[1].polya_softclip_3p), (8, 0));
        assert_eq!((reads[2].polya_softclip_5p, reads[2].polya_softclip_3p), (0, 0));
        assert_eq!((reads[3].polya_softclip_5p, reads[3].polya_softclip_3p), (0, 0));
    }

    #[test]
    fn open_long_read_handles_20_introns_and_unspliced_minimap2_ts_tags() {
        let dir = TempDir::new().unwrap();
        let bam_path = dir.path().join("pacbio.bam");
        let mut hd = Map::<SamHeaderRecord>::default();
        hd.other_fields_mut()
            .insert(SORT_ORDER, "coordinate".into());
        let header = sam::Header::builder()
            .set_header(hd)
            .add_reference_sequence(
                "chr1",
                Map::<ReferenceSequence>::new(NonZeroUsize::new(100_000).unwrap()),
            )
            .build();

        // Build a 20-intron PacBio read (21 exons x 100 bp, 20 introns x 400 bp)
        let mut ops = Vec::new();
        for i in 0..21 {
            ops.push(Op::new(Kind::Match, 100));
            if i < 20 {
                ops.push(Op::new(Kind::Skip, 400));
            }
        }
        let mut data_spliced = BufData::default();
        data_spliced.insert(Tag::new(b't', b's'), BufValue::Character(b'+'));
        data_spliced.insert(Tag::EDIT_DISTANCE, BufValue::from(4i32));
        let long_rec = RecordBuf::builder()
            .set_name("pacbio_20introns")
            .set_flags(Flags::empty())
            .set_reference_sequence_id(0)
            .set_alignment_start(Position::try_from(1001).unwrap())
            .set_cigar(BufCigar::from(ops))
            .set_data(data_spliced)
            .build();

        // Unspliced reverse-complemented minimap2 -uf read carrying ts:A:+ -> Strand::Minus
        let mut data_unspliced = BufData::default();
        data_unspliced.insert(Tag::new(b't', b's'), BufValue::Character(b'+'));
        data_unspliced.insert(Tag::EDIT_DISTANCE, BufValue::from(9i32));
        let unspliced_rc = RecordBuf::builder()
            .set_name("pacbio_unspliced_minus")
            .set_flags(Flags::REVERSE_COMPLEMENTED)
            .set_reference_sequence_id(0)
            .set_alignment_start(Position::try_from(20001).unwrap())
            .set_cigar(BufCigar::from(vec![Op::new(Kind::Match, 1200)]))
            .set_data(data_unspliced)
            .build();

        {
            let file = File::create(&bam_path).unwrap();
            let mut writer = bam::io::Writer::new(file);
            writer.write_header(&header).unwrap();
            writer.write_alignment_record(&header, &long_rec).unwrap();
            writer.write_alignment_record(&header, &unspliced_rc).unwrap();
            writer.try_finish().unwrap();
        }

        let mut reg = ChromRegistry::new();
        let mut stream = AlignmentStream::open_long_read(&bam_path, &mut reg, None).unwrap();
        let mut reads = Vec::new();
        stream
            .stream_reads(|r| {
                reads.push(r);
                Ok(())
            })
            .unwrap();

        assert_eq!(reads.len(), 2);
        assert_eq!(reads[0].introns.len(), 20);
        assert_eq!(reads[0].blocks.len(), 21);
        assert_eq!(reads[0].xs_strand, Some(Strand::Plus));
        assert_eq!(reads[0].mismatches, 4);
        assert_eq!(reads[0].left_overhangs[0], 100);
        assert_eq!(reads[0].right_overhangs[0], 2000);
        assert_eq!(reads[0].left_overhangs[19], 2000);
        assert_eq!(reads[0].right_overhangs[19], 100);

        // Unspliced long read retains ts -> Strand::Minus, skips NM on unspliced read (mismatches=0).
        assert_eq!(reads[1].introns.len(), 0);
        assert_eq!(reads[1].xs_strand, Some(Strand::Minus));
        assert_eq!(reads[1].mismatches, 0);
    }
}
