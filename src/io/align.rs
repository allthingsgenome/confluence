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
    AlignedRead, ChromRegistry, NascentInputKind, NascentInputSpec, RawOrient, RnaInputSpec, Strand,
};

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
            })
        }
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
                    if self.allow_multimap {
                        let nh = extract_bam_nh(record);
                        let admit = (!flags.is_secondary() && mapq >= 1)
                            || (2..=MAX_MULTIMAP_NH).contains(&nh);
                        if !admit {
                            continue;
                        }
                    } else if flags.is_secondary() || mapq < 1 {
                        continue;
                    }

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
                    if self.allow_multimap {
                        let nh = extract_cram_nh(&rec);
                        let admit = (!flags.is_secondary() && mapq >= 1)
                            || (2..=MAX_MULTIMAP_NH).contains(&nh);
                        if !admit {
                            continue;
                        }
                    } else if flags.is_secondary() || mapq < 1 {
                        continue;
                    }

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

                    if let Some(aligned) = extract_cram_aligned_read(
                        &rec,
                        chrom_id,
                        start,
                        flags,
                        mapq,
                        &self.local_to_canonical,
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

#[inline]
fn extract_bam_nh(record: &bam::Record) -> u16 {
    match record.data().get(&Tag::ALIGNMENT_HIT_COUNT) {
        Some(Ok(val)) => val
            .as_int()
            .map(|n| n.clamp(1, u16::MAX as i64) as u16)
            .unwrap_or(1),
        _ => 1,
    }
}

#[inline]
fn extract_cram_nh(record: &sam::alignment::RecordBuf) -> u16 {
    use sam::alignment::record_buf::data::field::Value as BufVal;
    record
        .data()
        .get(&Tag::ALIGNMENT_HIT_COUNT)
        .and_then(|v| match v {
            BufVal::Int8(n) => Some(i64::from(*n)),
            BufVal::UInt8(n) => Some(i64::from(*n)),
            BufVal::Int16(n) => Some(i64::from(*n)),
            BufVal::UInt16(n) => Some(i64::from(*n)),
            BufVal::Int32(n) => Some(i64::from(*n)),
            BufVal::UInt32(n) => Some(i64::from(*n)),
            _ => None,
        })
        .map(|n| n.clamp(1, u16::MAX as i64) as u16)
        .unwrap_or(1)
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
}

fn parse_cigar_ops(start: u32, ops: impl Iterator<Item = io::Result<Op>>) -> Result<CigarParsed> {
    let mut cur = start;
    let mut cur_block_start: Option<u32> = None;
    let mut blocks: SmallVec<[(u32, u32); 4]> = SmallVec::new();
    let mut introns: SmallVec<[(u32, u32); 3]> = SmallVec::new();
    let mut left_overhangs: SmallVec<[u16; 3]> = SmallVec::new();
    let mut right_overhangs: SmallVec<[u16; 3]> = SmallVec::new();
    let mut x_mismatches: u32 = 0;

    for op_res in ops {
        let op = op_res?;
        let len = op.len() as u32;
        match op.kind() {
            Kind::Match | Kind::SequenceMatch | Kind::Deletion => {
                if cur_block_start.is_none() {
                    cur_block_start = Some(cur);
                }
                cur = cur.saturating_add(len);
            }
            Kind::SequenceMismatch => {
                if cur_block_start.is_none() {
                    cur_block_start = Some(cur);
                }
                cur = cur.saturating_add(len);
                x_mismatches = x_mismatches.saturating_add(len);
            }
            Kind::Skip => {
                let left_ov = if let Some(bs) = cur_block_start.take() {
                    let blen = cur.saturating_sub(bs);
                    if blen > 0 {
                        blocks.push((bs, cur));
                        if right_overhangs.len() < introns.len() {
                            right_overhangs.push(blen.min(u16::MAX as u32) as u16);
                        }
                    } else if right_overhangs.len() < introns.len() {
                        right_overhangs.push(0);
                    }
                    blen
                } else {
                    if right_overhangs.len() < introns.len() {
                        right_overhangs.push(0);
                    }
                    0
                };
                let intron_start = cur;
                cur = cur.saturating_add(len);
                let intron_end = cur;
                if intron_end > intron_start {
                    introns.push((intron_start, intron_end));
                    left_overhangs.push(left_ov.min(u16::MAX as u32) as u16);
                }
            }
            Kind::Insertion | Kind::SoftClip | Kind::HardClip | Kind::Pad => {}
        }
    }

    if let Some(bs) = cur_block_start.take() {
        let blen = cur.saturating_sub(bs);
        if blen > 0 {
            blocks.push((bs, cur));
            if right_overhangs.len() < introns.len() {
                right_overhangs.push(blen.min(u16::MAX as u32) as u16);
            }
        }
    }
    while right_overhangs.len() < introns.len() {
        right_overhangs.push(0);
    }

    Ok(CigarParsed {
        end: cur,
        blocks,
        introns,
        left_overhangs,
        right_overhangs,
        x_mismatches,
    })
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

fn extract_bam_aligned_read(
    record: &bam::Record,
    chrom_id: usize,
    start: u32,
    flags: Flags,
    mapq: u8,
    local_to_canonical: &[usize],
) -> Result<Option<AlignedRead>> {
    let parsed = parse_cigar_ops(start, record.cigar().iter())?;
    if parsed.blocks.is_empty() || parsed.end <= start {
        return Ok(None);
    }

    let data = record.data();
    let nh: u16 = extract_bam_nh(record);

    let xs_tag = Tag::new(b'X', b'S');
    let ts_tag = Tag::new(b't', b's');
    let xs_val = match data.get(&xs_tag) {
        Some(Ok(val)) => parse_strand_value(&val),
        _ => None,
    };
    let ts_val = match data.get(&ts_tag) {
        Some(Ok(val)) => parse_strand_value(&val),
        _ => None,
    };
    let xs_strand = resolve_xs_or_ts_strand(xs_val, ts_val, flags);

    let nm: Option<u16> = match data.get(&Tag::EDIT_DISTANCE) {
        Some(Ok(val)) => val.as_int().map(|n| n.clamp(0, u16::MAX as i64) as u16),
        _ => None,
    };
    let mismatches = nm.unwrap_or_else(|| parsed.x_mismatches.min(u16::MAX as u32) as u16);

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
        ..Default::default()
    }))
}

fn extract_cram_aligned_read(
    record: &sam::alignment::RecordBuf,
    chrom_id: usize,
    start: u32,
    flags: Flags,
    mapq: u8,
    local_to_canonical: &[usize],
) -> Result<Option<AlignedRead>> {
    use sam::alignment::record_buf::data::field::Value as BufVal;

    let ops = record.cigar().as_ref().iter().copied().map(Ok);
    let parsed = parse_cigar_ops(start, ops)?;
    if parsed.blocks.is_empty() || parsed.end <= start {
        return Ok(None);
    }

    let data = record.data();
    let nh: u16 = extract_cram_nh(record);

    let parse_buf_strand = |v: &BufVal| -> Option<Strand> {
        match v {
            BufVal::Character(b'+') => Some(Strand::Plus),
            BufVal::Character(b'-') => Some(Strand::Minus),
            BufVal::String(s) if s.as_slice() == b"+" => Some(Strand::Plus),
            BufVal::String(s) if s.as_slice() == b"-" => Some(Strand::Minus),
            _ => None,
        }
    };

    let xs_tag = Tag::new(b'X', b'S');
    let ts_tag = Tag::new(b't', b's');
    let xs_val = data.get(&xs_tag).and_then(parse_buf_strand);
    let ts_val = data.get(&ts_tag).and_then(parse_buf_strand);
    let xs_strand = resolve_xs_or_ts_strand(xs_val, ts_val, flags);

    let nm: Option<u16> = data
        .get(&Tag::EDIT_DISTANCE)
        .and_then(|v| match v {
            BufVal::Int8(n) => Some(i64::from(*n)),
            BufVal::UInt8(n) => Some(i64::from(*n)),
            BufVal::Int16(n) => Some(i64::from(*n)),
            BufVal::UInt16(n) => Some(i64::from(*n)),
            BufVal::Int32(n) => Some(i64::from(*n)),
            BufVal::UInt32(n) => Some(i64::from(*n)),
            _ => None,
        })
        .map(|n| n.clamp(0, u16::MAX as i64) as u16);
    let mismatches = nm.unwrap_or_else(|| parsed.x_mismatches.min(u16::MAX as u32) as u16);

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
        ..Default::default()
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
}
