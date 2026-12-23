#![allow(dead_code)]

use flate2::write::GzEncoder;
use flate2::Compression;
use noodles::bam;
use noodles::core::Position;
use noodles::cram;
use noodles::fasta;
use noodles::sam;
use noodles::sam::alignment::io::Write as AlignmentWrite;
use noodles::sam::alignment::record::cigar::Op;
use noodles::sam::alignment::record::data::field::Tag;
use noodles::sam::alignment::record::{Flags, MappingQuality};
use noodles::sam::alignment::record_buf::{Cigar, Data, QualityScores, RecordBuf, Sequence};
use noodles::sam::header::record::value::map::{Header as SamHeaderRecord, Map, ReferenceSequence};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::Path;

use confluence::types::{AlignedRead, RawOrient, Strand};
use smallvec::smallvec;

#[derive(Clone, Debug)]
pub struct SamRecSpec {
    pub name: String,
    pub flags: Flags,
    pub ref_id: Option<usize>,
    pub pos_1based: Option<usize>,
    pub mapq: Option<u8>,
    pub cigar: Vec<Op>,
    pub mate_ref_id: Option<usize>,
    pub mate_pos_1based: Option<usize>,
    pub tlen: i32,
    pub seq: Option<Vec<u8>>,
    pub nh: Option<u16>,
    pub xs: Option<char>,
    pub ts: Option<char>,
    pub nm: Option<u16>,
}

impl Default for SamRecSpec {
    fn default() -> Self {
        Self {
            name: "read".to_string(),
            flags: Flags::empty(),
            ref_id: Some(0),
            pos_1based: Some(1),
            mapq: Some(60),
            cigar: Vec::new(),
            mate_ref_id: None,
            mate_pos_1based: None,
            tlen: 0,
            seq: None,
            nh: None,
            xs: None,
            ts: None,
            nm: None,
        }
    }
}

pub fn build_sam_header(contigs: &[(&str, usize)], sort_order: Option<&str>) -> sam::Header {
    let mut builder = sam::Header::builder();
    if let Some(so) = sort_order {
        let mut hd = Map::<SamHeaderRecord>::default();
        hd.other_fields_mut().insert(
            sam::header::record::value::map::header::tag::SORT_ORDER,
            so.into(),
        );
        builder = builder.set_header(hd);
    }
    for &(name, len) in contigs {
        let nz = NonZeroUsize::new(len.max(1)).unwrap();
        builder = builder.add_reference_sequence(name, Map::<ReferenceSequence>::new(nz));
    }
    builder.build()
}

pub fn spec_to_record_buf(spec: &SamRecSpec) -> RecordBuf {
    let mut b = RecordBuf::builder()
        .set_name(spec.name.as_str())
        .set_flags(spec.flags)
        .set_cigar(Cigar::from(spec.cigar.clone()))
        .set_template_length(spec.tlen);

    if let Some(rid) = spec.ref_id {
        b = b.set_reference_sequence_id(rid);
    }
    if let Some(pos) = spec.pos_1based {
        b = b.set_alignment_start(Position::try_from(pos).unwrap());
    }
    if let Some(mq) = spec.mapq {
        if let Some(m) = MappingQuality::new(mq) {
            b = b.set_mapping_quality(m);
        }
    }
    if let Some(mrid) = spec.mate_ref_id {
        b = b.set_mate_reference_sequence_id(mrid);
    }
    if let Some(mpos) = spec.mate_pos_1based {
        b = b.set_mate_alignment_start(Position::try_from(mpos).unwrap());
    }
    if let Some(seq) = &spec.seq {
        let q = vec![30_u8; seq.len()];
        b = b.set_sequence(Sequence::from(seq.clone()));
        b = b.set_quality_scores(QualityScores::from(q));
    }

    let mut data = Data::default();
    if let Some(nh) = spec.nh {
        data.insert(
            Tag::ALIGNMENT_HIT_COUNT,
            sam::alignment::record_buf::data::field::Value::from(nh),
        );
    }
    if let Some(xs) = spec.xs {
        data.insert(
            Tag::new(b'X', b'S'),
            sam::alignment::record_buf::data::field::Value::Character(xs as u8),
        );
    }
    if let Some(ts) = spec.ts {
        data.insert(
            Tag::new(b't', b's'),
            sam::alignment::record_buf::data::field::Value::Character(ts as u8),
        );
    }
    if let Some(nm) = spec.nm {
        data.insert(
            Tag::EDIT_DISTANCE,
            sam::alignment::record_buf::data::field::Value::from(nm),
        );
    }
    b = b.set_data(data);
    b.build()
}

pub fn write_bam(
    path: &Path,
    contigs: &[(&str, usize)],
    sort_order: Option<&str>,
    records: &[SamRecSpec],
) {
    let header = build_sam_header(contigs, sort_order);
    let file = File::create(path).expect("create bam");
    let mut writer = bam::io::Writer::new(file);
    writer.write_header(&header).expect("write bam header");
    for spec in records {
        let rec = spec_to_record_buf(spec);
        writer
            .write_alignment_record(&header, &rec)
            .expect("write bam record");
    }
    writer.try_finish().expect("finish bam");
}

pub fn write_fasta_with_fai(fa_path: &Path, contigs: &[(&str, &str)]) {
    let mut fa_file = File::create(fa_path).expect("create fasta");
    let fai_path = format!("{}.fai", fa_path.display());
    let mut fai_file = File::create(&fai_path).expect("create fai");

    let mut offset: u64 = 0;
    for &(name, seq) in contigs {
        writeln!(fa_file, ">{}", name).unwrap();
        offset += (name.len() + 2) as u64;
        writeln!(fa_file, "{}", seq).unwrap();
        let line_len = seq.len();
        writeln!(
            fai_file,
            "{}\t{}\t{}\t{}\t{}",
            name,
            line_len,
            offset,
            line_len,
            line_len + 1
        )
        .unwrap();
        offset += (line_len + 1) as u64;
    }
}

pub fn write_cram(
    cram_path: &Path,
    fa_path: &Path,
    contigs: &[(&str, usize)],
    sort_order: Option<&str>,
    records: &[SamRecSpec],
) {
    let fai_path = format!("{}.fai", fa_path.display());
    let index = fasta::fai::fs::read(&fai_path).expect("read fai");
    let indexed_reader = fasta::io::indexed_reader::Builder::default()
        .set_index(index)
        .build_from_path(fa_path)
        .expect("open indexed fasta");
    let repo = fasta::Repository::new(fasta::repository::adapters::IndexedReader::new(
        indexed_reader,
    ));

    let header = build_sam_header(contigs, sort_order);
    let file = File::create(cram_path).expect("create cram");
    let mut writer = cram::io::writer::Builder::default()
        .set_reference_sequence_repository(repo)
        .build_from_writer(file);
    writer.write_header(&header).expect("write cram header");
    for spec in records {
        let rec = spec_to_record_buf(spec);
        writer
            .write_alignment_record(&header, &rec)
            .expect("write cram record");
    }
    writer.try_finish(&header).expect("finish cram");
}

pub fn write_bedgraph(path: &Path, lines: &[(&str, u32, u32, f32)], gzip: bool) {
    let file = File::create(path).expect("create bedgraph");
    if gzip {
        let mut gz = GzEncoder::new(file, Compression::default());
        writeln!(gz, "track type=bedGraph").unwrap();
        for &(c, s, e, v) in lines {
            writeln!(gz, "{}\t{}\t{}\t{}", c, s, e, v).unwrap();
        }
        gz.finish().unwrap();
    } else {
        let mut w = BufWriter::new(file);
        writeln!(w, "# comment header").unwrap();
        for &(c, s, e, v) in lines {
            writeln!(w, "{}\t{}\t{}\t{}", c, s, e, v).unwrap();
        }
        w.flush().unwrap();
    }
}

/// Write a minimal valid uncompressed BigWig file readable by `bigtools::BigWigRead`.
pub fn write_minimal_bigwig(
    path: &Path,
    contigs: &[(&str, u32)],
    intervals: &[(&str, u32, u32, f32)],
) {
    const BIGWIG_MAGIC: u32 = 0x888FFC26;
    const CHROM_TREE_MAGIC: u32 = 0x78CA8C91;
    const CIR_TREE_MAGIC: u32 = 0x2468ACE0;

    let mut chrom_name_to_id: BTreeMap<&str, u32> = BTreeMap::new();
    let mut sorted_contigs: Vec<(&str, u32)> = contigs.to_vec();
    sorted_contigs.sort_by(|a, b| a.0.cmp(b.0));
    for (id, &(name, _)) in sorted_contigs.iter().enumerate() {
        chrom_name_to_id.insert(name, id as u32);
    }

    // Group intervals by chrom_id (one bedGraph section per chromosome that has intervals)
    let mut by_chrom: BTreeMap<u32, Vec<(u32, u32, f32)>> = BTreeMap::new();
    let mut bases_covered: u64 = 0;
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;

    for &(cname, s, e, v) in intervals {
        let cid = chrom_name_to_id[cname];
        by_chrom.entry(cid).or_default().push((s, e, v));
        let len = (e - s) as u64;
        bases_covered += len;
        let vf = v as f64;
        min_val = min_val.min(vf);
        max_val = max_val.max(vf);
        sum += vf * (len as f64);
        sum_sq += vf * vf * (len as f64);
    }
    if bases_covered == 0 {
        min_val = 0.0;
        max_val = 0.0;
    }
    for vals in by_chrom.values_mut() {
        vals.sort_unstable_by_key(|x| (x.0, x.1));
    }

    // 64-byte header + 10 * 24-byte zoom slots (0 zooms used)
    let mut buf: Vec<u8> = vec![0; 64 + 10 * 24];
    let total_summary_offset = buf.len() as u64;
    buf.extend_from_slice(&bases_covered.to_le_bytes());
    buf.extend_from_slice(&min_val.to_le_bytes());
    buf.extend_from_slice(&max_val.to_le_bytes());
    buf.extend_from_slice(&sum.to_le_bytes());
    buf.extend_from_slice(&sum_sq.to_le_bytes());

    // Chrom B+ tree
    let chrom_tree_offset = buf.len() as u64;
    let key_size = sorted_contigs
        .iter()
        .map(|(n, _)| n.len() as u32)
        .max()
        .unwrap_or(1)
        .max(1);
    let item_count = sorted_contigs.len() as u64;
    let block_size = sorted_contigs.len().max(256) as u32;
    buf.extend_from_slice(&CHROM_TREE_MAGIC.to_le_bytes());
    buf.extend_from_slice(&block_size.to_le_bytes());
    buf.extend_from_slice(&key_size.to_le_bytes());
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&item_count.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    // Leaf node
    buf.push(1);
    buf.push(0);
    buf.extend_from_slice(&(sorted_contigs.len() as u16).to_le_bytes());
    for (id, &(name, len)) in sorted_contigs.iter().enumerate() {
        let mut key = vec![0_u8; key_size as usize];
        key[..name.len()].copy_from_slice(name.as_bytes());
        buf.extend_from_slice(&key);
        buf.extend_from_slice(&(id as u32).to_le_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
    }

    // Data sections
    let full_data_offset = buf.len() as u64;
    let section_count = by_chrom.len() as u64;
    buf.extend_from_slice(&section_count.to_le_bytes());

    struct SecMeta {
        chrom: u32,
        start: u32,
        end: u32,
        offset: u64,
        size: u64,
    }
    let mut sec_metas: Vec<SecMeta> = Vec::new();
    for (cid, vals) in &by_chrom {
        let sec_offset = buf.len() as u64;
        let sec_start = vals.first().unwrap().0;
        let sec_end = vals.last().unwrap().1;
        // 24-byte BigWig section header: chromId, chromStart, chromEnd, itemStep, itemSpan, type(1=bedGraph), reserved, itemCount
        buf.extend_from_slice(&cid.to_le_bytes());
        buf.extend_from_slice(&sec_start.to_le_bytes());
        buf.extend_from_slice(&sec_end.to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes());
        buf.push(1); // bedGraph
        buf.push(0);
        buf.extend_from_slice(&(vals.len() as u16).to_le_bytes());
        for &(s, e, v) in vals {
            buf.extend_from_slice(&s.to_le_bytes());
            buf.extend_from_slice(&e.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let sec_size = (buf.len() as u64) - sec_offset;
        sec_metas.push(SecMeta {
            chrom: *cid,
            start: sec_start,
            end: sec_end,
            offset: sec_offset,
            size: sec_size,
        });
    }

    // R-tree index
    let full_index_offset = buf.len() as u64;
    let rtree_block_size = sec_metas.len().max(256) as u32;
    let (sc, sb, ec, eb) = if let (Some(f), Some(l)) = (sec_metas.first(), sec_metas.last()) {
        (f.chrom, f.start, l.chrom, l.end)
    } else {
        (0, 0, 0, 0)
    };
    buf.extend_from_slice(&CIR_TREE_MAGIC.to_le_bytes());
    buf.extend_from_slice(&rtree_block_size.to_le_bytes());
    buf.extend_from_slice(&section_count.to_le_bytes());
    buf.extend_from_slice(&sc.to_le_bytes());
    buf.extend_from_slice(&sb.to_le_bytes());
    buf.extend_from_slice(&ec.to_le_bytes());
    buf.extend_from_slice(&eb.to_le_bytes());
    buf.extend_from_slice(&full_index_offset.to_le_bytes());
    buf.extend_from_slice(&1024_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    // Leaf node
    buf.push(1);
    buf.push(0);
    buf.extend_from_slice(&(sec_metas.len() as u16).to_le_bytes());
    for sm in &sec_metas {
        buf.extend_from_slice(&sm.chrom.to_le_bytes());
        buf.extend_from_slice(&sm.start.to_le_bytes());
        buf.extend_from_slice(&sm.chrom.to_le_bytes());
        buf.extend_from_slice(&sm.end.to_le_bytes());
        buf.extend_from_slice(&sm.offset.to_le_bytes());
        buf.extend_from_slice(&sm.size.to_le_bytes());
    }
    // EOF magic
    buf.extend_from_slice(&BIGWIG_MAGIC.to_le_bytes());

    // Patch 64-byte header
    buf[0..4].copy_from_slice(&BIGWIG_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&4_u16.to_le_bytes()); // version 4
    buf[6..8].copy_from_slice(&0_u16.to_le_bytes()); // zoomLevels
    buf[8..16].copy_from_slice(&chrom_tree_offset.to_le_bytes());
    buf[16..24].copy_from_slice(&full_data_offset.to_le_bytes());
    buf[24..32].copy_from_slice(&full_index_offset.to_le_bytes());
    buf[44..52].copy_from_slice(&total_summary_offset.to_le_bytes());

    std::fs::write(path, &buf).expect("write bigwig");
}

pub fn make_aligned_read(
    chrom_id: usize,
    start: u32,
    blocks: &[(u32, u32)],
    raw_orient: RawOrient,
    xs_strand: Option<Strand>,
) -> AlignedRead {
    let mut introns = smallvec![];
    let mut left_overhangs = smallvec![];
    let mut right_overhangs = smallvec![];
    for w in blocks.windows(2) {
        if w[1].0 > w[0].1 {
            introns.push((w[0].1, w[1].0));
            left_overhangs.push((w[0].1 - w[0].0) as u16);
            right_overhangs.push((w[1].1 - w[1].0) as u16);
        }
    }
    let end = blocks.last().map(|b| b.1).unwrap_or(start);
    AlignedRead {
        chrom_id,
        start,
        end,
        blocks: blocks.iter().copied().collect(),
        introns,
        left_overhangs,
        right_overhangs,
        raw_orient,
        is_paired: false,
        is_proper_pair: false,
        mate_chrom_id: None,
        mate_start: None,
        tlen: 0,
        mapq: 60,
        nh: 1,
        is_secondary: false,
        xs_strand,
        mismatches: 0,
        ..Default::default()
    }
}
