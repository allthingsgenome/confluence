//! Deterministic binary codec + zstd compression for tile sketches.

use crate::types::{
    JunctionStats, NascentTileSketch, RawJunctionKey, RawOrient, SampleTileSketch, Strand,
    TileSketch, TileSnvJuncLink, TileSnvPairLink, TileSnvSite,
};
use anyhow::{bail, Context, Result};
use smallvec::SmallVec;
use std::io::{Read, Write};

const MAGIC: [u8; 4] = *b"CFLT";
const VERSION: u16 = 3;
const ZSTD_LEVEL: i32 = 1;

const TAG_SAMPLE_TILE: u8 = 1;
const TAG_NASCENT_TILE: u8 = 2;
const TAG_FULL_TILE: u8 = 3;

#[inline]
fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<()> {
    w.write_all(&[v])?;
    Ok(())
}

#[inline]
fn write_u16<W: Write>(w: &mut W, v: u16) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

#[inline]
fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

#[inline]
fn write_f32<W: Write>(w: &mut W, v: f32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

#[inline]
fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

#[inline]
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

#[inline]
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[inline]
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn encode_opt_strand(s: Option<Strand>) -> u8 {
    match s {
        None => 0,
        Some(Strand::Plus) => 1,
        Some(Strand::Minus) => 2,
        Some(Strand::Unstranded) => 3,
    }
}

fn decode_opt_strand(v: u8) -> Result<Option<Strand>> {
    match v {
        0 => Ok(None),
        1 => Ok(Some(Strand::Plus)),
        2 => Ok(Some(Strand::Minus)),
        3 => Ok(Some(Strand::Unstranded)),
        _ => bail!("invalid encoded Option<Strand> tag: {v}"),
    }
}

pub fn write_sample_tile_raw<W: Write>(w: &mut W, tile: &SampleTileSketch) -> Result<()> {
    for rle in &tile.cov_rle {
        write_u32(w, rle.len() as u32)?;
        for &(s, e, d) in rle {
            write_u32(w, s)?;
            write_u32(w, e)?;
            write_f32(w, d)?;
        }
    }

    write_u32(w, tile.starts_5p.len() as u32)?;
    for &(pos, orient, cnt) in &tile.starts_5p {
        write_u32(w, pos)?;
        write_u8(w, orient as u8)?;
        write_f32(w, cnt)?;
    }

    write_u32(w, tile.ends_3p.len() as u32)?;
    for &(pos, orient, cnt) in &tile.ends_3p {
        write_u32(w, pos)?;
        write_u8(w, orient as u8)?;
        write_f32(w, cnt)?;
    }

    write_u32(w, tile.junctions.len() as u32)?;
    for (key, stats) in &tile.junctions {
        write_u32(w, key.donor)?;
        write_u32(w, key.acceptor)?;
        write_u8(w, encode_opt_strand(key.xs_strand))?;

        write_f32(w, stats.unique_cnt)?;
        write_f32(w, stats.multi_wt)?;
        for &oc in &stats.orient_counts {
            write_f32(w, oc)?;
        }
        write_u16(w, stats.max_left_overhang)?;
        write_u16(w, stats.max_right_overhang)?;
        for &h in &stats.overhang_hist {
            write_u16(w, h)?;
        }
        write_f32(w, stats.mismatch_sum)?;
        write_u32(w, stats.read_count)?;
    }

    write_u32(w, tile.phased_subpaths.len() as u32)?;
    for (chain, cnt) in &tile.phased_subpaths {
        write_u16(w, chain.len() as u16)?;
        for &j_idx in chain {
            write_u32(w, j_idx)?;
        }
        write_u32(w, *cnt)?;
    }

    write_u32(w, tile.snv_sites.len() as u32)?;
    for s in &tile.snv_sites {
        write_u32(w, s.pos)?;
        write_u8(w, s.ref_base)?;
        write_u8(w, s.alt_base)?;
        write_u32(w, s.ref_cnt)?;
        write_u32(w, s.alt_cnt)?;
    }

    write_u32(w, tile.snv_junc_links.len() as u32)?;
    for l in &tile.snv_junc_links {
        write_u32(w, l.snv_pos)?;
        write_u32(w, l.junc_idx)?;
        write_u32(w, l.ref_cnt)?;
        write_u32(w, l.alt_cnt)?;
    }

    write_u32(w, tile.snv_pair_links.len() as u32)?;
    for p in &tile.snv_pair_links {
        write_u32(w, p.pos1)?;
        write_u32(w, p.pos2)?;
        write_u32(w, p.c00)?;
        write_u32(w, p.c01)?;
        write_u32(w, p.c10)?;
        write_u32(w, p.c11)?;
    }

    for rle in &tile.frag_span_rle {
        write_rle_vec(w, rle)?;
    }

    write_u32(w, tile.polya_clips_plus.len() as u32)?;
    for &(pos, orient, cnt) in &tile.polya_clips_plus {
        write_u32(w, pos)?;
        write_u8(w, orient as u8)?;
        write_f32(w, cnt)?;
    }
    write_u32(w, tile.polya_clips_minus.len() as u32)?;
    for &(pos, orient, cnt) in &tile.polya_clips_minus {
        write_u32(w, pos)?;
        write_u8(w, orient as u8)?;
        write_f32(w, cnt)?;
    }

    Ok(())
}

pub fn read_sample_tile_raw<R: Read>(r: &mut R) -> Result<SampleTileSketch> {
    let mut cov_rle: [Vec<(u32, u32, f32)>; 4] = Default::default();
    for slot in &mut cov_rle {
        let len = read_u32(r)? as usize;
        let mut vec = Vec::with_capacity(len);
        for _ in 0..len {
            let s = read_u32(r)?;
            let e = read_u32(r)?;
            let d = read_f32(r)?;
            vec.push((s, e, d));
        }
        *slot = vec;
    }

    let len_5p = read_u32(r)? as usize;
    let mut starts_5p = Vec::with_capacity(len_5p);
    for _ in 0..len_5p {
        let pos = read_u32(r)?;
        let orient_idx = read_u8(r)? as usize;
        let orient = RawOrient::from_index(orient_idx)
            .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
        let cnt = read_f32(r)?;
        starts_5p.push((pos, orient, cnt));
    }

    let len_3p = read_u32(r)? as usize;
    let mut ends_3p = Vec::with_capacity(len_3p);
    for _ in 0..len_3p {
        let pos = read_u32(r)?;
        let orient_idx = read_u8(r)? as usize;
        let orient = RawOrient::from_index(orient_idx)
            .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
        let cnt = read_f32(r)?;
        ends_3p.push((pos, orient, cnt));
    }

    let len_junc = read_u32(r)? as usize;
    let mut junctions = Vec::with_capacity(len_junc);
    for _ in 0..len_junc {
        let donor = read_u32(r)?;
        let acceptor = read_u32(r)?;
        let xs_strand = decode_opt_strand(read_u8(r)?)?;

        let unique_cnt = read_f32(r)?;
        let multi_wt = read_f32(r)?;
        let mut orient_counts = [0.0f32; 4];
        for oc in &mut orient_counts {
            *oc = read_f32(r)?;
        }
        let max_left_overhang = read_u16(r)?;
        let max_right_overhang = read_u16(r)?;
        let mut overhang_hist = [0u16; 8];
        for h in &mut overhang_hist {
            *h = read_u16(r)?;
        }
        let mismatch_sum = read_f32(r)?;
        let read_count = read_u32(r)?;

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

    let len_sub = read_u32(r)? as usize;
    let mut phased_subpaths = Vec::with_capacity(len_sub);
    for _ in 0..len_sub {
        let clen = read_u16(r)? as usize;
        let mut chain = SmallVec::with_capacity(clen);
        for _ in 0..clen {
            chain.push(read_u32(r)?);
        }
        let cnt = read_u32(r)?;
        phased_subpaths.push((chain, cnt));
    }

    let len_snv = read_u32(r)? as usize;
    let mut snv_sites = Vec::with_capacity(len_snv);
    for _ in 0..len_snv {
        snv_sites.push(TileSnvSite {
            pos: read_u32(r)?,
            ref_base: read_u8(r)?,
            alt_base: read_u8(r)?,
            ref_cnt: read_u32(r)?,
            alt_cnt: read_u32(r)?,
        });
    }

    let len_snv_junc = read_u32(r)? as usize;
    let mut snv_junc_links = Vec::with_capacity(len_snv_junc);
    for _ in 0..len_snv_junc {
        snv_junc_links.push(TileSnvJuncLink {
            snv_pos: read_u32(r)?,
            junc_idx: read_u32(r)?,
            ref_cnt: read_u32(r)?,
            alt_cnt: read_u32(r)?,
        });
    }

    let len_snv_pair = read_u32(r)? as usize;
    let mut snv_pair_links = Vec::with_capacity(len_snv_pair);
    for _ in 0..len_snv_pair {
        snv_pair_links.push(TileSnvPairLink {
            pos1: read_u32(r)?,
            pos2: read_u32(r)?,
            c00: read_u32(r)?,
            c01: read_u32(r)?,
            c10: read_u32(r)?,
            c11: read_u32(r)?,
        });
    }

    let mut frag_span_rle: [Vec<(u32, u32, f32)>; 4] = Default::default();
    for slot in &mut frag_span_rle {
        *slot = read_rle_vec(r)?;
    }

    let len_cp = read_u32(r)? as usize;
    let mut polya_clips_plus = Vec::with_capacity(len_cp);
    for _ in 0..len_cp {
        let pos = read_u32(r)?;
        let orient_idx = read_u8(r)? as usize;
        let orient = RawOrient::from_index(orient_idx)
            .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
        let cnt = read_f32(r)?;
        polya_clips_plus.push((pos, orient, cnt));
    }
    let len_cm = read_u32(r)? as usize;
    let mut polya_clips_minus = Vec::with_capacity(len_cm);
    for _ in 0..len_cm {
        let pos = read_u32(r)?;
        let orient_idx = read_u8(r)? as usize;
        let orient = RawOrient::from_index(orient_idx)
            .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
        let cnt = read_f32(r)?;
        polya_clips_minus.push((pos, orient, cnt));
    }

    Ok(SampleTileSketch {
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
    })
}

fn write_pos_val_vec<W: Write>(w: &mut W, vec: &[(u32, f32)]) -> Result<()> {
    write_u32(w, vec.len() as u32)?;
    for &(pos, val) in vec {
        write_u32(w, pos)?;
        write_f32(w, val)?;
    }
    Ok(())
}

fn read_pos_val_vec<R: Read>(r: &mut R) -> Result<Vec<(u32, f32)>> {
    let len = read_u32(r)? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let pos = read_u32(r)?;
        let val = read_f32(r)?;
        out.push((pos, val));
    }
    Ok(out)
}

fn write_rle_vec<W: Write>(w: &mut W, vec: &[(u32, u32, f32)]) -> Result<()> {
    write_u32(w, vec.len() as u32)?;
    for &(s, e, val) in vec {
        write_u32(w, s)?;
        write_u32(w, e)?;
        write_f32(w, val)?;
    }
    Ok(())
}

fn read_rle_vec<R: Read>(r: &mut R) -> Result<Vec<(u32, u32, f32)>> {
    let len = read_u32(r)? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let s = read_u32(r)?;
        let e = read_u32(r)?;
        let val = read_f32(r)?;
        out.push((s, e, val));
    }
    Ok(out)
}

pub fn write_nascent_tile_raw<W: Write>(w: &mut W, tile: &NascentTileSketch) -> Result<()> {
    write_pos_val_vec(w, &tile.plus_5p_1bp)?;
    write_pos_val_vec(w, &tile.minus_5p_1bp)?;
    write_pos_val_vec(w, &tile.plus_3p_1bp)?;
    write_pos_val_vec(w, &tile.minus_3p_1bp)?;
    write_pos_val_vec(w, &tile.plus_body_1bp)?;
    write_pos_val_vec(w, &tile.minus_body_1bp)?;
    write_rle_vec(w, &tile.plus_body_rle)?;
    write_rle_vec(w, &tile.minus_body_rle)?;

    write_pos_val_vec(w, &tile.plus_5p_10bp)?;
    write_pos_val_vec(w, &tile.minus_5p_10bp)?;
    write_pos_val_vec(w, &tile.plus_3p_10bp)?;
    write_pos_val_vec(w, &tile.minus_3p_10bp)?;
    write_pos_val_vec(w, &tile.plus_body_10bp)?;
    write_pos_val_vec(w, &tile.minus_body_10bp)?;
    Ok(())
}

pub fn read_nascent_tile_raw<R: Read>(r: &mut R) -> Result<NascentTileSketch> {
    Ok(NascentTileSketch {
        plus_5p_1bp: read_pos_val_vec(r)?,
        minus_5p_1bp: read_pos_val_vec(r)?,
        plus_3p_1bp: read_pos_val_vec(r)?,
        minus_3p_1bp: read_pos_val_vec(r)?,
        plus_body_1bp: read_pos_val_vec(r)?,
        minus_body_1bp: read_pos_val_vec(r)?,
        plus_body_rle: read_rle_vec(r)?,
        minus_body_rle: read_rle_vec(r)?,
        plus_5p_10bp: read_pos_val_vec(r)?,
        minus_5p_10bp: read_pos_val_vec(r)?,
        plus_3p_10bp: read_pos_val_vec(r)?,
        minus_3p_10bp: read_pos_val_vec(r)?,
        plus_body_10bp: read_pos_val_vec(r)?,
        minus_body_10bp: read_pos_val_vec(r)?,
    })
}

struct SliceCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF in tile sketch buffer"))?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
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
    fn read_u64(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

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
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_header(out: &mut Vec<u8>, tag: u8) {
    out.extend_from_slice(&MAGIC);
    push_u16(out, VERSION);
    push_u8(out, tag);
}

fn read_header_cursor(c: &mut SliceCursor<'_>, expected_tag: u8) -> Result<u16> {
    let magic = c.take(4)?;
    if magic != MAGIC {
        bail!("invalid tile sketch magic: {:?}", magic);
    }
    let version = c.read_u16()?;
    if version != 2 && version != VERSION {
        bail!("unsupported tile sketch version: {version}");
    }
    let tag = c.read_u8()?;
    if tag != expected_tag {
        bail!("unexpected tile sketch tag: got {tag}, expected {expected_tag}");
    }
    Ok(version)
}

fn write_sample_tile_vec(out: &mut Vec<u8>, tile: &SampleTileSketch) {
    for rle in &tile.cov_rle {
        push_u32(out, rle.len() as u32);
        for &(s, e, d) in rle {
            push_u32(out, s);
            push_u32(out, e);
            push_f32(out, d);
        }
    }

    push_u32(out, tile.starts_5p.len() as u32);
    for &(pos, orient, cnt) in &tile.starts_5p {
        push_u32(out, pos);
        push_u8(out, orient as u8);
        push_f32(out, cnt);
    }

    push_u32(out, tile.ends_3p.len() as u32);
    for &(pos, orient, cnt) in &tile.ends_3p {
        push_u32(out, pos);
        push_u8(out, orient as u8);
        push_f32(out, cnt);
    }

    push_u32(out, tile.junctions.len() as u32);
    for (key, stats) in &tile.junctions {
        push_u32(out, key.donor);
        push_u32(out, key.acceptor);
        push_u8(out, encode_opt_strand(key.xs_strand));

        push_f32(out, stats.unique_cnt);
        push_f32(out, stats.multi_wt);
        for &oc in &stats.orient_counts {
            push_f32(out, oc);
        }
        push_u16(out, stats.max_left_overhang);
        push_u16(out, stats.max_right_overhang);
        for &h in &stats.overhang_hist {
            push_u16(out, h);
        }
        push_f32(out, stats.mismatch_sum);
        push_u32(out, stats.read_count);
    }

    push_u32(out, tile.phased_subpaths.len() as u32);
    for (chain, cnt) in &tile.phased_subpaths {
        push_u16(out, chain.len() as u16);
        for &j_idx in chain {
            push_u32(out, j_idx);
        }
        push_u32(out, *cnt);
    }

    push_u32(out, tile.snv_sites.len() as u32);
    for s in &tile.snv_sites {
        push_u32(out, s.pos);
        push_u8(out, s.ref_base);
        push_u8(out, s.alt_base);
        push_u32(out, s.ref_cnt);
        push_u32(out, s.alt_cnt);
    }

    push_u32(out, tile.snv_junc_links.len() as u32);
    for l in &tile.snv_junc_links {
        push_u32(out, l.snv_pos);
        push_u32(out, l.junc_idx);
        push_u32(out, l.ref_cnt);
        push_u32(out, l.alt_cnt);
    }

    push_u32(out, tile.snv_pair_links.len() as u32);
    for p in &tile.snv_pair_links {
        push_u32(out, p.pos1);
        push_u32(out, p.pos2);
        push_u32(out, p.c00);
        push_u32(out, p.c01);
        push_u32(out, p.c10);
        push_u32(out, p.c11);
    }

    for rle in &tile.frag_span_rle {
        push_rle_vec(out, rle);
    }

    push_u32(out, tile.polya_clips_plus.len() as u32);
    for &(pos, orient, cnt) in &tile.polya_clips_plus {
        push_u32(out, pos);
        push_u8(out, orient as u8);
        push_f32(out, cnt);
    }
    push_u32(out, tile.polya_clips_minus.len() as u32);
    for &(pos, orient, cnt) in &tile.polya_clips_minus {
        push_u32(out, pos);
        push_u8(out, orient as u8);
        push_f32(out, cnt);
    }
}

fn read_sample_tile_cursor(c: &mut SliceCursor<'_>, version: u16) -> Result<SampleTileSketch> {
    let mut cov_rle: [Vec<(u32, u32, f32)>; 4] = Default::default();
    for slot in &mut cov_rle {
        let len = c.read_u32()? as usize;
        let mut vec = Vec::with_capacity(len);
        for _ in 0..len {
            let s = c.read_u32()?;
            let e = c.read_u32()?;
            let d = c.read_f32()?;
            vec.push((s, e, d));
        }
        *slot = vec;
    }

    let len_5p = c.read_u32()? as usize;
    let mut starts_5p = Vec::with_capacity(len_5p);
    for _ in 0..len_5p {
        let pos = c.read_u32()?;
        let orient_idx = c.read_u8()? as usize;
        let orient = RawOrient::from_index(orient_idx)
            .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
        let cnt = c.read_f32()?;
        starts_5p.push((pos, orient, cnt));
    }

    let len_3p = c.read_u32()? as usize;
    let mut ends_3p = Vec::with_capacity(len_3p);
    for _ in 0..len_3p {
        let pos = c.read_u32()?;
        let orient_idx = c.read_u8()? as usize;
        let orient = RawOrient::from_index(orient_idx)
            .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
        let cnt = c.read_f32()?;
        ends_3p.push((pos, orient, cnt));
    }

    let len_junc = c.read_u32()? as usize;
    let mut junctions = Vec::with_capacity(len_junc);
    for _ in 0..len_junc {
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

    let len_sub = c.read_u32()? as usize;
    let mut phased_subpaths = Vec::with_capacity(len_sub);
    for _ in 0..len_sub {
        let clen = c.read_u16()? as usize;
        let mut chain = SmallVec::with_capacity(clen);
        for _ in 0..clen {
            chain.push(c.read_u32()?);
        }
        let cnt = c.read_u32()?;
        phased_subpaths.push((chain, cnt));
    }

    let mut snv_sites = Vec::new();
    let mut snv_junc_links = Vec::new();
    let mut snv_pair_links = Vec::new();
    let mut frag_span_rle: [Vec<(u32, u32, f32)>; 4] = Default::default();
    let mut polya_clips_plus = Vec::new();
    let mut polya_clips_minus = Vec::new();
    if version >= 3 {
        let len_snv = c.read_u32()? as usize;
        snv_sites.reserve(len_snv);
        for _ in 0..len_snv {
            snv_sites.push(TileSnvSite {
                pos: c.read_u32()?,
                ref_base: c.read_u8()?,
                alt_base: c.read_u8()?,
                ref_cnt: c.read_u32()?,
                alt_cnt: c.read_u32()?,
            });
        }

        let len_snv_junc = c.read_u32()? as usize;
        snv_junc_links.reserve(len_snv_junc);
        for _ in 0..len_snv_junc {
            snv_junc_links.push(TileSnvJuncLink {
                snv_pos: c.read_u32()?,
                junc_idx: c.read_u32()?,
                ref_cnt: c.read_u32()?,
                alt_cnt: c.read_u32()?,
            });
        }

        let len_snv_pair = c.read_u32()? as usize;
        snv_pair_links.reserve(len_snv_pair);
        for _ in 0..len_snv_pair {
            snv_pair_links.push(TileSnvPairLink {
                pos1: c.read_u32()?,
                pos2: c.read_u32()?,
                c00: c.read_u32()?,
                c01: c.read_u32()?,
                c10: c.read_u32()?,
                c11: c.read_u32()?,
            });
        }

        for slot in &mut frag_span_rle {
            *slot = read_rle_cursor(c)?;
        }
        let len_cp = c.read_u32()? as usize;
        polya_clips_plus.reserve(len_cp);
        for _ in 0..len_cp {
            let pos = c.read_u32()?;
            let orient_idx = c.read_u8()? as usize;
            let orient = RawOrient::from_index(orient_idx)
                .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
            let cnt = c.read_f32()?;
            polya_clips_plus.push((pos, orient, cnt));
        }
        let len_cm = c.read_u32()? as usize;
        polya_clips_minus.reserve(len_cm);
        for _ in 0..len_cm {
            let pos = c.read_u32()?;
            let orient_idx = c.read_u8()? as usize;
            let orient = RawOrient::from_index(orient_idx)
                .with_context(|| format!("invalid RawOrient index {orient_idx}"))?;
            let cnt = c.read_f32()?;
            polya_clips_minus.push((pos, orient, cnt));
        }
    }

    Ok(SampleTileSketch {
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
    })
}

fn push_pos_val_vec(out: &mut Vec<u8>, vec: &[(u32, f32)]) {
    push_u32(out, vec.len() as u32);
    for &(pos, val) in vec {
        push_u32(out, pos);
        push_f32(out, val);
    }
}

fn read_pos_val_cursor(c: &mut SliceCursor<'_>) -> Result<Vec<(u32, f32)>> {
    let len = c.read_u32()? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let pos = c.read_u32()?;
        let val = c.read_f32()?;
        out.push((pos, val));
    }
    Ok(out)
}

fn push_rle_vec(out: &mut Vec<u8>, vec: &[(u32, u32, f32)]) {
    push_u32(out, vec.len() as u32);
    for &(s, e, val) in vec {
        push_u32(out, s);
        push_u32(out, e);
        push_f32(out, val);
    }
}

fn read_rle_cursor(c: &mut SliceCursor<'_>) -> Result<Vec<(u32, u32, f32)>> {
    let len = c.read_u32()? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let s = c.read_u32()?;
        let e = c.read_u32()?;
        let val = c.read_f32()?;
        out.push((s, e, val));
    }
    Ok(out)
}

fn write_nascent_tile_vec(out: &mut Vec<u8>, tile: &NascentTileSketch) {
    push_pos_val_vec(out, &tile.plus_5p_1bp);
    push_pos_val_vec(out, &tile.minus_5p_1bp);
    push_pos_val_vec(out, &tile.plus_3p_1bp);
    push_pos_val_vec(out, &tile.minus_3p_1bp);
    push_pos_val_vec(out, &tile.plus_body_1bp);
    push_pos_val_vec(out, &tile.minus_body_1bp);
    push_rle_vec(out, &tile.plus_body_rle);
    push_rle_vec(out, &tile.minus_body_rle);

    push_pos_val_vec(out, &tile.plus_5p_10bp);
    push_pos_val_vec(out, &tile.minus_5p_10bp);
    push_pos_val_vec(out, &tile.plus_3p_10bp);
    push_pos_val_vec(out, &tile.minus_3p_10bp);
    push_pos_val_vec(out, &tile.plus_body_10bp);
    push_pos_val_vec(out, &tile.minus_body_10bp);
}

fn read_nascent_tile_cursor(c: &mut SliceCursor<'_>) -> Result<NascentTileSketch> {
    Ok(NascentTileSketch {
        plus_5p_1bp: read_pos_val_cursor(c)?,
        minus_5p_1bp: read_pos_val_cursor(c)?,
        plus_3p_1bp: read_pos_val_cursor(c)?,
        minus_3p_1bp: read_pos_val_cursor(c)?,
        plus_body_1bp: read_pos_val_cursor(c)?,
        minus_body_1bp: read_pos_val_cursor(c)?,
        plus_body_rle: read_rle_cursor(c)?,
        minus_body_rle: read_rle_cursor(c)?,
        plus_5p_10bp: read_pos_val_cursor(c)?,
        minus_5p_10bp: read_pos_val_cursor(c)?,
        plus_3p_10bp: read_pos_val_cursor(c)?,
        minus_3p_10bp: read_pos_val_cursor(c)?,
        plus_body_10bp: read_pos_val_cursor(c)?,
        minus_body_10bp: read_pos_val_cursor(c)?,
    })
}

pub fn encode_sample_tile_zst_vec(tile: &SampleTileSketch) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(estimate_sample_tile_bytes(tile) + 64);
    push_header(&mut raw, TAG_SAMPLE_TILE);
    write_sample_tile_vec(&mut raw, tile);
    Ok(zstd::bulk::compress(&raw, ZSTD_LEVEL)?)
}

pub fn encode_sample_tile_zst<W: Write>(mut w: W, tile: &SampleTileSketch) -> Result<()> {
    let compressed = encode_sample_tile_zst_vec(tile)?;
    w.write_all(&compressed)?;
    Ok(())
}

pub fn decode_sample_tile_zst_slice(compressed: &[u8]) -> Result<SampleTileSketch> {
    let raw = zstd::stream::decode_all(compressed)?;
    let mut c = SliceCursor::new(&raw);
    let ver = read_header_cursor(&mut c, TAG_SAMPLE_TILE)?;
    read_sample_tile_cursor(&mut c, ver)
}

pub fn decode_sample_tile_zst<R: Read>(r: R) -> Result<SampleTileSketch> {
    let raw = zstd::stream::decode_all(r)?;
    let mut c = SliceCursor::new(&raw);
    let ver = read_header_cursor(&mut c, TAG_SAMPLE_TILE)?;
    read_sample_tile_cursor(&mut c, ver)
}

pub fn encode_nascent_tile_zst_vec(tile: &NascentTileSketch) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(estimate_nascent_tile_bytes(tile) + 64);
    push_header(&mut raw, TAG_NASCENT_TILE);
    write_nascent_tile_vec(&mut raw, tile);
    Ok(zstd::bulk::compress(&raw, ZSTD_LEVEL)?)
}

pub fn encode_nascent_tile_zst<W: Write>(mut w: W, tile: &NascentTileSketch) -> Result<()> {
    let compressed = encode_nascent_tile_zst_vec(tile)?;
    w.write_all(&compressed)?;
    Ok(())
}

pub fn decode_nascent_tile_zst_slice(compressed: &[u8]) -> Result<NascentTileSketch> {
    let raw = zstd::stream::decode_all(compressed)?;
    let mut c = SliceCursor::new(&raw);
    read_header_cursor(&mut c, TAG_NASCENT_TILE)?;
    read_nascent_tile_cursor(&mut c)
}

pub fn decode_nascent_tile_zst<R: Read>(r: R) -> Result<NascentTileSketch> {
    let raw = zstd::stream::decode_all(r)?;
    let mut c = SliceCursor::new(&raw);
    read_header_cursor(&mut c, TAG_NASCENT_TILE)?;
    read_nascent_tile_cursor(&mut c)
}

pub fn encode_tile_sketch_zst<W: Write>(mut w: W, tile: &TileSketch) -> Result<()> {
    let mut cap = 64usize;
    for s in &tile.rna_samples {
        cap += estimate_sample_tile_bytes(s);
    }
    for n in &tile.nascent_samples {
        cap += estimate_nascent_tile_bytes(n);
    }
    let mut raw = Vec::with_capacity(cap);
    push_header(&mut raw, TAG_FULL_TILE);
    push_u64(&mut raw, tile.chrom_id as u64);
    push_u32(&mut raw, tile.tile_idx);
    push_u32(&mut raw, tile.start);
    push_u32(&mut raw, tile.end);
    push_u32(&mut raw, tile.rna_samples.len() as u32);
    for s in &tile.rna_samples {
        write_sample_tile_vec(&mut raw, s);
    }
    push_u32(&mut raw, tile.nascent_samples.len() as u32);
    for n in &tile.nascent_samples {
        write_nascent_tile_vec(&mut raw, n);
    }
    zstd::stream::copy_encode(&raw[..], &mut w, ZSTD_LEVEL)?;
    Ok(())
}

pub fn decode_tile_sketch_zst<R: Read>(r: R) -> Result<TileSketch> {
    let raw = zstd::stream::decode_all(r)?;
    let mut c = SliceCursor::new(&raw);
    let ver = read_header_cursor(&mut c, TAG_FULL_TILE)?;
    let chrom_id = c.read_u64()? as usize;
    let tile_idx = c.read_u32()?;
    let start = c.read_u32()?;
    let end = c.read_u32()?;

    let num_rna = c.read_u32()? as usize;
    let mut rna_samples = Vec::with_capacity(num_rna);
    for _ in 0..num_rna {
        rna_samples.push(read_sample_tile_cursor(&mut c, ver)?);
    }

    let num_nasc = c.read_u32()? as usize;
    let mut nascent_samples = Vec::with_capacity(num_nasc);
    for _ in 0..num_nasc {
        nascent_samples.push(read_nascent_tile_cursor(&mut c)?);
    }

    Ok(TileSketch {
        chrom_id,
        tile_idx,
        start,
        end,
        rna_samples,
        nascent_samples,
        ..Default::default()
    })
}

/// Estimates the heap footprint in bytes of a `SampleTileSketch`.
pub fn estimate_sample_tile_bytes(tile: &SampleTileSketch) -> usize {
    let mut bytes = std::mem::size_of::<SampleTileSketch>();
    for rle in &tile.cov_rle {
        bytes += rle.capacity() * std::mem::size_of::<(u32, u32, f32)>();
    }
    for rle in &tile.frag_span_rle {
        bytes += rle.capacity() * std::mem::size_of::<(u32, u32, f32)>();
    }
    bytes += tile.polya_clips_plus.capacity() * std::mem::size_of::<(u32, RawOrient, f32)>();
    bytes += tile.polya_clips_minus.capacity() * std::mem::size_of::<(u32, RawOrient, f32)>();
    bytes += tile.starts_5p.capacity() * std::mem::size_of::<(u32, RawOrient, f32)>();
    bytes += tile.ends_3p.capacity() * std::mem::size_of::<(u32, RawOrient, f32)>();
    bytes += tile.junctions.capacity() * std::mem::size_of::<(RawJunctionKey, JunctionStats)>();
    bytes += tile.phased_subpaths.capacity() * std::mem::size_of::<(SmallVec<[u32; 4]>, u32)>();
    for (chain, _) in &tile.phased_subpaths {
        if chain.spilled() {
            bytes += chain.capacity() * std::mem::size_of::<u32>();
        }
    }
    bytes += tile.snv_sites.capacity() * std::mem::size_of::<TileSnvSite>();
    bytes += tile.snv_junc_links.capacity() * std::mem::size_of::<TileSnvJuncLink>();
    bytes += tile.snv_pair_links.capacity() * std::mem::size_of::<TileSnvPairLink>();
    bytes
}

/// Estimates the heap footprint in bytes of a `NascentTileSketch`.
pub fn estimate_nascent_tile_bytes(tile: &NascentTileSketch) -> usize {
    let elem = std::mem::size_of::<(u32, f32)>();
    std::mem::size_of::<NascentTileSketch>()
        + (tile.plus_body_rle.capacity() + tile.minus_body_rle.capacity())
            * std::mem::size_of::<(u32, u32, f32)>()
        + (tile.plus_5p_1bp.capacity()
            + tile.minus_5p_1bp.capacity()
            + tile.plus_3p_1bp.capacity()
            + tile.minus_3p_1bp.capacity()
            + tile.plus_body_1bp.capacity()
            + tile.minus_body_1bp.capacity()
            + tile.plus_5p_10bp.capacity()
            + tile.minus_5p_10bp.capacity()
            + tile.plus_3p_10bp.capacity()
            + tile.minus_3p_10bp.capacity()
            + tile.plus_body_10bp.capacity()
            + tile.minus_body_10bp.capacity())
            * elem
}
