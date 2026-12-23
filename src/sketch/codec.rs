//! Deterministic binary codec + zstd compression for tile sketches.

use crate::types::{
    JunctionStats, NascentTileSketch, RawJunctionKey, RawOrient, SampleTileSketch, Strand,
    TileSketch,
};
use anyhow::{bail, Context, Result};
use smallvec::SmallVec;
use std::io::{Read, Write};

const MAGIC: [u8; 4] = *b"CFLT";
const VERSION: u16 = 1;
const ZSTD_LEVEL: i32 = 3;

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
fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<()> {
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
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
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

fn write_header<W: Write>(w: &mut W, tag: u8) -> Result<()> {
    w.write_all(&MAGIC)?;
    write_u16(w, VERSION)?;
    write_u8(w, tag)?;
    Ok(())
}

fn read_header<R: Read>(r: &mut R, expected_tag: u8) -> Result<()> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != MAGIC {
        bail!("invalid tile sketch magic: {:?}", magic);
    }
    let version = read_u16(r)?;
    if version != VERSION {
        bail!("unsupported tile sketch version: {version}");
    }
    let tag = read_u8(r)?;
    if tag != expected_tag {
        bail!("unexpected tile sketch tag: got {tag}, expected {expected_tag}");
    }
    Ok(())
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

    Ok(SampleTileSketch {
        cov_rle,
        starts_5p,
        ends_3p,
        junctions,
        phased_subpaths,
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

pub fn write_nascent_tile_raw<W: Write>(w: &mut W, tile: &NascentTileSketch) -> Result<()> {
    write_pos_val_vec(w, &tile.plus_5p_1bp)?;
    write_pos_val_vec(w, &tile.minus_5p_1bp)?;
    write_pos_val_vec(w, &tile.plus_3p_1bp)?;
    write_pos_val_vec(w, &tile.minus_3p_1bp)?;
    write_pos_val_vec(w, &tile.plus_body_1bp)?;
    write_pos_val_vec(w, &tile.minus_body_1bp)?;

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
        plus_5p_10bp: read_pos_val_vec(r)?,
        minus_5p_10bp: read_pos_val_vec(r)?,
        plus_3p_10bp: read_pos_val_vec(r)?,
        minus_3p_10bp: read_pos_val_vec(r)?,
        plus_body_10bp: read_pos_val_vec(r)?,
        minus_body_10bp: read_pos_val_vec(r)?,
    })
}

pub fn encode_sample_tile_zst<W: Write>(w: W, tile: &SampleTileSketch) -> Result<()> {
    let mut encoder = zstd::stream::Encoder::new(w, ZSTD_LEVEL)?;
    write_header(&mut encoder, TAG_SAMPLE_TILE)?;
    write_sample_tile_raw(&mut encoder, tile)?;
    encoder.finish()?;
    Ok(())
}

pub fn decode_sample_tile_zst<R: Read>(r: R) -> Result<SampleTileSketch> {
    let mut decoder = zstd::stream::Decoder::new(r)?;
    read_header(&mut decoder, TAG_SAMPLE_TILE)?;
    read_sample_tile_raw(&mut decoder)
}

pub fn encode_nascent_tile_zst<W: Write>(w: W, tile: &NascentTileSketch) -> Result<()> {
    let mut encoder = zstd::stream::Encoder::new(w, ZSTD_LEVEL)?;
    write_header(&mut encoder, TAG_NASCENT_TILE)?;
    write_nascent_tile_raw(&mut encoder, tile)?;
    encoder.finish()?;
    Ok(())
}

pub fn decode_nascent_tile_zst<R: Read>(r: R) -> Result<NascentTileSketch> {
    let mut decoder = zstd::stream::Decoder::new(r)?;
    read_header(&mut decoder, TAG_NASCENT_TILE)?;
    read_nascent_tile_raw(&mut decoder)
}

pub fn encode_tile_sketch_zst<W: Write>(w: W, tile: &TileSketch) -> Result<()> {
    let mut encoder = zstd::stream::Encoder::new(w, ZSTD_LEVEL)?;
    write_header(&mut encoder, TAG_FULL_TILE)?;
    write_u64(&mut encoder, tile.chrom_id as u64)?;
    write_u32(&mut encoder, tile.tile_idx)?;
    write_u32(&mut encoder, tile.start)?;
    write_u32(&mut encoder, tile.end)?;
    write_u32(w_ref(&mut encoder), tile.rna_samples.len() as u32)?;
    for s in &tile.rna_samples {
        write_sample_tile_raw(&mut encoder, s)?;
    }
    write_u32(w_ref(&mut encoder), tile.nascent_samples.len() as u32)?;
    for n in &tile.nascent_samples {
        write_nascent_tile_raw(&mut encoder, n)?;
    }
    encoder.finish()?;
    Ok(())
}

#[inline]
fn w_ref<W: Write>(w: &mut W) -> &mut W {
    w
}

pub fn decode_tile_sketch_zst<R: Read>(r: R) -> Result<TileSketch> {
    let mut decoder = zstd::stream::Decoder::new(r)?;
    read_header(&mut decoder, TAG_FULL_TILE)?;
    let chrom_id = read_u64(&mut decoder)? as usize;
    let tile_idx = read_u32(&mut decoder)?;
    let start = read_u32(&mut decoder)?;
    let end = read_u32(&mut decoder)?;

    let num_rna = read_u32(&mut decoder)? as usize;
    let mut rna_samples = Vec::with_capacity(num_rna);
    for _ in 0..num_rna {
        rna_samples.push(read_sample_tile_raw(&mut decoder)?);
    }

    let num_nasc = read_u32(&mut decoder)? as usize;
    let mut nascent_samples = Vec::with_capacity(num_nasc);
    for _ in 0..num_nasc {
        nascent_samples.push(read_nascent_tile_raw(&mut decoder)?);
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
    bytes += tile.starts_5p.capacity() * std::mem::size_of::<(u32, RawOrient, f32)>();
    bytes += tile.ends_3p.capacity() * std::mem::size_of::<(u32, RawOrient, f32)>();
    bytes += tile.junctions.capacity() * std::mem::size_of::<(RawJunctionKey, JunctionStats)>();
    bytes += tile.phased_subpaths.capacity() * std::mem::size_of::<(SmallVec<[u32; 4]>, u32)>();
    for (chain, _) in &tile.phased_subpaths {
        if chain.spilled() {
            bytes += chain.capacity() * std::mem::size_of::<u32>();
        }
    }
    bytes
}

/// Estimates the heap footprint in bytes of a `NascentTileSketch`.
pub fn estimate_nascent_tile_bytes(tile: &NascentTileSketch) -> usize {
    let elem = std::mem::size_of::<(u32, f32)>();
    std::mem::size_of::<NascentTileSketch>()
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
