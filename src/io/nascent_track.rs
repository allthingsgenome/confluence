use anyhow::{bail, Context, Result};
use bigtools::BigWigRead;
use flate2::read::MultiGzDecoder;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::io::align::AlignmentStream;
use crate::io::fasta::FastaStore;
use crate::io::spec::is_bigwig_path;
use crate::types::{AlignedRead, ChromRegistry, NascentInputKind, Strand};

/// A single interval from a paired strand-specific nascent signal track (BigWig/bedGraph).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrackInterval {
    pub chrom_id: usize,
    pub strand: Strand,
    pub start: u32,
    pub end: u32,
    pub value: f32,
}

/// Unified reader over nascent BAM/CRAM alignments or `<plus>,<minus>` BigWig/bedGraph tracks.
pub enum NascentTrackReader {
    Align(AlignmentStream),
    PairedTracks {
        plus: std::path::PathBuf,
        minus: std::path::PathBuf,
    },
}

impl NascentTrackReader {
    /// Open a nascent input (BAM, CRAM, or paired BigWig/bedGraph).
    pub fn open(
        kind: &NascentInputKind,
        chrom_registry: &mut ChromRegistry,
        fasta: Option<&FastaStore>,
    ) -> Result<Self> {
        Self::open_with_workers(kind, chrom_registry, fasta, 1)
    }

    /// Open a nascent input with configurable BGZF worker threads for BAM decompression.
    pub fn open_with_workers(
        kind: &NascentInputKind,
        chrom_registry: &mut ChromRegistry,
        fasta: Option<&FastaStore>,
        bgzf_workers: usize,
    ) -> Result<Self> {
        match kind {
            NascentInputKind::Bam(p) | NascentInputKind::Cram(p) => {
                let stream = AlignmentStream::open_with_multimap_workers(
                    p,
                    chrom_registry,
                    fasta,
                    false,
                    bgzf_workers,
                )?
                .with_nascent_mode(true);
                Ok(Self::Align(stream))
            }
            NascentInputKind::PairedTracks { plus, minus } => {
                if !plus.exists() {
                    bail!(
                        "Nascent plus-strand file does not exist: '{}'",
                        plus.display()
                    );
                }
                if !minus.exists() {
                    bail!(
                        "Nascent minus-strand file does not exist: '{}'",
                        minus.display()
                    );
                }
                // Register BigWig contigs if any are missing from registry
                if is_bigwig_path(plus) {
                    let bw = BigWigRead::open_file(plus).map_err(|e| {
                        anyhow::anyhow!("Failed to open BigWig '{}': {}", plus.display(), e)
                    })?;
                    for c in bw.chroms() {
                        chrom_registry.get_or_insert(&c.name, c.length);
                    }
                }
                if is_bigwig_path(minus) {
                    let bw = BigWigRead::open_file(minus).map_err(|e| {
                        anyhow::anyhow!("Failed to open BigWig '{}': {}", minus.display(), e)
                    })?;
                    for c in bw.chroms() {
                        chrom_registry.get_or_insert(&c.name, c.length);
                    }
                }
                Ok(Self::PairedTracks {
                    plus: plus.clone(),
                    minus: minus.clone(),
                })
            }
        }
    }

    pub fn is_paired_tracks(&self) -> bool {
        matches!(self, Self::PairedTracks { .. })
    }

    /// Stream all data from this nascent input, invoking `on_read` for BAM/CRAM
    /// or `on_interval` for paired BigWig/bedGraph tracks.
    ///
    /// Note: For bedGraph inputs without prior chromosome lengths (`N == 0` and no `-f`),
    /// `chrom_registry` lengths are inferred dynamically from `max(end)`.
    pub fn stream_all(
        &mut self,
        chrom_registry: &mut ChromRegistry,
        on_read: impl FnMut(AlignedRead) -> Result<()>,
        mut on_interval: impl FnMut(TrackInterval) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Align(stream) => stream.stream_reads(on_read),
            Self::PairedTracks { plus, minus } => {
                stream_single_track(plus, Strand::Plus, chrom_registry, &mut on_interval)?;
                stream_single_track(minus, Strand::Minus, chrom_registry, &mut on_interval)?;
                Ok(())
            }
        }
    }
}

fn stream_single_track(
    path: &Path,
    strand: Strand,
    chrom_registry: &mut ChromRegistry,
    on_interval: &mut impl FnMut(TrackInterval) -> Result<()>,
) -> Result<()> {
    if is_bigwig_path(path) {
        let mut bw = BigWigRead::open_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to open BigWig '{}': {}", path.display(), e))?;
        let bw_chroms: HashSet<String> = bw.chroms().iter().map(|c| c.name.clone()).collect();

        // Snapshot canonical chroms in deterministic chrom_id order
        let chrom_list: Vec<(usize, String, u32)> = chrom_registry
            .chroms
            .iter()
            .enumerate()
            .map(|(id, (name, len))| (id, name.clone(), *len))
            .collect();

        for (chrom_id, name, len) in chrom_list {
            if len == 0 || !bw_chroms.contains(&name) {
                continue;
            }
            let iter = bw.get_interval(&name, 0, len).map_err(|e| {
                anyhow::anyhow!(
                    "Failed reading BigWig interval for '{}' on '{}': {}",
                    name,
                    path.display(),
                    e
                )
            })?;
            for res in iter {
                let val = res.map_err(|e| {
                    anyhow::anyhow!(
                        "Failed decoding BigWig record on '{}' in '{}': {}",
                        name,
                        path.display(),
                        e
                    )
                })?;
                let start = val.start;
                let end = val.end.min(len);
                if end <= start {
                    continue;
                }
                let abs_val = val.value.abs();
                if abs_val > 0.0 && abs_val.is_finite() {
                    on_interval(TrackInterval {
                        chrom_id,
                        strand,
                        start,
                        end,
                        value: abs_val,
                    })?;
                }
            }
        }
        Ok(())
    } else {
        stream_bedgraph_file(path, strand, chrom_registry, on_interval)
    }
}

fn stream_bedgraph_file(
    path: &Path,
    strand: Strand,
    chrom_registry: &mut ChromRegistry,
    on_interval: &mut impl FnMut(TrackInterval) -> Result<()>,
) -> Result<()> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open bedGraph '{}'", path.display()))?;
    let is_gz = path.to_string_lossy().to_ascii_lowercase().ends_with(".gz");
    let mut reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::with_capacity(
            128 * 1024,
            MultiGzDecoder::new(file),
        ))
    } else {
        Box::new(BufReader::with_capacity(128 * 1024, file))
    };

    let mut line = String::new();
    let mut line_no = 0usize;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .with_context(|| format!("Failed reading bedGraph '{}'", path.display()))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed == "track"
            || trimmed.starts_with("track ")
            || trimmed.starts_with("track\t")
            || trimmed == "browser"
            || trimmed.starts_with("browser ")
            || trimmed.starts_with("browser\t")
        {
            continue;
        }

        let mut fields = trimmed.split_whitespace();
        let Some(chrom) = fields.next() else {
            continue;
        };
        let Some(start_str) = fields.next() else {
            bail!(
                "Malformed bedGraph line {} in '{}': missing start column",
                line_no,
                path.display()
            );
        };
        let Some(end_str) = fields.next() else {
            bail!(
                "Malformed bedGraph line {} in '{}': missing end column",
                line_no,
                path.display()
            );
        };
        let Some(val_str) = fields.next() else {
            bail!(
                "Malformed bedGraph line {} in '{}': missing value column",
                line_no,
                path.display()
            );
        };

        let start: u32 = start_str.parse().with_context(|| {
            format!(
                "Invalid start '{}' at line {} in '{}'",
                start_str,
                line_no,
                path.display()
            )
        })?;
        let end: u32 = end_str.parse().with_context(|| {
            format!(
                "Invalid end '{}' at line {} in '{}'",
                end_str,
                line_no,
                path.display()
            )
        })?;
        let raw_val: f32 = val_str.parse().with_context(|| {
            format!(
                "Invalid value '{}' at line {} in '{}'",
                val_str,
                line_no,
                path.display()
            )
        })?;

        if end <= start {
            continue;
        }

        // Update or insert contig; infers chrom_len from max(end) when N == 0 and no -f.
        let chrom_id = chrom_registry.get_or_insert(chrom, end);
        let abs_val = raw_val.abs();
        if abs_val > 0.0 && abs_val.is_finite() {
            on_interval(TrackInterval {
                chrom_id,
                strand,
                start,
                end,
                value: abs_val,
            })?;
        }
    }

    Ok(())
}
