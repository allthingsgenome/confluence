use anyhow::{Context, Result};
use flate2::read::MultiGzDecoder;
use noodles::gtf;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::types::{ChromRegistry, GuideTranscript, Strand};

struct GtfTxAcc {
    chrom_id: usize,
    strand: Strand,
    reference_id: String,
    ref_gene_name: String,
    exons: Vec<(u32, u32)>,
}

/// Load a reference annotation GTF (`-G/--guide`) via `noodles::gtf`,
/// converting 1-based closed intervals to 0-based half-open `[start, end)`.
pub fn load_guide_gtf(
    path: impl AsRef<Path>,
    chrom_registry: &ChromRegistry,
) -> Result<Vec<GuideTranscript>> {
    let path = path.as_ref();
    let file = File::open(path)
        .with_context(|| format!("Failed to open guide GTF '{}'", path.display()))?;
    let is_gz = path.to_string_lossy().to_ascii_lowercase().ends_with(".gz");

    let reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::new(MultiGzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let mut gtf_reader = gtf::io::Reader::new(reader);
    let mut line = gtf::Line::default();
    let mut tx_map: HashMap<(usize, String), GtfTxAcc> = HashMap::new();

    while gtf_reader
        .read_line(&mut line)
        .with_context(|| format!("Failed to parse guide GTF '{}'", path.display()))?
        != 0
    {
        if line.kind() != gtf::line::Kind::Record {
            continue;
        }
        let rec = match line.as_record() {
            Some(Ok(r)) => r,
            Some(Err(e)) => {
                return Err(anyhow::anyhow!(
                    "Malformed GTF record in '{}': {}",
                    path.display(),
                    e
                ))
            }
            None => continue,
        };

        let ty_bytes: &[u8] = rec.ty().as_ref();
        if ty_bytes != b"exon" {
            continue;
        }

        let chrom_name = String::from_utf8_lossy(rec.reference_sequence_name().as_ref());
        let Some(chrom_id) = chrom_registry.get_id(&chrom_name) else {
            continue;
        };

        let start_1 = usize::from(
            rec.start()
                .with_context(|| format!("Invalid GTF start in '{}'", path.display()))?,
        );
        let end_1 = usize::from(
            rec.end()
                .with_context(|| format!("Invalid GTF end in '{}'", path.display()))?,
        );
        if start_1 == 0 || end_1 < start_1 {
            continue;
        }
        let start = u32::try_from(start_1 - 1)
            .with_context(|| format!("GTF start coordinate exceeds u32 in '{}'", path.display()))?;
        let end = u32::try_from(end_1)
            .with_context(|| format!("GTF end coordinate exceeds u32 in '{}'", path.display()))?;

        let _ = rec
            .strand()
            .with_context(|| format!("Invalid GTF strand in '{}'", path.display()))?;
        let strand = match line.as_ref().split(|&b| b == b'\t').nth(6) {
            Some(b"+") => Strand::Plus,
            Some(b"-") => Strand::Minus,
            _ => Strand::Unstranded,
        };

        let attrs = rec
            .attributes()
            .with_context(|| format!("Invalid GTF attributes in '{}'", path.display()))?;

        let Some(tid) = extract_attr_string(&attrs, b"transcript_id") else {
            continue;
        };
        if tid.is_empty() {
            continue;
        }

        let gene_name = extract_attr_string(&attrs, b"gene_name")
            .filter(|s| !s.is_empty())
            .or_else(|| extract_attr_string(&attrs, b"gene_id"))
            .unwrap_or_default();

        let entry = tx_map
            .entry((chrom_id, tid.clone()))
            .or_insert_with(|| GtfTxAcc {
                chrom_id,
                strand,
                reference_id: tid,
                ref_gene_name: gene_name.clone(),
                exons: Vec::new(),
            });

        if entry.ref_gene_name.is_empty() && !gene_name.is_empty() {
            entry.ref_gene_name = gene_name;
        }
        if entry.strand == Strand::Unstranded && strand != Strand::Unstranded {
            entry.strand = strand;
        }
        entry.exons.push((start, end));
    }

    let mut transcripts = Vec::with_capacity(tx_map.len());
    for (_, mut acc) in tx_map {
        if acc.exons.is_empty() {
            continue;
        }
        acc.exons.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(acc.exons.len());
        for (s, e) in acc.exons {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        let introns: Vec<(u32, u32)> = merged
            .windows(2)
            .filter_map(|w| {
                if w[1].0 > w[0].1 {
                    Some((w[0].1, w[1].0))
                } else {
                    None
                }
            })
            .collect();
        let start = merged.first().map(|e| e.0).unwrap_or(0);
        let end = merged.last().map(|e| e.1).unwrap_or(0);

        transcripts.push(GuideTranscript {
            chrom_id: acc.chrom_id,
            start,
            end,
            strand: acc.strand,
            reference_id: acc.reference_id,
            ref_gene_name: acc.ref_gene_name,
            exons: merged,
            introns,
        });
    }

    transcripts.sort_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.reference_id.cmp(&b.reference_id))
    });

    Ok(transcripts)
}

fn extract_attr_string(attrs: &gtf::record::Attributes<'_>, key: &[u8]) -> Option<String> {
    let val = attrs.get(key)?.ok()?;
    let first = val.iter().next()?;
    Some(String::from_utf8_lossy(first.as_ref()).into_owned())
}
