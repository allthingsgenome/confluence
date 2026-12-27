use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::types::{LongReadInputSpec, NascentInputKind, NascentInputSpec, RnaInputSpec};

/// Parse `--rna` CLI specifications (repeatable, comma-separated, or `@filelist.txt`).
pub fn parse_rna_specs(specs: &[String]) -> Result<Vec<RnaInputSpec>> {
    let raw_items = expand_spec_list(specs, true)?;
    let mut entries: Vec<(String, PathBuf)> = Vec::with_capacity(raw_items.len());

    for item in raw_items {
        let path = PathBuf::from(&item);
        if !path.exists() {
            bail!("RNA input file does not exist: '{}'", item);
        }
        let lower = item.to_ascii_lowercase();
        if !lower.ends_with(".bam") && !lower.ends_with(".cram") {
            bail!(
                "Unsupported RNA input format '{}' (expected .bam or .cram)",
                item
            );
        }
        let stem = strip_align_suffix(&path);
        entries.push((stem, path));
    }

    let names = disambiguate_names(&entries.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>());
    Ok(entries
        .into_iter()
        .zip(names)
        .map(|((_, path), sample_name)| RnaInputSpec { sample_name, path })
        .collect())
}

/// Parse `--long` CLI specifications (repeatable, comma-separated, or `@filelist.txt`).
pub fn parse_long_specs(specs: &[String]) -> Result<Vec<LongReadInputSpec>> {
    let raw_items = expand_spec_list(specs, true)?;
    let mut entries: Vec<(String, PathBuf)> = Vec::with_capacity(raw_items.len());

    for item in raw_items {
        let path = PathBuf::from(&item);
        if !path.exists() {
            bail!("Long-read input file does not exist: '{}'", item);
        }
        let lower = item.to_ascii_lowercase();
        if !lower.ends_with(".bam") && !lower.ends_with(".cram") {
            bail!(
                "Unsupported long-read input format '{}' (expected .bam or .cram)",
                item
            );
        }
        let stem = strip_align_suffix(&path);
        entries.push((stem, path));
    }

    let names = disambiguate_names(&entries.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>());
    Ok(entries
        .into_iter()
        .zip(names)
        .map(|((_, path), sample_name)| LongReadInputSpec { sample_name, path })
        .collect())
}

/// Parse `--nascent` CLI specifications (repeatable, `@filelist.txt`, BAM/CRAM, or `<plus>,<minus>` BigWig/bedGraph).
pub fn parse_nascent_specs(specs: &[String]) -> Result<Vec<NascentInputSpec>> {
    let raw_items = expand_spec_list(specs, false)?;
    let mut entries: Vec<(String, NascentInputKind)> = Vec::with_capacity(raw_items.len());

    for item in raw_items {
        if item.contains(',') {
            let parts: Vec<&str> = item.split(',').map(|p| p.trim()).collect();
            if parts.len() == 2 && is_track_path(parts[0]) && is_track_path(parts[1]) {
                let plus = PathBuf::from(parts[0]);
                let minus = PathBuf::from(parts[1]);
                if !plus.exists() {
                    bail!(
                        "Nascent plus-strand track file does not exist: '{}'",
                        parts[0]
                    );
                }
                if !minus.exists() {
                    bail!(
                        "Nascent minus-strand track file does not exist: '{}'",
                        parts[1]
                    );
                }
                let stem = paired_track_sample_name(&plus, &minus);
                entries.push((stem, NascentInputKind::PairedTracks { plus, minus }));
            } else if parts.iter().all(|p| !p.is_empty() && is_align_path(p)) {
                for p in parts {
                    let path = PathBuf::from(p);
                    if !path.exists() {
                        bail!("Nascent alignment file does not exist: '{}'", p);
                    }
                    let stem = strip_align_suffix(&path);
                    let kind = if p.to_ascii_lowercase().ends_with(".cram") {
                        NascentInputKind::Cram(path)
                    } else {
                        NascentInputKind::Bam(path)
                    };
                    entries.push((stem, kind));
                }
            } else {
                bail!(
                    "Invalid nascent input specification '{}': expected .bam/.cram or <plus>,<minus> BigWig/bedGraph (.bw, .bigwig, .bedgraph, .bg, .bedgraph.gz, .bg.gz)",
                    item
                );
            }
        } else {
            let path = PathBuf::from(&item);
            if !path.exists() {
                bail!("Nascent input file does not exist: '{}'", item);
            }
            let lower = item.to_ascii_lowercase();
            if lower.ends_with(".bam") {
                let stem = strip_align_suffix(&path);
                entries.push((stem, NascentInputKind::Bam(path)));
            } else if lower.ends_with(".cram") {
                let stem = strip_align_suffix(&path);
                entries.push((stem, NascentInputKind::Cram(path)));
            } else if is_track_path(&item) {
                bail!(
                    "Nascent track '{}' must be supplied as a strand pair <plus_file>,<minus_file>",
                    item
                );
            } else {
                bail!(
                    "Unsupported nascent input format '{}' (expected .bam, .cram, or <plus>,<minus> BigWig/bedGraph)",
                    item
                );
            }
        }
    }

    let names = disambiguate_names(&entries.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>());
    Ok(entries
        .into_iter()
        .zip(names)
        .map(|((_, kind), sample_name)| NascentInputSpec { sample_name, kind })
        .collect())
}

fn expand_spec_list(specs: &[String], split_commas: bool) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for raw in specs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(list_path) = trimmed.strip_prefix('@') {
            let content = fs::read_to_string(list_path)
                .with_context(|| format!("Failed to read input list file '{}'", list_path))?;
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if split_commas {
                    for part in line.split(',') {
                        let part = part.trim();
                        if !part.is_empty() {
                            out.push(part.to_string());
                        }
                    }
                } else {
                    out.push(line.to_string());
                }
            }
        } else if split_commas {
            for part in trimmed.split(',') {
                let part = part.trim();
                if !part.is_empty() {
                    out.push(part.to_string());
                }
            }
        } else {
            out.push(trimmed.to_string());
        }
    }
    Ok(out)
}

#[inline]
fn is_align_path(p: &str) -> bool {
    let lower = p.to_ascii_lowercase();
    lower.ends_with(".bam") || lower.ends_with(".cram")
}

#[inline]
pub fn is_track_path(p: &str) -> bool {
    let lower = p.to_ascii_lowercase();
    lower.ends_with(".bw")
        || lower.ends_with(".bigwig")
        || lower.ends_with(".bedgraph")
        || lower.ends_with(".bg")
        || lower.ends_with(".bedgraph.gz")
        || lower.ends_with(".bg.gz")
}

#[inline]
pub fn is_bigwig_path(p: &Path) -> bool {
    let lower = p.to_string_lossy().to_ascii_lowercase();
    lower.ends_with(".bw") || lower.ends_with(".bigwig")
}

fn strip_align_suffix(path: &Path) -> String {
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "sample".to_string());
    let lower = fname.to_ascii_lowercase();
    let stem = if lower.ends_with(".cram") {
        &fname[..fname.len() - 5]
    } else if lower.ends_with(".bam") {
        &fname[..fname.len() - 4]
    } else {
        fname.as_str()
    };
    if stem.is_empty() {
        "sample".to_string()
    } else {
        stem.to_string()
    }
}

fn strip_track_suffix(path: &Path) -> String {
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "nascent".to_string());
    let mut s = fname.as_str();
    let lower = s.to_ascii_lowercase();
    if lower.ends_with(".gz") {
        s = &s[..s.len() - 3];
    }
    let lower2 = s.to_ascii_lowercase();
    for ext in [".bedgraph", ".bigwig", ".bw", ".bg"] {
        if lower2.ends_with(ext) {
            s = &s[..s.len() - ext.len()];
            break;
        }
    }
    if s.is_empty() {
        "nascent".to_string()
    } else {
        s.to_string()
    }
}

fn paired_track_sample_name(plus: &Path, minus: &Path) -> String {
    let p_stem = strip_track_suffix(plus);
    let m_stem = strip_track_suffix(minus);

    let mut lcp_bytes = 0usize;
    for (pc, mc) in p_stem.chars().zip(m_stem.chars()) {
        if pc == mc {
            lcp_bytes += pc.len_utf8();
        } else {
            break;
        }
    }
    let prefix = p_stem[..lcp_bytes].trim_end_matches(['_', '-', '.']);
    if prefix.is_empty() {
        p_stem
    } else {
        prefix.to_string()
    }
}

fn disambiguate_names(stems: &[String]) -> Vec<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for s in stems {
        *counts.entry(s.as_str()).or_insert(0) += 1;
    }

    let mut next_idx: HashMap<&str, usize> = HashMap::new();
    let mut used: HashSet<String> = HashSet::with_capacity(stems.len());
    let mut out = Vec::with_capacity(stems.len());

    for s in stems {
        let count = counts[s.as_str()];
        let mut candidate = if count == 1 {
            s.clone()
        } else {
            let idx = next_idx.entry(s.as_str()).or_insert(0);
            *idx += 1;
            format!("{}_{}", s, *idx)
        };
        while used.contains(&candidate) {
            let idx = next_idx.entry(s.as_str()).or_insert(0);
            *idx += 1;
            candidate = format!("{}_{}", s, *idx);
        }
        used.insert(candidate.clone());
        out.push(candidate);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn parse_long_specs_supports_repeatable_comma_filelist_and_validates_format() {
        let dir = TempDir::new().unwrap();
        let sub1 = dir.path().join("s1");
        let sub2 = dir.path().join("s2");
        std::fs::create_dir_all(&sub1).unwrap();
        std::fs::create_dir_all(&sub2).unwrap();

        let pb1 = sub1.join("pacbio.bam");
        let pb2 = sub2.join("pacbio.BAM");
        let ont = sub1.join("ont_drna.cram");
        let bad = sub1.join("notes.fastq");
        for p in [&pb1, &pb2, &ont, &bad] {
            std::fs::write(p, b"").unwrap();
        }

        let list = dir.path().join("long.txt");
        std::fs::write(
            &list,
            format!("# pacbio + ont\n\n{},{}\n", pb2.display(), ont.display()),
        )
        .unwrap();

        let specs = parse_long_specs(&[
            pb1.to_string_lossy().into_owned(),
            format!("@{}", list.display()),
        ])
        .unwrap();
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].sample_name, "pacbio_1");
        assert_eq!(specs[0].path, pb1);
        assert_eq!(specs[1].sample_name, "pacbio_2");
        assert_eq!(specs[1].path, pb2);
        assert_eq!(specs[2].sample_name, "ont_drna");
        assert_eq!(specs[2].path, ont);

        let err_fmt = parse_long_specs(&[bad.to_string_lossy().into_owned()]).unwrap_err();
        assert!(err_fmt.to_string().contains("Unsupported long-read"));

        let missing = dir.path().join("missing.bam");
        let err_missing = parse_long_specs(&[missing.to_string_lossy().into_owned()]).unwrap_err();
        assert!(err_missing.to_string().contains("does not exist"));
    }
}
