use anyhow::{bail, Context, Result};
use std::borrow::Cow;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::score::ScoredNascentTu;
use crate::types::{ChromRegistry, ScoredTranscript, Strand};

/// Write post-cutoff (`passed_cutoff == true`) mature transcripts to `<PREFIX>.gtf`
/// in 1-based closed `[start + 1, end]` GTF2 format.
pub fn write_mature_gtf(
    path: impl AsRef<Path>,
    transcripts: &[ScoredTranscript],
    chrom_registry: &ChromRegistry,
    has_nascent: bool,
) -> Result<()> {
    let passed: Vec<&ScoredTranscript> = transcripts.iter().filter(|st| st.passed_cutoff).collect();
    write_scored_gtf_inner(path.as_ref(), &passed, chrom_registry, has_nascent, false)
}

/// Write ALL pre-cutoff candidate transcripts (including `conf < 0.5`) to `--write-candidates <FILE>`
/// in identical GTF2 format without altering `<out>.gtf`.
pub fn write_candidates_gtf(
    path: impl AsRef<Path>,
    transcripts: &[ScoredTranscript],
    chrom_registry: &ChromRegistry,
    has_nascent: bool,
) -> Result<()> {
    let all: Vec<&ScoredTranscript> = transcripts.iter().collect();
    write_scored_gtf_inner(path.as_ref(), &all, chrom_registry, has_nascent, true)
}

/// Write decoded nascent TUs to `<PREFIX>.nascent.gtf` (when $N \ge 1, M \ge 1$)
/// or `<PREFIX>.gtf` (when $N = 0, M \ge 1$) in 1-based closed GTF2 format.
pub fn write_nascent_gtf(
    path: impl AsRef<Path>,
    tus: &[ScoredNascentTu],
    chrom_registry: &ChromRegistry,
) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let file = File::create(path)
        .with_context(|| format!("Failed to create nascent GTF '{}'", path.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    let mut ordered: Vec<&ScoredNascentTu> = tus.iter().collect();
    ordered.sort_by(|a, b| {
        a.tu.chrom_id
            .cmp(&b.tu.chrom_id)
            .then_with(|| a.tu.start.cmp(&b.tu.start))
            .then_with(|| a.tu.end.cmp(&b.tu.end))
            .then_with(|| a.tu.strand.cmp(&b.tu.strand))
            .then_with(|| a.transcript_id.cmp(&b.transcript_id))
    });

    let mut attrs = String::with_capacity(256);
    for snt in ordered {
        let tu = &snt.tu;
        if tu.end <= tu.start {
            continue;
        }
        let Some(chrom) = chrom_registry.name(tu.chrom_id) else {
            bail!(
                "Chrom ID {} missing from ChromRegistry while writing '{}'",
                tu.chrom_id,
                path.display()
            );
        };

        let start_1 = tu.start + 1;
        let end_1 = tu.end;
        let score_col = scaled_gtf_score(tu.conf);
        let strand_ch = tu.strand.to_gtf_char();
        let gid = sanitize_attr(&snt.gene_id);
        let tid = sanitize_attr(&snt.transcript_id);

        attrs.clear();
        let _ = write!(
            attrs,
            "gene_id \"{gid}\"; transcript_id \"{tid}\"; tu_class \"{}\"; nascent_rate \"{:.3}\"; pause_index \"{:.3}\"; conf \"{:.4}\";",
            tu.tu_class.as_str(),
            tu.nascent_rate,
            tu.pause_index,
            tu.conf
        );
        if let Some(ref pgid) = tu.paired_gene_id {
            if !pgid.is_empty() {
                let pgid_clean = sanitize_attr(pgid);
                let _ = write!(attrs, " paired_gene_id \"{pgid_clean}\";");
            }
        }
        if let Some(ref nm) = tu.ndr_meta {
            if nm.is_paused_only {
                let _ = write!(attrs, " paused_only \"true\";");
            }
            if let Some(center) = nm.ndr_center {
                let _ = write!(attrs, " ndr_center \"{}\";", center.saturating_add(1));
            }
            if nm.symmetry_score.is_finite() && nm.symmetry_score > 0.0 {
                let _ = write!(attrs, " symmetry_score \"{:.3}\";", nm.symmetry_score);
            }
        }

        writeln!(
            writer,
            "{chrom}\tconfluence\ttranscript\t{start_1}\t{end_1}\t{score_col}\t{strand_ch}\t.\t{attrs}"
        )?;
        writeln!(
            writer,
            "{chrom}\tconfluence\texon\t{start_1}\t{end_1}\t.\t{strand_ch}\t.\tgene_id \"{gid}\"; transcript_id \"{tid}\"; exon_number \"1\";"
        )?;
    }

    writer.flush()?;
    Ok(())
}

fn write_scored_gtf_inner(
    path: &Path,
    items: &[&ScoredTranscript],
    chrom_registry: &ChromRegistry,
    has_nascent: bool,
    is_candidates: bool,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("Failed to create GTF '{}'", path.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    let mut ordered: Vec<&ScoredTranscript> = items.to_vec();
    ordered.sort_by(|a, b| {
        let ca = &a.candidate;
        let cb = &b.candidate;
        ca.chrom_id
            .cmp(&cb.chrom_id)
            .then_with(|| ca.start.cmp(&cb.start))
            .then_with(|| ca.end.cmp(&cb.end))
            .then_with(|| ca.introns.cmp(&cb.introns))
            .then_with(|| ca.reference_id.cmp(&cb.reference_id))
            .then_with(|| ca.strand.cmp(&cb.strand))
            .then_with(|| ca.exons.cmp(&cb.exons))
            .then_with(|| a.transcript_id.cmp(&b.transcript_id))
    });

    let mut attrs = String::with_capacity(512);
    let mut ex_attrs = String::with_capacity(256);
    let mut exons_buf: Vec<(u32, u32)> = Vec::with_capacity(32);
    let mut vals_buf: Vec<u32> = Vec::with_capacity(16);
    let mut feat_buf = String::with_capacity(1024);

    for st in ordered {
        let c = &st.candidate;
        if c.end <= c.start {
            continue;
        }
        let Some(chrom) = chrom_registry.name(c.chrom_id) else {
            bail!(
                "Chrom ID {} missing from ChromRegistry while writing '{}'",
                c.chrom_id,
                path.display()
            );
        };

        let start_1 = c.start + 1;
        let end_1 = c.end;
        let score_col = scaled_gtf_score(st.conf);
        let strand_ch = c.strand.to_gtf_char();
        let gid = sanitize_attr(&st.gene_id);
        let tid = sanitize_attr(&st.transcript_id);

        attrs.clear();
        let _ = write!(
            attrs,
            "gene_id \"{gid}\"; transcript_id \"{tid}\"; cov \"{:.2}\"; FPKM \"{:.2}\"; TPM \"{:.2}\"; conf \"{:.4}\"; samples_active \"{}\";",
            c.cov_mean, c.fpkm, c.tpm_mean, st.conf, c.samples_active
        );

        if !c.alt_tss.is_empty() {
            write_1based_csv_attr(&mut attrs, "alt_tss", &c.alt_tss, &mut vals_buf, |p| {
                tss_to_1based(p, c.strand)
            });
        }
        if !c.alt_tes.is_empty() {
            write_1based_csv_attr(&mut attrs, "alt_tes", &c.alt_tes, &mut vals_buf, |p| {
                tes_to_1based(p, c.strand)
            });
        }

        if has_nascent {
            let _ = write!(
                attrs,
                " nascent_matched \"{}\"; nascent_rate \"{:.3}\"; pause_index \"{:.3}\"; ttz_end \"",
                c.nascent_matched, c.nascent_rate, c.pause_index,
            );
            match c.ttz_end {
                Some(p) => {
                    let _ = write!(attrs, "{}", tes_to_1based(p, c.strand));
                }
                None => attrs.push_str("NA"),
            }
            let _ = write!(attrs, "\"; tss_support \"{}\";", c.tss_support.as_str());
            if let Some(ref kin) = c.kinetics {
                let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
                let _ = write!(
                    attrs,
                    " synthesis_rate \"{:.3}\"; relative_half_life \"{:.3}\"; cotx_splicing_eff \"{:.3}\"; pause_release_ratio \"{:.3}\";",
                    clean(kin.synthesis_rate),
                    clean(kin.relative_half_life),
                    clean(kin.cotx_splicing_eff),
                    clean(kin.pause_release_ratio),
                );
            }
        }

        // Safe-NMF-Flow mathematical identifiability certificate (always emitted)
        {
            let id = &c.identifiability;
            let id_score = if id.identifiability_score.is_finite() {
                id.identifiability_score.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let safe_frac = if id.safe_core_frac.is_finite() {
                id.safe_core_frac.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let _ = write!(
                attrs,
                " identifiability \"{:.3}\"; safe_core_frac \"{:.3}\"; phased_bubbles \"{}/{}\";",
                id_score, safe_frac, id.phased_bubbles, id.total_bubbles
            );
        }

        if c.long_read_support.is_finite() && c.long_read_support > 0.0 {
            let _ = write!(attrs, " long_read_support \"{:.1}\";", c.long_read_support);
        }

        let is_guide = c.is_guide_seeded || c.reference_id.is_some();
        let clean_ref_id = c
            .reference_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(sanitize_attr);

        if is_guide {
            if let Some(ref rid) = clean_ref_id {
                let _ = write!(attrs, " reference_id \"{rid}\";");
            }
            if let Some(ref gname) = c.ref_gene_name {
                if !gname.is_empty() {
                    let gname_clean = sanitize_attr(gname);
                    let _ = write!(attrs, " ref_gene_name \"{gname_clean}\";");
                }
            }
            if has_nascent {
                if let Some(ntss) = c.nascent_tss {
                    let _ = write!(attrs, " nascent_tss \"{}\";", tss_to_1based(ntss, c.strand));
                }
            }
        }

        if is_candidates {
            let dm = if c.delta_mdl_on_removal.is_finite() {
                c.delta_mdl_on_removal
            } else {
                0.0
            };
            let _ = write!(attrs, " delta_mdl \"{:.4}\";", dm);
        }

        writeln!(
            writer,
            "{chrom}\tconfluence\ttranscript\t{start_1}\t{end_1}\t{score_col}\t{strand_ch}\t.\t{attrs}"
        )?;

        exons_buf.clear();
        if c.exons.is_empty() {
            exons_buf.push((c.start, c.end));
        } else {
            exons_buf.extend_from_slice(&c.exons);
            exons_buf.sort_unstable();
        }

        for (idx, &(es, ee)) in exons_buf.iter().enumerate() {
            if ee <= es {
                continue;
            }
            let es_1 = es + 1;
            let ee_1 = ee;
            let exon_num = idx + 1;
            ex_attrs.clear();
            let _ = write!(
                ex_attrs,
                "gene_id \"{gid}\"; transcript_id \"{tid}\"; exon_number \"{exon_num}\"; cov \"{:.2}\";",
                c.cov_mean
            );
            if is_guide {
                if let Some(ref rid) = clean_ref_id {
                    let _ = write!(ex_attrs, " reference_id \"{rid}\";");
                }
            }
            writeln!(
                writer,
                "{chrom}\tconfluence\texon\t{es_1}\t{ee_1}\t.\t{strand_ch}\t.\t{ex_attrs}"
            )?;
        }

        if is_candidates && !c.token_features.is_empty() {
            let bg_ratio = if c.locus_bg_ratio.is_finite() && c.locus_bg_ratio > 0.0 {
                c.locus_bg_ratio
            } else {
                1.0
            };
            feat_buf.clear();
            let _ = write!(feat_buf, "#!feat\t{tid}\t{bg_ratio:.6}\t");
            for (gi, &gv) in c.global_features.iter().enumerate() {
                let v = if gv.is_finite() { gv } else { 0.0 };
                if gi > 0 {
                    feat_buf.push(',');
                }
                let _ = write!(feat_buf, "{v:.6}");
            }
            feat_buf.push('\t');
            let mut first_tok = true;
            for tok in &c.token_features {
                for &tv in tok.iter() {
                    let v = if tv.is_finite() { tv } else { 0.0 };
                    if !first_tok {
                        feat_buf.push(',');
                    }
                    first_tok = false;
                    let _ = write!(feat_buf, "{v:.6}");
                }
            }
            feat_buf.push('\n');
            writer.write_all(feat_buf.as_bytes())?;
        }
    }

    writer.flush()?;
    Ok(())
}

#[inline]
pub(crate) fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create output directory '{}'", parent.display())
            })?;
        }
    }
    Ok(())
}

#[inline]
fn scaled_gtf_score(conf: f32) -> u32 {
    if !conf.is_finite() {
        return 0;
    }
    (conf * 1000.0).round().clamp(0.0, 1000.0) as u32
}

#[inline]
fn tss_to_1based(pos: u32, strand: Strand) -> u32 {
    match strand {
        Strand::Plus | Strand::Unstranded => pos.saturating_add(1),
        Strand::Minus => pos.max(1),
    }
}

#[inline]
fn tes_to_1based(pos: u32, strand: Strand) -> u32 {
    match strand {
        Strand::Plus | Strand::Unstranded => pos.max(1),
        Strand::Minus => pos.saturating_add(1),
    }
}

fn write_1based_csv_attr(
    attrs: &mut String,
    key: &str,
    coords: &[u32],
    vals_buf: &mut Vec<u32>,
    map_fn: impl Fn(u32) -> u32,
) {
    vals_buf.clear();
    vals_buf.extend(coords.iter().map(|&p| map_fn(p)));
    vals_buf.sort_unstable();
    vals_buf.dedup();
    if vals_buf.is_empty() {
        return;
    }
    let _ = write!(attrs, " {key} \"");
    for (i, &v) in vals_buf.iter().enumerate() {
        if i > 0 {
            attrs.push(',');
        }
        let _ = write!(attrs, "{v}");
    }
    attrs.push_str("\";");
}

#[inline]
fn sanitize_attr(raw: &str) -> Cow<'_, str> {
    if !raw
        .bytes()
        .any(|b| matches!(b, b'"' | b'\t' | b'\n' | b'\r'))
    {
        return Cow::Borrowed(raw);
    }
    Cow::Owned(
        raw.chars()
            .map(|ch| match ch {
                '"' => '\'',
                '\t' | '\n' | '\r' => ' ',
                _ => ch,
            })
            .collect(),
    )
}
