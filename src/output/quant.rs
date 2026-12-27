use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::output::gtf::ensure_parent_dir;
use crate::score::ScoredNascentTu;
use crate::types::{ChromRegistry, ScoredTranscript};

/// Write `<PREFIX>.quant.tsv` for RNA + optional nascent mode ($N \ge 1$).
///
/// Emits strictly post-cutoff (`passed_cutoff == true`) transcripts matching `<PREFIX>.gtf`
/// across all $N$ samples with zero truncation.
pub fn write_quant_tsv(
    path: impl AsRef<Path>,
    transcripts: &[ScoredTranscript],
    chrom_registry: &ChromRegistry,
    sample_names: &[String],
) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let file = File::create(path)
        .with_context(|| format!("Failed to create quant TSV '{}'", path.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    write!(
        writer,
        "transcript_id\tgene_id\tchrom\tstrand\tnum_exons\tlength\tcov_mean\ttpm_mean\tconf\tsamples_active"
    )?;
    for name in sample_names {
        write!(writer, "\t{name}_tpm\t{name}_prob")?;
    }
    writeln!(writer)?;

    let mut ordered: Vec<&ScoredTranscript> =
        transcripts.iter().filter(|st| st.passed_cutoff).collect();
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

    for st in ordered {
        let c = &st.candidate;
        let Some(chrom) = chrom_registry.name(c.chrom_id) else {
            bail!(
                "Chrom ID {} missing from ChromRegistry while writing '{}'",
                c.chrom_id,
                path.display()
            );
        };

        let num_exons = if c.exons.is_empty() { 1 } else { c.exons.len() };
        let length: u32 = if c.exons.is_empty() {
            c.end.saturating_sub(c.start)
        } else {
            c.exons.iter().map(|&(s, e)| e.saturating_sub(s)).sum()
        };

        write!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{}",
            st.transcript_id,
            st.gene_id,
            chrom,
            c.strand.to_gtf_char(),
            num_exons,
            length,
            c.cov_mean,
            c.tpm_mean,
            st.conf,
            c.samples_active
        )?;

        for s in 0..sample_names.len() {
            let tpm = c.tpm_per_sample.get(s).copied().unwrap_or(0.0);
            let prob = c.present_prob_per_sample.get(s).copied().unwrap_or(0.0);
            write!(writer, "\t{tpm:.4}\t{prob:.4}")?;
        }
        writeln!(writer)?;
    }

    writer.flush()?;
    Ok(())
}

/// Write `<PREFIX>.quant.tsv` for nascent-only mode ($N = 0, M \ge 1$) across all $M$ nascent samples.
pub fn write_nascent_quant_tsv(
    path: impl AsRef<Path>,
    tus: &[ScoredNascentTu],
    chrom_registry: &ChromRegistry,
    nascent_sample_names: &[String],
) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let file = File::create(path)
        .with_context(|| format!("Failed to create nascent quant TSV '{}'", path.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    write!(
        writer,
        "transcript_id\tgene_id\tchrom\tstrand\ttu_class\tlength\tnascent_rate_mean\tconf\tsamples_active"
    )?;
    for name in nascent_sample_names {
        write!(writer, "\t{name}_rate\t{name}_prob")?;
    }
    writeln!(writer)?;

    let mut ordered: Vec<&ScoredNascentTu> = tus.iter().collect();
    ordered.sort_by(|a, b| {
        a.tu.chrom_id
            .cmp(&b.tu.chrom_id)
            .then_with(|| a.tu.start.cmp(&b.tu.start))
            .then_with(|| a.tu.end.cmp(&b.tu.end))
            .then_with(|| a.tu.strand.cmp(&b.tu.strand))
            .then_with(|| a.transcript_id.cmp(&b.transcript_id))
    });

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

        let length = tu.end.saturating_sub(tu.start);
        write!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}",
            snt.transcript_id,
            snt.gene_id,
            chrom,
            tu.strand.to_gtf_char(),
            tu.tu_class.as_str(),
            length,
            tu.nascent_rate,
            tu.conf,
            tu.samples_active
        )?;

        for m in 0..nascent_sample_names.len() {
            let rate = tu.per_sample_rate.get(m).copied().unwrap_or(0.0);
            let prob = tu.per_sample_prob.get(m).copied().unwrap_or(0.0);
            write!(writer, "\t{rate:.4}\t{prob:.4}")?;
        }
        writeln!(writer)?;
    }

    writer.flush()?;
    Ok(())
}
