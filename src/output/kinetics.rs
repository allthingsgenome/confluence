//! Deterministic `<PREFIX>.kinetics.tsv` writer for isoform-resolved two-compartment
//! nascent-mature kinetics (Confluence v1.0, Track C Pillar 1).

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::output::gtf::ensure_parent_dir;
use crate::types::{ChromRegistry, ScoredTranscript};

#[inline]
fn clean_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Write `<PREFIX>.kinetics.tsv` for post-cutoff (`passed_cutoff == true`) mature transcripts.
///
/// Columns:
/// `transcript_id`, `gene_id`, `chrom`, `strand`, `num_exons`, `length`, `nascent_matched`,
/// `synthesis_rate`, `relative_half_life`, `cotx_splicing_eff`, `pause_release_ratio`,
/// followed by `<nasc>_synthesis` for each nascent sample in `nascent_names` and
/// `<rna>_half_life` for each RNA sample in `rna_names`.
pub fn write_kinetics_tsv(
    path: impl AsRef<Path>,
    transcripts: &[ScoredTranscript],
    chrom_registry: &ChromRegistry,
    rna_names: &[String],
    nascent_names: &[String],
) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let file = File::create(path)
        .with_context(|| format!("Failed to create kinetics TSV '{}'", path.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    write!(
        writer,
        "transcript_id\tgene_id\tchrom\tstrand\tnum_exons\tlength\tnascent_matched\tsynthesis_rate\trelative_half_life\tcotx_splicing_eff\tpause_release_ratio"
    )?;
    for name in nascent_names {
        write!(writer, "\t{name}_synthesis")?;
    }
    for name in rna_names {
        write!(writer, "\t{name}_half_life")?;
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

        let (synth, rel_hl, cotx, prr) = match c.kinetics.as_ref() {
            Some(kin) => (
                clean_f32(kin.synthesis_rate),
                clean_f32(kin.relative_half_life),
                clean_f32(kin.cotx_splicing_eff),
                clean_f32(kin.pause_release_ratio),
            ),
            None => (0.0, 0.0, 0.0, 0.0),
        };

        write!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
            st.transcript_id,
            st.gene_id,
            chrom,
            c.strand.to_gtf_char(),
            num_exons,
            length,
            c.nascent_matched,
            synth,
            rel_hl,
            cotx,
            prr
        )?;

        for m in 0..nascent_names.len() {
            let v = c
                .kinetics
                .as_ref()
                .and_then(|k| k.per_sample_synthesis.get(m).copied())
                .map(clean_f32)
                .unwrap_or(0.0);
            write!(writer, "\t{v:.4}")?;
        }
        for s in 0..rna_names.len() {
            let v = c
                .kinetics
                .as_ref()
                .and_then(|k| k.per_sample_half_life.get(s).copied())
                .map(clean_f32)
                .unwrap_or(0.0);
            write!(writer, "\t{v:.4}")?;
        }
        writeln!(writer)?;
    }

    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CandidateTranscript, IsoformKineticMetrics, Strand};
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn write_kinetics_tsv_emits_canonical_sorted_schema_and_is_bit_deterministic() {
        let dir = TempDir::new().unwrap();
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", 100_000);
        reg.get_or_insert("chr2", 100_000);

        let tx_a = ScoredTranscript {
            candidate: CandidateTranscript {
                chrom_id: 1,
                start: 500,
                end: 1_500,
                strand: Strand::Minus,
                exons: vec![(500, 800), (1_200, 1_500)],
                introns: vec![(800, 1_200)],
                nascent_matched: true,
                kinetics: Some(IsoformKineticMetrics {
                    synthesis_rate: 2.5,
                    relative_half_life: 3.25,
                    cotx_splicing_eff: 0.9125,
                    pause_release_ratio: 0.42,
                    per_sample_synthesis: vec![2.0, 3.0],
                    per_sample_half_life: vec![3.0, 3.5],
                }),
                ..Default::default()
            },
            raw_logit: 2.0,
            adj_logit: 2.0,
            conf: 0.88,
            passed_cutoff: true,
            gene_id: "CONF.G2".into(),
            transcript_id: "CONF.G2.1".into(),
        };

        let tx_b = ScoredTranscript {
            candidate: CandidateTranscript {
                chrom_id: 0,
                start: 100,
                end: 600,
                strand: Strand::Plus,
                exons: vec![(100, 600)],
                introns: vec![],
                nascent_matched: false,
                kinetics: None,
                ..Default::default()
            },
            raw_logit: 1.5,
            adj_logit: 1.5,
            conf: 0.82,
            passed_cutoff: true,
            gene_id: "CONF.G1".into(),
            transcript_id: "CONF.G1.1".into(),
        };

        let tx_failed = ScoredTranscript {
            candidate: CandidateTranscript {
                chrom_id: 0,
                start: 2_000,
                end: 2_500,
                strand: Strand::Plus,
                exons: vec![(2_000, 2_500)],
                ..Default::default()
            },
            raw_logit: -2.0,
            adj_logit: -2.0,
            conf: 0.1,
            passed_cutoff: false,
            gene_id: "CONF.G3".into(),
            transcript_id: "CONF.G3.1".into(),
        };

        let rna_names = vec!["rnaA".to_string(), "rnaB".to_string()];
        let nasc_names = vec!["pro1".to_string(), "pro2".to_string()];

        let p1 = dir.path().join("a/out.kinetics.tsv");
        let p2 = dir.path().join("b/out.kinetics.tsv");

        write_kinetics_tsv(
            &p1,
            &[tx_a.clone(), tx_failed.clone(), tx_b.clone()],
            &reg,
            &rna_names,
            &nasc_names,
        )
        .unwrap();
        // Permuted input order must yield byte-for-byte identical file!
        write_kinetics_tsv(&p2, &[tx_b, tx_a, tx_failed], &reg, &rna_names, &nasc_names).unwrap();

        let bytes1 = fs::read(&p1).unwrap();
        let bytes2 = fs::read(&p2).unwrap();
        assert_eq!(
            bytes1, bytes2,
            "kinetics.tsv must be bit-deterministic across input orderings"
        );

        let text = String::from_utf8(bytes1).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3); // header + 2 passed transcripts (failed excluded)
        assert_eq!(
            lines[0],
            "transcript_id\tgene_id\tchrom\tstrand\tnum_exons\tlength\tnascent_matched\tsynthesis_rate\trelative_half_life\tcotx_splicing_eff\tpause_release_ratio\tpro1_synthesis\tpro2_synthesis\trnaA_half_life\trnaB_half_life"
        );
        // chr1 (CONF.G1.1) sorted before chr2 (CONF.G2.1)
        assert_eq!(
            lines[1],
            "CONF.G1.1\tCONF.G1\tchr1\t+\t1\t500\tfalse\t0.0000\t0.0000\t0.0000\t0.0000\t0.0000\t0.0000\t0.0000\t0.0000"
        );
        assert_eq!(
            lines[2],
            "CONF.G2.1\tCONF.G2\tchr2\t-\t2\t600\ttrue\t2.5000\t3.2500\t0.9125\t0.4200\t2.0000\t3.0000\t3.0000\t3.5000"
        );
    }
}
