//! Enhancer–Promoter (E–P) nascent co-variation regulatory linking (`<out>.ep_links.tsv`).
//!
//! Pairs non-mature regulatory nascent transcription units (`BidirectionalErna`,
//! `UnidirectionalErna`, `DivergentPrompt`, `AntisenseTu`) with active mature genes
//! (`passed_cutoff == true`) within `max_dist_bp` on the same chromosome, scoring each
//! candidate pair by cross-sample Pearson co-variation (when `M >= 2`), exponential
//! genomic distance decay `exp(-dist / 100_000)`, geometric mean activity, and NDR
//! bidirectional enhancement.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::output::gtf::ensure_parent_dir;
use crate::score::ScoredNascentTu;
use crate::types::{ChromRegistry, EpRegulatoryLink, ScoredTranscript, Strand, TuClass};

/// Default maximum enhancer–promoter linking distance (500 kb).
pub const DEFAULT_EP_MAX_DIST_BP: u32 = 500_000;
const EP_DISTANCE_DECAY_SCALE_BP: f64 = 100_000.0;

#[derive(Clone, Copy)]
struct MatureTargetEntry<'a> {
    tss: u32,
    st: &'a ScoredTranscript,
}

/// Infer enhancer–promoter regulatory links between regulatory nascent TUs and active
/// mature genes within `max_dist_bp` on the same chromosome.
///
/// Results are deterministically sorted by `(chrom_id, tu_tss, tu_transcript_id, -activity_score,
/// distance_bp, target_gene_id, target_transcript_id)`.
pub fn infer_ep_regulatory_links(
    tus: &[ScoredNascentTu],
    mature: &[ScoredTranscript],
    max_dist_bp: u32,
) -> Vec<EpRegulatoryLink> {
    if tus.is_empty() || mature.is_empty() {
        return Vec::new();
    }

    // Index active mature transcripts per chromosome sorted by TSS for O((T + M) log M + L) range queries.
    let mut targets_by_chrom: BTreeMap<usize, Vec<MatureTargetEntry<'_>>> = BTreeMap::new();
    for st in mature {
        if !st.passed_cutoff {
            continue;
        }
        let mc = &st.candidate;
        if mc.end <= mc.start {
            continue;
        }
        let tss = match mc.strand {
            Strand::Minus => mc.end,
            Strand::Plus | Strand::Unstranded => mc.start,
        };
        targets_by_chrom
            .entry(mc.chrom_id)
            .or_default()
            .push(MatureTargetEntry { tss, st });
    }
    if targets_by_chrom.is_empty() {
        return Vec::new();
    }
    for list in targets_by_chrom.values_mut() {
        list.sort_unstable_by(|a, b| {
            a.tss
                .cmp(&b.tss)
                .then_with(|| a.st.gene_id.cmp(&b.st.gene_id))
                .then_with(|| a.st.transcript_id.cmp(&b.st.transcript_id))
        });
    }

    let mut links: Vec<EpRegulatoryLink> = Vec::new();

    for snt in tus {
        let tu = &snt.tu;
        if !is_regulatory_tu_class(tu.tu_class) || tu.end <= tu.start {
            continue;
        }
        let Some(chrom_targets) = targets_by_chrom.get(&tu.chrom_id) else {
            continue;
        };

        let tu_tss = match tu.strand {
            Strand::Minus => tu.end,
            Strand::Plus | Strand::Unstranded => tu.start,
        };
        let lo = tu_tss.saturating_sub(max_dist_bp);
        let hi = tu_tss.saturating_add(max_dist_bp);
        let start_idx = chrom_targets.partition_point(|e| e.tss < lo);

        // Deduplicate multiple isoforms of the same target_gene_id by keeping the highest-scoring link.
        let mut best_per_gene: BTreeMap<&str, EpRegulatoryLink> = BTreeMap::new();

        for entry in &chrom_targets[start_idx..] {
            if entry.tss > hi {
                break;
            }
            let st = entry.st;
            let dist = tu_tss.abs_diff(entry.tss);
            if dist > max_dist_bp {
                continue;
            }

            let link = score_ep_pair(snt, st, tu_tss, entry.tss, dist);
            let gid = st.gene_id.as_str();
            let replace = match best_per_gene.get(gid) {
                None => true,
                Some(prev) => {
                    link.activity_score.total_cmp(&prev.activity_score).is_gt()
                        || (link.activity_score.total_cmp(&prev.activity_score).is_eq()
                            && (link.distance_bp < prev.distance_bp
                                || (link.distance_bp == prev.distance_bp
                                    && link.target_transcript_id < prev.target_transcript_id)))
                }
            };
            if replace {
                best_per_gene.insert(gid, link);
            }
        }

        links.extend(best_per_gene.into_values());
    }

    sort_ep_links_deterministic(&mut links);
    links
}

/// Write deterministically sorted `<out>.ep_links.tsv`.
pub fn write_ep_links_tsv(
    path: impl AsRef<Path>,
    links: &[EpRegulatoryLink],
    chrom_registry: &ChromRegistry,
) -> Result<()> {
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    let file = File::create(path)
        .with_context(|| format!("Failed to create E-P links TSV '{}'", path.display()))?;
    let mut writer = BufWriter::new(file);

    writeln!(
        writer,
        "tu_gene_id\ttu_transcript_id\ttu_class\ttarget_gene_id\ttarget_transcript_id\tchrom\ttu_tss\ttarget_tss\tdistance_bp\tcorr\tactivity_score\tn_samples"
    )?;

    let mut ordered: Vec<&EpRegulatoryLink> = links.iter().collect();
    ordered.sort_by(|a, b| cmp_ep_links(a, b));

    for link in ordered {
        let Some(chrom) = chrom_registry.name(link.chrom_id) else {
            bail!(
                "Chrom ID {} missing from ChromRegistry while writing '{}'",
                link.chrom_id,
                path.display()
            );
        };
        let corr = if link.corr.is_finite() {
            link.corr
        } else {
            0.0
        };
        let act = if link.activity_score.is_finite() {
            link.activity_score
        } else {
            0.0
        };
        writeln!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}",
            link.tu_gene_id,
            link.tu_transcript_id,
            link.tu_class.as_str(),
            link.target_gene_id,
            link.target_transcript_id,
            chrom,
            link.tu_tss,
            link.target_tss,
            link.distance_bp,
            corr,
            act,
            link.n_samples
        )?;
    }

    writer.flush()?;
    Ok(())
}

#[inline]
fn is_regulatory_tu_class(tu_class: TuClass) -> bool {
    matches!(
        tu_class,
        TuClass::BidirectionalErna
            | TuClass::UnidirectionalErna
            | TuClass::DivergentPrompt
            | TuClass::AntisenseTu
    )
}

fn score_ep_pair(
    snt: &ScoredNascentTu,
    st: &ScoredTranscript,
    tu_tss: u32,
    target_tss: u32,
    distance_bp: u32,
) -> EpRegulatoryLink {
    let tu = &snt.tu;
    let mc = &st.candidate;

    let (corr, n_samples, has_corr_info) = compute_matched_pearson(tu, mc);

    let tu_rate_raw = if tu.nascent_rate.is_finite() && tu.nascent_rate > 0.0 {
        tu.nascent_rate
    } else if !tu.per_sample_rate.is_empty() {
        let sum: f32 = tu
            .per_sample_rate
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        sum / (tu.per_sample_rate.len() as f32)
    } else {
        0.0
    };

    let target_rate_raw = if let Some(ref kin) = mc.kinetics {
        if kin.synthesis_rate.is_finite() && kin.synthesis_rate > 0.0 {
            kin.synthesis_rate
        } else if mc.nascent_rate.is_finite() && mc.nascent_rate > 0.0 {
            mc.nascent_rate
        } else {
            mc.tpm_mean.max(mc.cov_mean).max(0.0)
        }
    } else if mc.nascent_rate.is_finite() && mc.nascent_rate > 0.0 {
        mc.nascent_rate
    } else if mc.tpm_mean.is_finite() && mc.tpm_mean > 0.0 {
        mc.tpm_mean
    } else if mc.cov_mean.is_finite() && mc.cov_mean > 0.0 {
        mc.cov_mean
    } else {
        0.0
    };

    let tu_act = (tu_rate_raw.max(0.0) as f64).ln_1p();
    let target_act = (target_rate_raw.max(0.0) as f64).ln_1p();
    let geom_activity = (tu_act * target_act).sqrt().max(1e-4);

    let dist_decay = (-(distance_bp as f64) / EP_DISTANCE_DECAY_SCALE_BP).exp();

    let ndr_bonus = match tu.tu_class {
        TuClass::BidirectionalErna => {
            let sym = tu
                .ndr_meta
                .as_ref()
                .map(|m| m.symmetry_score.clamp(0.0, 1.0) as f64)
                .unwrap_or(0.5);
            1.25 + 0.25 * sym
        }
        TuClass::DivergentPrompt if tu.paired_gene_id.as_deref() == Some(st.gene_id.as_str()) => {
            1.35
        }
        _ => 1.0,
    };

    // Smooth, strictly monotonic correlation factor on [-1, 1]:
    // strongly rewards positively co-varying enhancer-promoter pairs and sharply downweights
    // anti-correlated pairs even when genomically closer.
    let corr_factor = if has_corr_info {
        let r = (corr as f64).clamp(-1.0, 1.0);
        if r >= 0.0 {
            0.20 + 0.80 * r
        } else {
            0.20 * (1.0 + r).max(0.0).powi(2)
        }
    } else {
        1.0
    };

    let activity_score = (geom_activity * dist_decay * ndr_bonus * corr_factor) as f32;

    EpRegulatoryLink {
        tu_gene_id: snt.gene_id.clone(),
        tu_transcript_id: snt.transcript_id.clone(),
        tu_class: tu.tu_class,
        target_gene_id: st.gene_id.clone(),
        target_transcript_id: st.transcript_id.clone(),
        chrom_id: tu.chrom_id,
        tu_tss,
        target_tss,
        distance_bp,
        corr,
        activity_score,
        n_samples,
    }
}

fn compute_matched_pearson(
    tu: &crate::types::NascentTu,
    mc: &crate::types::CandidateTranscript,
) -> (f32, usize, bool) {
    let m = tu.per_sample_rate.len();
    if m < 2 {
        return (0.0, m.max(1), false);
    }

    // Priority: (1) coupled isoform synthesis rates, (2) per-sample TPM, (3) per-sample weights.
    let target_series: Option<&[f32]> = mc
        .kinetics
        .as_ref()
        .map(|k| k.per_sample_synthesis.as_slice())
        .filter(|s| s.len() == m && s.iter().any(|&v| v.is_finite() && v > 0.0))
        .or_else(|| {
            let s = mc.tpm_per_sample.as_slice();
            if s.len() == m && s.iter().any(|&v| v.is_finite() && v > 0.0) {
                Some(s)
            } else {
                None
            }
        })
        .or_else(|| {
            let s = mc.weights_per_sample.as_slice();
            if s.len() == m && s.iter().any(|&v| v.is_finite() && v > 0.0) {
                Some(s)
            } else {
                None
            }
        });

    let Some(ys) = target_series else {
        return (0.0, 1, false);
    };

    let mut xs_clean = Vec::with_capacity(m);
    let mut ys_clean = Vec::with_capacity(m);
    for (&x, &y) in tu.per_sample_rate.iter().zip(ys.iter()) {
        if x.is_finite() && y.is_finite() {
            xs_clean.push(x as f64);
            ys_clean.push(y as f64);
        }
    }
    let k = xs_clean.len();
    if k < 2 {
        return (0.0, k.max(1), false);
    }

    let mean_x = xs_clean.iter().sum::<f64>() / (k as f64);
    let mean_y = ys_clean.iter().sum::<f64>() / (k as f64);
    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;
    for (&x, &y) in xs_clean.iter().zip(ys_clean.iter()) {
        let dx = x - mean_x;
        let dy = y - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }

    let denom = (var_x * var_y).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        return (0.0, k, false);
    }
    let r = (cov / denom).clamp(-1.0, 1.0) as f32;
    (r, k, true)
}

#[inline]
fn cmp_ep_links(a: &EpRegulatoryLink, b: &EpRegulatoryLink) -> std::cmp::Ordering {
    a.chrom_id
        .cmp(&b.chrom_id)
        .then_with(|| a.tu_tss.cmp(&b.tu_tss))
        .then_with(|| a.tu_transcript_id.cmp(&b.tu_transcript_id))
        .then_with(|| b.activity_score.total_cmp(&a.activity_score))
        .then_with(|| a.distance_bp.cmp(&b.distance_bp))
        .then_with(|| a.target_gene_id.cmp(&b.target_gene_id))
        .then_with(|| a.target_transcript_id.cmp(&b.target_transcript_id))
}

fn sort_ep_links_deterministic(links: &mut [EpRegulatoryLink]) {
    links.sort_by(cmp_ep_links);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CandidateTranscript, IsoformKineticMetrics, NascentTu, NdrTuMeta};
    use std::fs;
    use tempfile::TempDir;

    #[allow(clippy::too_many_arguments)]
    fn mk_mature_gene(
        chrom_id: usize,
        start: u32,
        end: u32,
        strand: Strand,
        gene_id: &str,
        tx_id: &str,
        passed_cutoff: bool,
        tpm_per_sample: Vec<f32>,
        synth_per_sample: Option<Vec<f32>>,
    ) -> ScoredTranscript {
        let tpm_mean = if tpm_per_sample.is_empty() {
            0.0
        } else {
            tpm_per_sample.iter().sum::<f32>() / (tpm_per_sample.len() as f32)
        };
        let kinetics = synth_per_sample.map(|per_sample_synthesis| {
            let synthesis_rate = per_sample_synthesis.iter().sum::<f32>()
                / (per_sample_synthesis.len().max(1) as f32);
            IsoformKineticMetrics {
                synthesis_rate,
                per_sample_synthesis,
                ..Default::default()
            }
        });
        ScoredTranscript {
            candidate: CandidateTranscript {
                chrom_id,
                start,
                end,
                strand,
                exons: vec![(start, end)],
                tpm_per_sample,
                tpm_mean,
                cov_mean: tpm_mean * 0.5,
                nascent_rate: 4.0,
                kinetics,
                ..Default::default()
            },
            raw_logit: 2.5,
            adj_logit: 2.5,
            conf: 0.92,
            passed_cutoff,
            gene_id: gene_id.to_string(),
            transcript_id: tx_id.to_string(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_reg_tu(
        chrom_id: usize,
        start: u32,
        end: u32,
        strand: Strand,
        tu_class: TuClass,
        gene_id: &str,
        per_sample_rate: Vec<f32>,
        symmetry_score: f32,
    ) -> ScoredNascentTu {
        let mean_rate = if per_sample_rate.is_empty() {
            0.0
        } else {
            per_sample_rate.iter().sum::<f32>() / (per_sample_rate.len() as f32)
        };
        ScoredNascentTu {
            tu: NascentTu {
                chrom_id,
                start,
                end,
                strand,
                tu_class,
                nascent_rate: mean_rate,
                pause_index: 3.0,
                ttz_end: Some(end),
                conf: 0.90,
                paired_gene_id: None,
                per_sample_rate,
                per_sample_prob: vec![0.95; 4],
                samples_active: 4,
                ndr_meta: Some(NdrTuMeta {
                    ndr_center: Some(start),
                    ndr_width: 200,
                    is_paused_only: false,
                    ttz_start: None,
                    paired_arm_id: None,
                    symmetry_score,
                }),
            },
            gene_id: gene_id.to_string(),
            transcript_id: format!("{gene_id}.1"),
        }
    }

    #[test]
    fn ep_links_ranks_covarying_enhancer_above_closer_anticorrelated_enhancer_and_writes_tsv() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 2_000_000);

        // Target mature gene G1 at TSS = 500_000 with 4-sample nascent synthesis profile [1, 3, 6, 10]
        let g1 = mk_mature_gene(
            chr1,
            500_000,
            515_000,
            Strand::Plus,
            "CONF.G1",
            "CONF.G1.1",
            true,
            vec![10.0, 30.0, 60.0, 100.0],
            Some(vec![1.0, 3.0, 6.0, 10.0]),
        );
        // Second isoform of G1 (lower expression) -> should be deduplicated per target_gene_id
        let g1_iso2 = mk_mature_gene(
            chr1,
            500_500,
            515_000,
            Strand::Plus,
            "CONF.G1",
            "CONF.G1.2",
            true,
            vec![2.0, 6.0, 12.0, 20.0],
            Some(vec![0.2, 0.6, 1.2, 2.0]),
        );
        // Rejected decoy gene (passed_cutoff == false) -> MUST be excluded!
        let decoy = mk_mature_gene(
            chr1,
            505_000,
            510_000,
            Strand::Plus,
            "CONF.G2",
            "CONF.G2.1",
            false,
            vec![10.0, 30.0, 60.0, 100.0],
            Some(vec![1.0, 3.0, 6.0, 10.0]),
        );
        // Too-distant gene (> 500 kb away at 1_200_000) -> MUST be excluded!
        let too_far = mk_mature_gene(
            chr1,
            1_200_000,
            1_210_000,
            Strand::Plus,
            "CONF.G3",
            "CONF.G3.1",
            true,
            vec![10.0, 30.0, 60.0, 100.0],
            Some(vec![1.0, 3.0, 6.0, 10.0]),
        );

        // Enhancer A (anti-correlated r ~ -0.98) VERY CLOSE to G1 (distance = 10 kb, TSS = 510_000)
        let enh_anticorr = mk_reg_tu(
            chr1,
            510_000,
            510_800,
            Strand::Plus,
            TuClass::BidirectionalErna,
            "CONF.NG1",
            vec![10.0, 7.0, 3.5, 1.0],
            0.9,
        );
        // Enhancer B (strongly co-varying r ~ +0.998) FARTHER from G1 (distance = 120 kb, TSS = 620_000)
        let enh_covary = mk_reg_tu(
            chr1,
            620_000,
            620_800,
            Strand::Plus,
            TuClass::BidirectionalErna,
            "CONF.NG2",
            vec![1.1, 2.9, 6.2, 9.9],
            0.9,
        );
        // Non-regulatory NascentTu -> MUST be excluded from E-P linking!
        let non_reg = mk_reg_tu(
            chr1,
            502_000,
            508_000,
            Strand::Plus,
            TuClass::NascentTu,
            "CONF.NG3",
            vec![1.0, 3.0, 6.0, 10.0],
            0.0,
        );

        let links = infer_ep_regulatory_links(
            &[enh_covary.clone(), enh_anticorr.clone(), non_reg],
            &[too_far, decoy, g1_iso2, g1],
            DEFAULT_EP_MAX_DIST_BP,
        );

        // Only 2 links: (NG1 -> G1) and (NG2 -> G1); decoy, too_far, non_reg, and G1.2 duplicate excluded!
        assert_eq!(links.len(), 2, "got links: {links:?}");
        let link_anti = links.iter().find(|l| l.tu_gene_id == "CONF.NG1").unwrap();
        let link_cov = links.iter().find(|l| l.tu_gene_id == "CONF.NG2").unwrap();

        assert!(
            link_cov.corr > 0.99,
            "expected co-varying corr > 0.99, got {}",
            link_cov.corr
        );
        assert!(
            link_anti.corr < -0.95,
            "expected anti-correlated corr < -0.95, got {}",
            link_anti.corr
        );
        assert_eq!(link_cov.distance_bp, 120_000);
        assert_eq!(link_anti.distance_bp, 10_000);
        assert_eq!(link_cov.n_samples, 4);
        assert!(
            link_cov.activity_score > link_anti.activity_score * 5.0,
            "co-varying enhancer (score={}) must decisively outrank closer anti-correlated enhancer (score={})",
            link_cov.activity_score,
            link_anti.activity_score
        );

        // Also test single enhancer ranking two target genes directly in output order:
        // Target_near (15 kb, r < -0.95) vs Target_far (100 kb, r > 0.99) -> Target_far MUST appear first!
        let target_near_anti = mk_mature_gene(
            chr1,
            605_000,
            610_000,
            Strand::Plus,
            "CONF.G_ANTI",
            "CONF.G_ANTI.1",
            true,
            vec![100.0, 70.0, 35.0, 10.0],
            None,
        );
        let target_far_cov = mk_mature_gene(
            chr1,
            520_000,
            530_000,
            Strand::Plus,
            "CONF.G_COV",
            "CONF.G_COV.1",
            true,
            vec![10.0, 30.0, 60.0, 100.0],
            None,
        );
        let ranked = infer_ep_regulatory_links(
            &[enh_covary],
            &[target_near_anti, target_far_cov],
            DEFAULT_EP_MAX_DIST_BP,
        );
        assert_eq!(ranked.len(), 2);
        assert_eq!(
            ranked[0].target_gene_id, "CONF.G_COV",
            "co-varying target must rank first ahead of closer anti-correlated target; got {ranked:?}"
        );
        assert_eq!(ranked[1].target_gene_id, "CONF.G_ANTI");
        assert!(ranked[0].activity_score > ranked[1].activity_score);

        // Deterministic TSV emission regardless of input slice order
        let dir = TempDir::new().unwrap();
        let p1 = dir.path().join("ep1.ep_links.tsv");
        let p2 = dir.path().join("ep2.ep_links.tsv");
        let mut links_rev = links.clone();
        links_rev.reverse();
        write_ep_links_tsv(&p1, &links, &reg).unwrap();
        write_ep_links_tsv(&p2, &links_rev, &reg).unwrap();

        let t1 = fs::read_to_string(&p1).unwrap();
        let t2 = fs::read_to_string(&p2).unwrap();
        assert_eq!(
            t1, t2,
            "ep_links.tsv must be byte-identical regardless of input order"
        );
        let rows: Vec<&str> = t1.lines().collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(
            rows[0],
            "tu_gene_id\ttu_transcript_id\ttu_class\ttarget_gene_id\ttarget_transcript_id\tchrom\ttu_tss\ttarget_tss\tdistance_bp\tcorr\tactivity_score\tn_samples"
        );
        assert_eq!(rows[1].split('\t').count(), 12);
    }

    #[test]
    fn ep_links_single_sample_uses_distance_decay_and_bidirectional_ndr_bonus() {
        let g1 = mk_mature_gene(
            0,
            100_000,
            105_000,
            Strand::Plus,
            "CONF.G1",
            "CONF.G1.1",
            true,
            vec![50.0],
            None,
        );
        let bidir = mk_reg_tu(
            0,
            120_000,
            120_600,
            Strand::Plus,
            TuClass::BidirectionalErna,
            "CONF.NG1",
            vec![3.0],
            0.95,
        );
        let unidir = mk_reg_tu(
            0,
            120_000,
            120_600,
            Strand::Plus,
            TuClass::UnidirectionalErna,
            "CONF.NG2",
            vec![3.0],
            0.0,
        );
        let links = infer_ep_regulatory_links(&[bidir, unidir], &[g1], DEFAULT_EP_MAX_DIST_BP);
        assert_eq!(links.len(), 2);
        let l_bi = links.iter().find(|l| l.tu_gene_id == "CONF.NG1").unwrap();
        let l_uni = links.iter().find(|l| l.tu_gene_id == "CONF.NG2").unwrap();
        assert_eq!(l_bi.n_samples, 1);
        assert_eq!(l_bi.corr, 0.0);
        assert!(
            l_bi.activity_score > l_uni.activity_score,
            "bidirectional NDR eRNA must outscore identical-distance unidirectional eRNA in M=1 mode"
        );
    }
}
