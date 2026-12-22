use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::nn::{sigmoid, PathScorerNet};
use crate::score::features::{partition_candidates_loci, populate_locus_relative_features_group};
use crate::types::{
    CandidateTranscript, CohortCalibration, NascentTu, ScoredTranscript, Strand, StrandMode,
    TuClass, PATH_TOKEN_DIM,
};

const DIVERGENT_MAX_DIST_BP: u32 = 1000;
const DIVERGENT_TSS_OVERLAP_TOL_BP: u32 = 200;
const HIGH_COV_SNR_THRESHOLD: f32 = 20.0;
const HIGH_COV_MIN_ABS_COV: f32 = 20.0;
const MAX_HIGH_COV_BG_LOGIT_PENALTY: f32 = 2.5;
const MIN_STRATUM_SIZE: usize = 50;
pub const SE_MIN_TAU: f32 = 0.31;
const TWO_EXON_STRATUM_MIN_TAU: f32 = 0.19;
const TWO_EXON_SPLICED_MAX_TAU: f32 = 0.18;
const V8_TWO_EXON_STRATUM_MIN_TAU: f32 = 0.28;
const V8_TWO_EXON_SPLICED_MAX_TAU: f32 = 0.23;
const TWO_EXON_MDL_GUARD: f32 = -25.0;
const TWO_EXON_GUARD_MIN_COV: f32 = 1.0;

/// Scored and deterministically ID-assigned nascent transcription unit (`CONF.NG<idx>.1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoredNascentTu {
    pub tu: NascentTu,
    pub gene_id: String,
    pub transcript_id: String,
}

/// Recompute cohort-wide provisional TPM / FPKM / `cov_mean` across `candidates` and
/// refresh `global_features[0..2]` (`log1p(max_sample_tpm)`, `log1p(second_max_sample_tpm)`).
pub fn refresh_cohort_tpm_features(
    candidates: &mut [CandidateTranscript],
    calib: &CohortCalibration,
) {
    let n_rna = calib.num_rna();
    if n_rna == 0 || candidates.is_empty() {
        return;
    }

    let any_weights = candidates.iter().any(|c| !c.weights_per_sample.is_empty());
    if any_weights {
        let mut sum_w = vec![0.0_f64; n_rna];
        let mut sum_bp = vec![0.0_f64; n_rna];

        for c in candidates.iter() {
            let len_f = transcript_exonic_len(c) as f64;
            for s in 0..n_rna {
                let w = c.weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                if w.is_finite() {
                    sum_w[s] += w;
                    sum_bp[s] += w * len_f;
                }
            }
        }

        for c in candidates.iter_mut() {
            if c.weights_per_sample.is_empty() {
                continue;
            }
            let mut tpm_vec = vec![0.0_f32; n_rna];
            let mut tpm_sum = 0.0_f64;
            let mut cov_active_sum = 0.0_f64;
            let mut cov_active_cnt = 0_usize;
            let mut cov_all_sum = 0.0_f64;
            let mut fpkm_sum = 0.0_f64;

            for s in 0..n_rna {
                let w = c.weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                let w = if w.is_finite() { w } else { 0.0 };
                let p = c.present_prob_per_sample.get(s).copied().unwrap_or(0.0);
                let tpm = if sum_w[s] > 0.0 {
                    (w / sum_w[s]) * 1_000_000.0
                } else {
                    0.0
                };
                let mapped_bp = calib.rna.get(s).map(|r| r.mapped_bp).unwrap_or(0.0);
                let denom_bp = if mapped_bp > 0.0 {
                    mapped_bp
                } else {
                    sum_bp[s]
                };
                let fpkm = if denom_bp > 0.0 {
                    (w * 1_000_000_000.0) / denom_bp
                } else {
                    0.0
                };

                tpm_vec[s] = tpm as f32;
                tpm_sum += tpm;
                cov_all_sum += w;
                if p >= 0.5 {
                    cov_active_sum += w;
                    cov_active_cnt += 1;
                }
                fpkm_sum += fpkm;
            }

            let n_f = n_rna as f64;
            c.tpm_per_sample = tpm_vec;
            c.tpm_mean = (tpm_sum / n_f) as f32;
            c.cov_mean = if cov_active_cnt > 0 {
                (cov_active_sum / cov_active_cnt as f64) as f32
            } else {
                (cov_all_sum / n_f) as f32
            };
            c.fpkm = (fpkm_sum / n_f) as f32;
        }
    }

    for c in candidates.iter_mut() {
        let mut sorted: Vec<f32> = c
            .tpm_per_sample
            .iter()
            .copied()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let max_tpm = sorted.first().copied().unwrap_or(0.0);
        let second_tpm = sorted.get(1).copied().unwrap_or(0.0);
        c.global_features[0] = max_tpm.max(0.0).ln_1p();
        c.global_features[1] = if n_rna > 1 {
            second_tpm.max(0.0).ln_1p()
        } else {
            0.0
        };
    }
}

/// Lipton et al. (2014) Bayes Expected-F1 optimal threshold over non-guide probabilities.
pub fn bayes_expected_f1_threshold(probs: &[f32]) -> f32 {
    let mut clean: Vec<f32> = probs
        .iter()
        .copied()
        .filter(|p| p.is_finite())
        .map(|p| p.clamp(0.0, 1.0))
        .collect();
    if clean.is_empty() {
        return 0.50;
    }
    clean.sort_by(|a, b| b.total_cmp(a));
    let sum_p: f64 = clean.iter().map(|&p| p as f64).sum();
    if sum_p < 1.0 {
        return 0.50;
    }
    let alpha = 0.5_f64 + 0.5_f64 / (1.0_f64 + (sum_p / 128.0_f64).powi(2));
    let adj_sum_p = sum_p / alpha;
    let mut cum_p = 0.0_f64;
    let mut best_expected_f1 = 0.0_f64;
    for (idx, &p) in clean.iter().enumerate() {
        let k = (idx + 1) as f64;
        cum_p += p as f64;
        let ef1 = (2.0 * cum_p) / (k + adj_sum_p);
        if ef1 > best_expected_f1 {
            best_expected_f1 = ef1;
        }
    }
    ((best_expected_f1 * 0.5) as f32).clamp(0.15, 0.50)
}

/// Evaluate `PathScorerNet` jointly per connected locus, apply Empirical Bayes locus-noise
/// adjustment and Lipton Bayes Expected-F1 thresholding, sort deterministically, assign
/// deterministic gene/transcript IDs (`CONF.G<idx>.<t>`), and re-normalize post-cutoff TPM
/// across emitted transcripts so $\sum_t \text{TPM}_{t,s} = 10^6$.
pub fn score_candidates(
    mut candidates: Vec<CandidateTranscript>,
    net: &PathScorerNet,
    calib: &CohortCalibration,
) -> Vec<ScoredTranscript> {
    refresh_cohort_tpm_features(&mut candidates, calib);
    let groups = partition_candidates_loci(&candidates);
    for grp in &groups {
        populate_locus_relative_features_group(&mut candidates, grp);
    }

    let logits_per_group: Vec<Vec<(f32, f32)>> = if groups.len() >= 4 {
        groups
            .par_iter()
            .map(|grp| eval_locus_group(&candidates, grp, net))
            .collect()
    } else {
        groups
            .iter()
            .map(|grp| eval_locus_group(&candidates, grp, net))
            .collect()
    };

    let mut raw_and_scaled = vec![(0.0_f32, 0.0_f32); candidates.len()];
    for (grp, grp_logits) in groups.iter().zip(logits_per_group.iter()) {
        for (&ci, &pair) in grp.iter().zip(grp_logits.iter()) {
            raw_and_scaled[ci] = pair;
        }
    }

    let mut pre: Vec<(CandidateTranscript, f32, f32, f32, bool)> =
        Vec::with_capacity(candidates.len());
    for (c, (raw_logit, scaled_logit)) in candidates.into_iter().zip(raw_and_scaled) {
        let qualifies_high_cov_cap = if c.strand == Strand::Unstranded {
            false
        } else if !c.weights_per_sample.is_empty() && !calib.rna.is_empty() {
            let n_cmp = c.weights_per_sample.len().min(calib.rna.len());
            (0..n_cmp).any(|i| {
                let w = c.weights_per_sample[i];
                let p = c.present_prob_per_sample.get(i).copied().unwrap_or(0.0);
                let is_stranded_lib = calib.rna[i].strand_mode != StrandMode::Unstranded;
                let snr = w / calib.rna[i].mu_bg.max(0.05);
                is_stranded_lib
                    && p >= 0.5
                    && w.is_finite()
                    && w >= HIGH_COV_MIN_ABS_COV
                    && snr.is_finite()
                    && snr >= HIGH_COV_SNR_THRESHOLD
            })
        } else if c.weights_per_sample.is_empty() {
            let has_stranded_lib = calib.rna.is_empty()
                || calib
                    .rna
                    .iter()
                    .any(|r| r.strand_mode != StrandMode::Unstranded);
            let mean_mu_bg = if calib.rna.is_empty() {
                0.5_f32
            } else {
                calib.rna.iter().map(|r| r.mu_bg).sum::<f32>() / (calib.rna.len() as f32)
            };
            let snr = c.cov_mean / mean_mu_bg.max(0.05);
            has_stranded_lib
                && c.cov_mean.is_finite()
                && c.cov_mean >= HIGH_COV_MIN_ABS_COV
                && snr.is_finite()
                && snr >= HIGH_COV_SNR_THRESHOLD
        } else {
            (0..c.weights_per_sample.len()).any(|i| {
                let w = c.weights_per_sample[i];
                let p = c.present_prob_per_sample.get(i).copied().unwrap_or(0.0);
                let snr = w / 0.5;
                p >= 0.5
                    && w.is_finite()
                    && w >= HIGH_COV_MIN_ABS_COV
                    && snr.is_finite()
                    && snr >= HIGH_COV_SNR_THRESHOLD
            })
        };

        let raw_bg_penalty = if c.locus_bg_ratio.is_finite() {
            c.locus_bg_ratio.clamp(1.0, 1.0e9).ln()
        } else {
            0.0
        };
        let bg_penalty = if qualifies_high_cov_cap {
            raw_bg_penalty.min(MAX_HIGH_COV_BG_LOGIT_PENALTY)
        } else {
            raw_bg_penalty
        };
        let adj_logit = scaled_logit - bg_penalty;
        let p_present = sigmoid(adj_logit);
        let is_expressed_guide = is_expressed_guide_candidate(&c);
        pre.push((c, raw_logit, adj_logit, p_present, is_expressed_guide));
    }

    let mut non_guide_probs: Vec<f32> = Vec::new();
    let mut probs_1ex: Vec<f32> = Vec::new();
    let mut probs_2ex: Vec<f32> = Vec::new();
    for (c, _, _, p, is_guide) in &pre {
        if *is_guide {
            continue;
        }
        non_guide_probs.push(*p);
        if c.exons.len() <= 1 {
            probs_1ex.push(*p);
        } else if c.exons.len() == 2 {
            probs_2ex.push(*p);
        }
    }
    let tau_global = bayes_expected_f1_threshold(&non_guide_probs);
    let stratum_sum = |ps: &[f32]| -> f64 {
        ps.iter()
            .copied()
            .filter(|p| p.is_finite())
            .map(|p| p.clamp(0.0, 1.0) as f64)
            .sum()
    };
    // When PathScorerNet has a dedicated single-exon head (v8+), decouple tau_1ex via
    // Lipton Expected-F1 clamped to [SE_MIN_TAU, 0.75]. Legacy v6/v7 weights keep tau_1ex = tau_global
    // so noisy single-head 1ex pools never lower the SE bar.
    let tau_1ex = if net.has_se_head()
        && probs_1ex.len() >= MIN_STRATUM_SIZE
        && stratum_sum(&probs_1ex) >= 1.0
    {
        bayes_expected_f1_threshold(&probs_1ex).clamp(SE_MIN_TAU, 0.75)
    } else {
        tau_global
    };
    let tau_multi = tau_global;
    let two_ex_min_tau = if net.has_se_head() {
        V8_TWO_EXON_STRATUM_MIN_TAU
    } else {
        TWO_EXON_STRATUM_MIN_TAU
    };
    let two_ex_spliced_max_tau = if net.has_se_head() {
        V8_TWO_EXON_SPLICED_MAX_TAU
    } else {
        TWO_EXON_SPLICED_MAX_TAU
    };
    let tau_2ex = if probs_2ex.len() >= MIN_STRATUM_SIZE && stratum_sum(&probs_2ex) >= 1.0 {
        let base_2ex = bayes_expected_f1_threshold(&probs_2ex).max(two_ex_min_tau);
        if net.has_se_head() {
            base_2ex
        } else {
            base_2ex.min(tau_global)
        }
    } else {
        tau_global
    };

    let mut scored: Vec<ScoredTranscript> = pre
        .into_iter()
        .map(
            |(candidate, raw_logit, adj_logit, p_present, is_expressed_guide)| {
                let tau_c = match candidate.exons.len() {
                    0 | 1 => tau_1ex,
                    2 => {
                        if candidate.delta_mdl_on_removal < TWO_EXON_MDL_GUARD
                            && candidate.samples_active >= 1
                            && candidate.cov_mean >= TWO_EXON_GUARD_MIN_COV
                        {
                            tau_2ex.min(two_ex_spliced_max_tau)
                        } else {
                            tau_2ex
                        }
                    }
                    _ => tau_multi,
                };
                let passed_cutoff =
                    (p_present.is_finite() && p_present >= tau_c) || is_expressed_guide;
                let conf = if passed_cutoff && is_expressed_guide {
                    p_present.max(0.50)
                } else {
                    p_present
                };
                ScoredTranscript {
                    candidate,
                    raw_logit,
                    adj_logit,
                    conf,
                    passed_cutoff,
                    gene_id: String::new(),
                    transcript_id: String::new(),
                }
            },
        )
        .collect();

    sort_scored_deterministic(&mut scored);
    assign_gene_and_transcript_ids(&mut scored);
    renormalize_passed_tpm(&mut scored, calib);

    scored
}

/// Score, classify, link `paired_gene_id`, and assign deterministic `CONF.NG<idx>.1` IDs
/// for decoded nascent transcription units.
pub fn score_nascent_tus(
    mut tus: Vec<NascentTu>,
    mature_transcripts: &[ScoredTranscript],
) -> Vec<ScoredNascentTu> {
    for tu in &mut tus {
        if tu
            .paired_gene_id
            .as_deref()
            .is_some_and(|s| s.starts_with("MATURE_"))
        {
            tu.paired_gene_id = None;
        }
    }

    tus.sort_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
    });

    let active_mature: Vec<&ScoredTranscript> = mature_transcripts
        .iter()
        .filter(|st| st.passed_cutoff)
        .collect();

    if !active_mature.is_empty() {
        // Group active mature transcripts by chrom_id for fast lookup.
        let mut by_chrom: HashMap<usize, Vec<&ScoredTranscript>> = HashMap::new();
        for &m in &active_mature {
            by_chrom.entry(m.candidate.chrom_id).or_default().push(m);
        }

        let mut kept_tus = Vec::with_capacity(tus.len());
        for mut tu in tus {
            let tu_len = tu.end.saturating_sub(tu.start);
            if tu_len == 0 {
                continue;
            }

            if let Some(cands) = by_chrom.get(&tu.chrom_id) {
                let same_strand_mature_overlap = tu.strand != Strand::Unstranded
                    && cands.iter().any(|m| {
                        let mc = &m.candidate;
                        if mc.strand != tu.strand {
                            return false;
                        }
                        let exonic_ov: u32 = if mc.exons.is_empty() {
                            tu.end.min(mc.end).saturating_sub(tu.start.max(mc.start))
                        } else {
                            mc.exons
                                .iter()
                                .map(|&(es, ee)| tu.end.min(ee).saturating_sub(tu.start.max(es)))
                                .sum()
                        };
                        exonic_ov > 0 && (exonic_ov as f32 / tu_len as f32) >= 0.50
                    });
                if same_strand_mature_overlap {
                    continue;
                }

                let mut best_pair: Option<(u32, &str)> = None;
                let mut overlaps_opposite = false;
                let mut overlaps_any = false;

                for &m in cands {
                    let mc = &m.candidate;
                    if tu.start < mc.end && mc.start < tu.end {
                        overlaps_any = true;
                        if tu.strand != Strand::Unstranded
                            && mc.strand != Strand::Unstranded
                            && tu.strand != mc.strand
                        {
                            overlaps_opposite = true;
                        }
                    }

                    if let Some(dist) = divergent_prompt_tss_distance(&tu, mc) {
                        let gid = m.gene_id.as_str();
                        let replace = match best_pair {
                            None => true,
                            Some((best_d, best_gid)) => {
                                dist < best_d || (dist == best_d && gid < best_gid)
                            }
                        };
                        if replace {
                            best_pair = Some((dist, gid));
                        }
                    }
                }

                if let Some((_, gid)) = best_pair {
                    tu.paired_gene_id = Some(gid.to_string());
                    if matches!(
                        tu.tu_class,
                        TuClass::NascentTu | TuClass::IntergenicTu | TuClass::UnidirectionalErna
                    ) {
                        tu.tu_class = TuClass::DivergentPrompt;
                    }
                } else if tu.tu_class == TuClass::NascentTu {
                    if overlaps_opposite {
                        tu.tu_class = TuClass::AntisenseTu;
                    } else if !overlaps_any {
                        tu.tu_class = TuClass::IntergenicTu;
                    }
                }
            } else if tu.tu_class == TuClass::NascentTu {
                tu.tu_class = TuClass::IntergenicTu;
            }

            kept_tus.push(tu);
        }
        tus = kept_tus;
    } else {
        // N = 0 mode: detect divergent head-to-head opposite-strand pairs within 1 kb -> bidirectional_erna.
        let n = tus.len();
        let mut is_bidir = vec![false; n];
        for i in 0..n {
            if tus[i].strand == Strand::Unstranded {
                continue;
            }
            for j in (i + 1)..n {
                if tus[j].chrom_id != tus[i].chrom_id {
                    break;
                }
                if tus[j].start > tus[i].end.saturating_add(DIVERGENT_MAX_DIST_BP) {
                    break;
                }
                if is_divergent_erna_pair(&tus[i], &tus[j]) {
                    is_bidir[i] = true;
                    is_bidir[j] = true;
                }
            }
        }
        for (i, tu) in tus.iter_mut().enumerate() {
            if is_bidir[i] {
                if matches!(
                    tu.tu_class,
                    TuClass::NascentTu | TuClass::UnidirectionalErna | TuClass::IntergenicTu
                ) {
                    tu.tu_class = TuClass::BidirectionalErna;
                }
            } else if tu.tu_class == TuClass::NascentTu {
                tu.tu_class = TuClass::UnidirectionalErna;
            }
        }
    }

    tus.into_iter()
        .enumerate()
        .map(|(idx, tu)| {
            let g_num = idx + 1;
            ScoredNascentTu {
                tu,
                gene_id: format!("CONF.NG{g_num}"),
                transcript_id: format!("CONF.NG{g_num}.1"),
            }
        })
        .collect()
}

#[inline]
fn is_expressed_guide_candidate(candidate: &CandidateTranscript) -> bool {
    candidate.reference_id.is_some()
        && candidate.cov_mean >= 0.25
        && candidate.tpm_mean > 0.0
        && candidate.weights_per_sample.iter().any(|&w| w >= 0.25)
}

fn eval_locus_group(
    candidates: &[CandidateTranscript],
    grp: &[usize],
    net: &PathScorerNet,
) -> Vec<(f32, f32)> {
    let batch: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = grp
        .iter()
        .map(|&ci| {
            let c = &candidates[ci];
            (c.token_features.as_slice(), c.global_features.as_slice())
        })
        .collect();
    net.forward_locus_batch(&batch)
        .expect("PathScorerNet locus batch inference failed")
}

fn sort_scored_deterministic(scored: &mut [ScoredTranscript]) {
    scored.sort_by(|a, b| {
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
    });
}

fn assign_gene_and_transcript_ids(scored: &mut [ScoredTranscript]) {
    let passed_indices: Vec<usize> = scored
        .iter()
        .enumerate()
        .filter_map(|(i, st)| if st.passed_cutoff { Some(i) } else { None })
        .collect();
    let next_gene_idx = assign_ids_for_subset(scored, &passed_indices, 1);

    let failed_indices: Vec<usize> = scored
        .iter()
        .enumerate()
        .filter_map(|(i, st)| if !st.passed_cutoff { Some(i) } else { None })
        .collect();
    let _ = assign_ids_for_subset(scored, &failed_indices, next_gene_idx);
}

fn assign_ids_for_subset(
    scored: &mut [ScoredTranscript],
    indices: &[usize],
    start_gene_idx: usize,
) -> usize {
    let m = indices.len();
    if m == 0 {
        return start_gene_idx;
    }

    let mut parent: Vec<usize> = (0..m).collect();
    // Active sweep-line window grouped by (chrom_id, strand).
    let mut active: HashMap<(usize, Strand), Vec<usize>> = HashMap::new();

    for local_i in 0..m {
        let global_i = indices[local_i];
        let ci = &scored[global_i].candidate;
        let key = (ci.chrom_id, ci.strand);
        let bucket = active.entry(key).or_default();

        // Retain only prior transcripts whose span can still overlap `ci.start`.
        bucket.retain(|&prev_local| scored[indices[prev_local]].candidate.end > ci.start);

        for &prev_local in bucket.iter() {
            let cj = &scored[indices[prev_local]].candidate;
            if same_gene_overlap(ci, cj) {
                dsu_union(&mut parent, prev_local, local_i);
            }
        }
        bucket.push(local_i);
    }

    // Group members by DSU root preserving deterministic sorted order.
    let mut root_to_gene_idx: HashMap<usize, usize> = HashMap::new();
    let mut gene_tx_counts: Vec<usize> = Vec::new();
    let mut next_g = start_gene_idx;

    for local_i in 0..m {
        let root = dsu_find(&mut parent, local_i);
        let g_slot = match root_to_gene_idx.get(&root) {
            Some(&slot) => slot,
            None => {
                let slot = gene_tx_counts.len();
                root_to_gene_idx.insert(root, slot);
                gene_tx_counts.push(0);
                slot
            }
        };
        gene_tx_counts[g_slot] += 1;
        let g_num = next_g + g_slot;
        let t_num = gene_tx_counts[g_slot];
        let st = &mut scored[indices[local_i]];
        st.gene_id = format!("CONF.G{g_num}");
        st.transcript_id = format!("CONF.G{g_num}.{t_num}");
    }

    next_g += gene_tx_counts.len();
    next_g
}

/// Two sorted same-`(chrom_id, strand)` transcripts belong to the same gene if they share
/// any overlapping exon or any identical intron.
fn same_gene_overlap(a: &CandidateTranscript, b: &CandidateTranscript) -> bool {
    if a.exons.is_empty() || b.exons.is_empty() {
        return a.start < b.end && b.start < a.end;
    }

    // Two-pointer check over sorted exons
    let mut i = 0;
    let mut j = 0;
    while i < a.exons.len() && j < b.exons.len() {
        let (as_, ae) = a.exons[i];
        let (bs, be) = b.exons[j];
        if as_ < be && bs < ae {
            return true;
        }
        if ae <= bs {
            i += 1;
        } else {
            j += 1;
        }
    }

    // Two-pointer check over sorted introns
    if !a.introns.is_empty() && !b.introns.is_empty() {
        let mut ii = 0;
        let mut jj = 0;
        while ii < a.introns.len() && jj < b.introns.len() {
            match a.introns[ii].cmp(&b.introns[jj]) {
                std::cmp::Ordering::Equal => return true,
                std::cmp::Ordering::Less => ii += 1,
                std::cmp::Ordering::Greater => jj += 1,
            }
        }
    }

    false
}

fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn dsu_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

/// Re-normalize TPM across post-cutoff (`passed_cutoff == true`) transcripts so that
/// for every sample `s` with positive flow, $\sum_t \text{TPM}_{t,s} = 10^6$.
pub fn renormalize_passed_tpm(scored: &mut [ScoredTranscript], calib: &CohortCalibration) {
    let n_rna = calib.num_rna();
    if n_rna == 0 {
        return;
    }

    let any_weights = scored
        .iter()
        .any(|st| st.passed_cutoff && !st.candidate.weights_per_sample.is_empty());

    let mut sum_w = vec![0.0_f64; n_rna];
    let mut sum_bp = vec![0.0_f64; n_rna];
    let mut sum_tpm = vec![0.0_f64; n_rna];

    if any_weights {
        for st in scored.iter().filter(|st| st.passed_cutoff) {
            let c = &st.candidate;
            let len_f = transcript_exonic_len(c) as f64;
            for s in 0..n_rna {
                let w = c.weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                if w.is_finite() {
                    sum_w[s] += w;
                    sum_bp[s] += w * len_f;
                }
            }
        }

        for st in scored.iter_mut().filter(|st| st.passed_cutoff) {
            let c = &mut st.candidate;
            if c.weights_per_sample.is_empty() {
                continue;
            }
            let mut tpm_vec = vec![0.0_f32; n_rna];
            let mut tpm_total = 0.0_f64;
            let mut cov_active_total = 0.0_f64;
            let mut cov_active_cnt = 0_usize;
            let mut cov_all_total = 0.0_f64;
            let mut fpkm_total = 0.0_f64;

            for s in 0..n_rna {
                let w = c.weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                let w = if w.is_finite() { w } else { 0.0 };
                let p = c.present_prob_per_sample.get(s).copied().unwrap_or(0.0);
                let tpm = if sum_w[s] > 0.0 {
                    (w / sum_w[s]) * 1_000_000.0
                } else {
                    0.0
                };
                let mapped_bp = calib.rna.get(s).map(|r| r.mapped_bp).unwrap_or(0.0);
                let denom_bp = if mapped_bp > 0.0 {
                    mapped_bp
                } else {
                    sum_bp[s]
                };
                let fpkm = if denom_bp > 0.0 {
                    (w * 1_000_000_000.0) / denom_bp
                } else {
                    0.0
                };

                tpm_vec[s] = tpm as f32;
                tpm_total += tpm;
                cov_all_total += w;
                if p >= 0.5 {
                    cov_active_total += w;
                    cov_active_cnt += 1;
                }
                fpkm_total += fpkm;
            }

            let n_f = n_rna as f64;
            c.tpm_per_sample = tpm_vec;
            c.tpm_mean = (tpm_total / n_f) as f32;
            c.cov_mean = if cov_active_cnt > 0 {
                (cov_active_total / cov_active_cnt as f64) as f32
            } else {
                (cov_all_total / n_f) as f32
            };
            c.fpkm = (fpkm_total / n_f) as f32;
        }
    } else {
        // Fallback if weights_per_sample was empty but tpm_per_sample was populated directly
        for st in scored.iter().filter(|st| st.passed_cutoff) {
            for (s, sum_s) in sum_tpm.iter_mut().enumerate() {
                let v = st
                    .candidate
                    .tpm_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0) as f64;
                if v.is_finite() {
                    *sum_s += v;
                }
            }
        }
        for st in scored.iter_mut().filter(|st| st.passed_cutoff) {
            let c = &mut st.candidate;
            if c.tpm_per_sample.is_empty() {
                continue;
            }
            let mut tpm_total = 0.0_f64;
            for (slot, &sum_s) in c.tpm_per_sample.iter_mut().zip(sum_tpm.iter()) {
                let val = if sum_s > 0.0 {
                    ((*slot).max(0.0) as f64 / sum_s) * 1_000_000.0
                } else {
                    0.0
                };
                *slot = val as f32;
                tpm_total += val;
            }
            c.tpm_mean = (tpm_total / n_rna as f64) as f32;
        }
    }
}

#[inline]
fn transcript_exonic_len(c: &CandidateTranscript) -> u32 {
    if c.exons.is_empty() {
        c.end.saturating_sub(c.start)
    } else {
        c.exons.iter().map(|&(s, e)| e.saturating_sub(s)).sum()
    }
}

fn divergent_prompt_tss_distance(tu: &NascentTu, mature: &CandidateTranscript) -> Option<u32> {
    match (mature.strand, tu.strand) {
        (Strand::Plus, Strand::Minus) => {
            // Mature TSS at `mature.start`; divergent `-` TU TSS at `tu.end` upstream (<= mature.start).
            if tu.start < mature.start
                && tu.end <= mature.start.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP)
            {
                let dist = mature.start.abs_diff(tu.end);
                if dist <= DIVERGENT_MAX_DIST_BP {
                    return Some(dist);
                }
            }
            None
        }
        (Strand::Minus, Strand::Plus) => {
            // Mature TSS at `mature.end`; divergent `+` TU TSS at `tu.start` upstream (>= mature.end).
            if tu.end > mature.end
                && tu.start.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP) >= mature.end
            {
                let dist = tu.start.abs_diff(mature.end);
                if dist <= DIVERGENT_MAX_DIST_BP {
                    return Some(dist);
                }
            }
            None
        }
        _ => None,
    }
}

fn is_divergent_erna_pair(a: &NascentTu, b: &NascentTu) -> bool {
    if a.chrom_id != b.chrom_id {
        return false;
    }
    match (a.strand, b.strand) {
        (Strand::Minus, Strand::Plus) => {
            a.start < b.start
                && a.end <= b.start.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP)
                && b.start.abs_diff(a.end) <= DIVERGENT_MAX_DIST_BP
        }
        (Strand::Plus, Strand::Minus) => {
            b.start < a.start
                && b.end <= a.start.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP)
                && a.start.abs_diff(b.end) <= DIVERGENT_MAX_DIST_BP
        }
        _ => false,
    }
}
