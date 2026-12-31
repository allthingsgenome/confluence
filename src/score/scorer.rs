use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::nn::{sigmoid, PathScorerNet, LOCUS_MAX_KEYS, PATH_GLOBAL_DIM_FULL};
use crate::score::features::{
    compute_locus_pair_relations, compute_locus_pair_relations_subset,
    is_contiguous_intron_subchain, partition_candidates_loci,
    populate_locus_relative_features_group,
};
use crate::types::{
    CandidateTranscript, CohortCalibration, NascentTu, ScoredTranscript, Strand, StrandMode,
    TuClass, PATH_TOKEN_DIM,
};

const DIVERGENT_MAX_DIST_BP: u32 = 1000;
const DIVERGENT_PROMPT_UPSTREAM_BP: u32 = 2000;
const DIVERGENT_TSS_OVERLAP_TOL_BP: u32 = 200;
const LONG_GENE_BODY_MIN_BP: u32 = 3000;
const HIGH_COV_SNR_THRESHOLD: f32 = 20.0;
const HIGH_COV_MIN_ABS_COV: f32 = 20.0;
const MAX_HIGH_COV_BG_LOGIT_PENALTY: f32 = 2.5;
const MIN_STRATUM_SIZE: usize = 50;
pub const SE_MIN_TAU: f32 = 0.32;
pub const SE_MIN_TAU_UNIFIED: f32 = 0.10;
pub const BAYES_EF1_ALPHA: f64 = 0.50;
/// Genome-wide multi-exon prevalence scale for calibrated unified `PathScorerNet` probabilities
/// under Lipton et al. (2014) Bayes Expected-F1 without post-hoc `residual_cal` offsets.
pub const BAYES_EF1_ALPHA_UNIFIED: f64 = 0.19;
/// Standalone `--long` multi-exon prevalence scale for Empirical-Bayes calibrated unified
/// `PathScorerNet` probabilities.
pub const BAYES_EF1_ALPHA_UNIFIED_PURE_LR: f64 = 0.20;
/// Decoupled single-exon prevalence scale for the unified `PathScorerNet` SE head so SE
/// calibration stays strictly independent of ME operating-point tuning.
pub const BAYES_EF1_ALPHA_UNIFIED_SE: f64 = 0.13;
const UNIFIED_MIN_TAU: f32 = 0.08;
const UNIFIED_PURE_LR_MIN_TAU: f32 = 0.10;
const UNIFIED_SE_CALC_MIN_TAU: f32 = 0.06;

// Standalone `--long` Empirical Bayes locus-depth calibration constants (strictly gated on
// `calib.is_pure_long_read()`; short-read and hybrid paths never touch these).
const PURE_LR_SPARSE_LOCUS_DEPTH: f32 = 6.0;
const PURE_LR_CLEAN_LOG_COEFF: f32 = 0.65;
const PURE_LR_CLEAN_LOG_SCALE: f32 = 10.0;
const PURE_LR_NOISY_LIN_COEFF: f32 = 0.044;
const PURE_LR_NOISY_QUAD_KD: f32 = 55.0;
const PURE_LR_BG_LAMBDA: f32 = 2.25;
const PURE_LR_SUB_EPS: f32 = 0.38;
const PURE_LR_SUB_LAMBDA: f32 = 2.00;
const PURE_LR_SUB_DAMP_SCALE: f32 = 0.08;
const PURE_LR_LRS_GAP_LAMBDA: f32 = 1.60;
const PURE_LR_SS_CLIP_TOL_BP: u32 = 25;
const PURE_LR_SS_CLIP_MAX_REL: f32 = 0.60;
const PURE_LR_SS_CLIP_LAMBDA: f32 = 5.50;
const PURE_LR_MICRO_SHIFT_TOL_BP: u32 = 12;
const PURE_LR_SHIFT_NON3N_MAX_REL: f32 = 0.06;
const PURE_LR_SHIFT_NON3N_LAMBDA: f32 = 3.50;
const PURE_LR_SHIFT_3N_MAX_REL: f32 = 0.025;
const PURE_LR_SHIFT_3N_LAMBDA: f32 = 3.00;
// Opposite-strand cDNA RT/alignment shadow penalty (gated on `sev > 0`, `opp_cov >= 100`,
// and `< 2%` antisense-to-sense ratio so genuine human antisense lncRNAs stay 100% protected).
const PURE_LR_OPP_SHADOW_MIN_COV: f32 = 100.0;
const PURE_LR_OPP_SHADOW_MAX_REL: f32 = 0.02;
const PURE_LR_OPP_SHADOW_COEFF: f32 = 0.020;
const PURE_LR_OPP_SHADOW_LAMBDA: f32 = 3.20;
// Exon-internal RT template-switching deletion ("cryptic exitron") penalty (gated strictly on
// noisy ONT `sev > 0`, `!is_guide`, intron <= 1000 bp strictly interior (>= 10 bp margin) to an
// exon of a >= 25-read sibling at < 10% relative abundance; clean HiFi & `-G` guides incur 0).
const PURE_LR_RT_DEL_MIN_PARENT: f32 = 25.0;
const PURE_LR_RT_DEL_MAX_REL: f32 = 0.10;
const PURE_LR_RT_DEL_MAX_INTRON_BP: u32 = 1000;
const PURE_LR_RT_DEL_EXON_MARGIN_BP: u32 = 10;
const PURE_LR_RT_DEL_COEFF: f32 = 0.30;
const PURE_LR_RT_DEL_LAMBDA: f32 = 3.80;
// Locus-local Bayesian prior for unannotated candidates inside annotated `-G` gene loci
// (strictly zero when `!locus_has_expressed_guide && !locus_overlaps_guide`, preserving 100%
// exact de novo sensitivity on unannotated/masked novel genes such as `tusco_novel`).
const PURE_LR_GUIDED_LOW_COV_LAMBDA_CLEAN: f32 = 1.45;
const PURE_LR_GUIDED_LOW_COV_LAMBDA_NOISY_ADD: f32 = 1.05;
const PURE_LR_GUIDED_REF_COV_CLEAN: f32 = 4.0;
const PURE_LR_GUIDED_REF_COV_NOISY_ADD: f32 = 5.0;
const PURE_LR_GUIDED_REL_LAMBDA_CLEAN: f32 = 1.25;
const PURE_LR_GUIDED_REL_LAMBDA_NOISY_ADD: f32 = 0.95;
const PURE_LR_GUIDED_REL_COEFF_CLEAN: f32 = 0.010;
const PURE_LR_GUIDED_REL_COEFF_NOISY_ADD: f32 = 0.085;
const PURE_LR_GUIDED_SUB_BASE: f32 = 2.50;
const PURE_LR_GUIDED_SUB_LAMBDA: f32 = 3.00;
const PURE_LR_GUIDED_SUB_DAMP_CLEAN: f32 = 0.30;
const PURE_LR_GUIDED_SUB_DAMP_NOISY_ADD: f32 = 0.30;
const PURE_LR_GUIDED_SS_CLIP_PENALTY: f32 = 6.00;
const PURE_LR_GUIDED_UNPHASED_LAMBDA: f32 = 2.20;
const PURE_LR_GUIDED_OV_LOW_COV_LAMBDA_CLEAN: f32 = 2.10;
const PURE_LR_GUIDED_OV_LOW_COV_LAMBDA_NOISY_ADD: f32 = 0.60;
const PURE_LR_GUIDED_OV_REF_COV_CLEAN: f32 = 4.5;
const PURE_LR_GUIDED_OV_REF_COV_NOISY_ADD: f32 = 2.5;
const PURE_LR_GUIDED_NOVEL_MAP_TAU: f32 = 0.50;
const PURE_LR_IRREPLACEABLE_DMDL: f32 = -200.0;
const PURE_LR_IRREPLACEABLE_MIN_INTRONS: usize = 7;
const PURE_LR_IRREPLACEABLE_STRONG_DMDL: f32 = -800.0;
const PURE_LR_IRREPLACEABLE_STRONG_MIN_COV: f32 = 25.0;
const PURE_LR_IRREPLACEABLE_STRONG_MIN_INTRONS: usize = 5;
const PURE_LR_TRUNC_EXON_PROTRUDE_TOL_BP: u32 = 50;
const TWO_EXON_STRATUM_MIN_TAU: f32 = 0.19;
const TWO_EXON_SPLICED_MAX_TAU: f32 = 0.18;
const DUAL_HEAD_TWO_EXON_STRATUM_MIN_TAU: f32 = 0.28;
const DUAL_HEAD_TWO_EXON_SPLICED_MAX_TAU: f32 = 0.23;
const UNIFIED_TWO_EXON_STRATUM_MIN_TAU: f32 = 0.15;
const UNIFIED_TWO_EXON_SPLICED_MAX_TAU: f32 = 0.14;
const UNIFIED_TWO_EXON_TAU_MULT: f32 = 1.50;
const UNIFIED_TWO_EXON_GUARD_MULT: f32 = 1.40;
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
    let n_rna = if calib.num_rna() > 0 {
        calib.num_rna()
    } else if calib.is_pure_long_read() {
        candidates
            .iter()
            .map(|c| c.weights_per_sample.len().max(c.tpm_per_sample.len()))
            .max()
            .unwrap_or(0)
            .max(calib.long_reads.len())
            .max(1)
    } else {
        0
    };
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

fn bayes_expected_f1_threshold_clamped(
    probs: &[f32],
    alpha: f64,
    min_tau: f32,
    max_tau: f32,
) -> f32 {
    let mut clean: Vec<f32> = probs
        .iter()
        .copied()
        .filter(|p| p.is_finite())
        .map(|p| p.clamp(0.0, 1.0))
        .collect();
    if clean.is_empty() {
        return max_tau;
    }
    clean.sort_by(|a, b| b.total_cmp(a));
    let sum_p: f64 = clean.iter().map(|&p| p as f64).sum();
    if sum_p < 1.0 {
        return max_tau;
    }
    let alpha_eff = if alpha.is_finite() {
        alpha.clamp(0.1, 2.0)
    } else {
        1.0
    };
    let adj_sum_p = sum_p / alpha_eff;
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
    ((best_expected_f1 * 0.5) as f32).clamp(min_tau, max_tau)
}

/// Lipton et al. (2014) Bayes Expected-F1 optimal threshold over non-guide probabilities
/// with explicit prevalence-scaling parameter `alpha`.
pub fn bayes_expected_f1_threshold_with_alpha(probs: &[f32], alpha: f64) -> f32 {
    bayes_expected_f1_threshold_clamped(probs, alpha, 0.15, 0.50)
}

/// Lipton et al. (2014) Bayes Expected-F1 optimal threshold over non-guide probabilities
/// using adaptive prevalence scaling (for narrower single/dual-head checkpoints).
pub fn bayes_expected_f1_threshold(probs: &[f32]) -> f32 {
    let sum_p: f64 = probs
        .iter()
        .copied()
        .filter(|p| p.is_finite())
        .map(|p| p.clamp(0.0, 1.0) as f64)
        .sum();
    if sum_p < 1.0 {
        return 0.50;
    }
    let alpha = 0.5_f64 + 0.5_f64 / (1.0_f64 + (sum_p / 128.0_f64).powi(2));
    bayes_expected_f1_threshold_with_alpha(probs, alpha)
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

    // For legacy 36-dim PathScorerNet + residual_cal weights (which lack explicit depth-normalized
    // global features g[36..40] and were trained only at 100% depth), project raw canonical junction
    // read counts (tok[7]) and low-count overhang entropy (tok[8]) to reference depth ONLY during
    // inference, restoring exact raw token_features immediately afterward so #!feat stays bit-exact.
    // Strictly a no-op at normal/deep cohorts (low_depth_deficit == 0.0) and on v2.0 48-dim weights.
    let depth_deficit = calib.low_depth_deficit();
    let shallow_alpha = calib.low_depth_alpha();
    let apply_legacy_low_depth_proj =
        depth_deficit > 0.0 && !net.is_unified() && net.global_dim() <= PATH_GLOBAL_DIM_FULL;
    let saved_raw_tokens: Vec<Option<Vec<[f32; PATH_TOKEN_DIM]>>> = if apply_legacy_low_depth_proj {
        let junc_scale = (depth_deficit * 0.85).exp().clamp(1.0, 25.0);
        candidates
            .iter_mut()
            .map(|c| {
                let k = c.token_features.len();
                if k < 2 {
                    return None;
                }
                let has_fasta = c.global_features[18] >= 0.5;
                let orig = c.token_features.clone();
                for tok in c.token_features.iter_mut().take(k - 1) {
                    let canon_ok = !has_fasta || tok[9] >= 0.5;
                    if canon_ok && tok[7].is_finite() && tok[7] > 0.0 {
                        let j_raw = tok[7].exp_m1().max(0.0);
                        tok[7] = (j_raw * junc_scale).ln_1p();
                        if j_raw >= 1.0 && tok[8].is_finite() {
                            let ent_floor = ((0.30 + 0.08 * (j_raw - 1.0).clamp(0.0, 3.0))
                                * shallow_alpha)
                                .min(0.55);
                            tok[8] = tok[8].max(ent_floor);
                        }
                    }
                }
                Some(orig)
            })
            .collect()
    } else {
        Vec::new()
    };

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

    let is_pure_lr = calib.is_pure_long_read();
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
        let is_expressed_guide = is_expressed_guide_candidate(&c, is_pure_lr);
        pre.push((c, raw_logit, adj_logit, p_present, is_expressed_guide));
    }

    let is_legacy_rescal_net = !net.is_unified()
        && net.global_dim() >= PATH_GLOBAL_DIM_FULL
        && net.has_se_head()
        && net.has_pair_bias();
    if is_legacy_rescal_net {
        crate::score::residual_cal::apply_residual_calibration_pre(&mut pre);
    }

    // Standalone `--long` Empirical Bayes locus-depth calibration & sub-chain fragment guard
    // (strictly gated on `calib.is_pure_long_read()`; short-read and hybrid are 100% untouched).
    let in_expressed_guide_locus: Vec<bool> = if is_pure_lr {
        apply_pure_long_read_locus_calibration(&mut pre, &groups, calib)
    } else {
        Vec::new()
    };

    if !saved_raw_tokens.is_empty() {
        for ((c, _, _, _, _), raw_opt) in pre.iter_mut().zip(saved_raw_tokens) {
            if let Some(raw) = raw_opt {
                c.token_features = raw;
            }
        }
    }

    let mut non_guide_probs: Vec<f32> = Vec::new();
    let mut probs_me: Vec<f32> = Vec::new();
    let mut probs_1ex: Vec<f32> = Vec::new();
    let mut probs_2ex: Vec<f32> = Vec::new();
    for (c, _, _, p, is_guide) in &pre {
        if *is_guide {
            continue;
        }
        non_guide_probs.push(*p);
        if c.exons.len() <= 1 {
            probs_1ex.push(*p);
        } else {
            probs_me.push(*p);
            if c.exons.len() == 2 {
                probs_2ex.push(*p);
            }
        }
    }
    let calc_tau = |ps: &[f32]| -> f32 {
        if net.is_unified() {
            let (alpha, min_tau) = if is_pure_lr {
                (BAYES_EF1_ALPHA_UNIFIED_PURE_LR, UNIFIED_PURE_LR_MIN_TAU)
            } else {
                (BAYES_EF1_ALPHA_UNIFIED, UNIFIED_MIN_TAU)
            };
            bayes_expected_f1_threshold_clamped(ps, alpha, min_tau, 0.50)
        } else if net.global_dim() >= PATH_GLOBAL_DIM_FULL {
            bayes_expected_f1_threshold_with_alpha(ps, BAYES_EF1_ALPHA)
        } else {
            bayes_expected_f1_threshold(ps)
        }
    };
    let tau_global = calc_tau(&non_guide_probs);
    let stratum_sum = |ps: &[f32]| -> f64 {
        ps.iter()
            .copied()
            .filter(|p| p.is_finite())
            .map(|p| p.clamp(0.0, 1.0) as f64)
            .sum()
    };
    // When PathScorerNet has a dedicated single-exon head, decouple tau_1ex via
    // Lipton Expected-F1 clamped to [se_min_tau, 0.75]. Single-head checkpoints keep tau_1ex = tau_global
    // so noisy single-head 1ex pools never lower the SE bar.
    let se_min_tau = if net.is_unified() {
        SE_MIN_TAU_UNIFIED
    } else {
        SE_MIN_TAU
    };
    let tau_1ex = if net.has_se_head()
        && probs_1ex.len() >= MIN_STRATUM_SIZE
        && stratum_sum(&probs_1ex) >= 1.0
    {
        let raw_1ex = if net.is_unified() {
            bayes_expected_f1_threshold_clamped(
                &probs_1ex,
                BAYES_EF1_ALPHA_UNIFIED_SE,
                UNIFIED_SE_CALC_MIN_TAU,
                0.50,
            )
        } else {
            calc_tau(&probs_1ex)
        };
        raw_1ex.clamp(se_min_tau, 0.75)
    } else if net.is_unified() && net.has_se_head() {
        se_min_tau
    } else {
        tau_global
    };
    let use_residual_cal = is_legacy_rescal_net
        && pre
            .iter()
            .any(|(c, _, _, _, _)| !c.token_features.is_empty());
    let tau_shallow_scale = if apply_legacy_low_depth_proj {
        (1.0 - 0.35 * shallow_alpha).clamp(0.60, 1.0)
    } else {
        1.0
    };
    // For unified PathScorerNet, compute tau_multi strictly over multi-exon candidates (k >= 2)
    // so SE candidate-pool size (polyA vs total RNA vs testis) never shifts the ME operating point.
    let tau_multi = if net.is_unified() {
        if probs_me.len() >= MIN_STRATUM_SIZE && stratum_sum(&probs_me) >= 1.0 {
            calc_tau(&probs_me)
        } else {
            tau_global
        }
    } else if use_residual_cal {
        (tau_global * 0.67 * tau_shallow_scale)
            .clamp(0.15 * tau_shallow_scale, 0.30 * tau_shallow_scale)
    } else {
        tau_global * tau_shallow_scale
    };
    let two_ex_min_tau = if net.is_unified() {
        (tau_multi * UNIFIED_TWO_EXON_TAU_MULT).clamp(UNIFIED_TWO_EXON_STRATUM_MIN_TAU, 0.50)
    } else if use_residual_cal {
        0.22 * tau_shallow_scale
    } else if net.has_se_head() {
        DUAL_HEAD_TWO_EXON_STRATUM_MIN_TAU * tau_shallow_scale
    } else {
        TWO_EXON_STRATUM_MIN_TAU * tau_shallow_scale
    };
    let two_ex_spliced_max_tau = if net.is_unified() {
        (tau_multi * UNIFIED_TWO_EXON_GUARD_MULT).clamp(UNIFIED_TWO_EXON_SPLICED_MAX_TAU, 0.50)
    } else if net.has_se_head() {
        DUAL_HEAD_TWO_EXON_SPLICED_MAX_TAU * tau_shallow_scale
    } else {
        TWO_EXON_SPLICED_MAX_TAU * tau_shallow_scale
    };
    let tau_2ex = if probs_2ex.len() >= MIN_STRATUM_SIZE && stratum_sum(&probs_2ex) >= 1.0 {
        let base_2ex = (calc_tau(&probs_2ex) * tau_shallow_scale).max(two_ex_min_tau);
        if net.has_se_head() {
            base_2ex
        } else {
            base_2ex.min(tau_global)
        }
    } else if net.is_unified() {
        two_ex_min_tau
    } else {
        tau_global * tau_shallow_scale
    };

    let two_ex_guard_min_cov = TWO_EXON_GUARD_MIN_COV * (1.0 - 0.80 * shallow_alpha);
    let mut scored: Vec<ScoredTranscript> = pre
        .into_iter()
        .enumerate()
        .map(
            |(idx, (candidate, raw_logit, adj_logit, p_present, is_expressed_guide))| {
                let mut tau_c = match candidate.exons.len() {
                    0 | 1 => tau_1ex,
                    2 => {
                        if candidate.delta_mdl_on_removal < TWO_EXON_MDL_GUARD
                            && candidate.samples_active >= 1
                            && candidate.cov_mean >= two_ex_guard_min_cov
                        {
                            tau_2ex.min(two_ex_spliced_max_tau)
                        } else {
                            tau_2ex
                        }
                    }
                    _ => tau_multi,
                };
                // Strictly locus-local MAP threshold (`p >= 0.50`) for unannotated candidates
                // sharing a locus with an already-expressed `-G` guide in standalone `--long`
                // mode. Unannotated gene loci (`!in_expressed_guide_locus`, e.g. `tusco_novel`)
                // and all de novo / short-read / hybrid runs keep exact `tau_c`.
                if is_pure_lr
                    && !is_expressed_guide
                    && in_expressed_guide_locus.get(idx).copied().unwrap_or(false)
                {
                    tau_c = tau_c.max(PURE_LR_GUIDED_NOVEL_MAP_TAU);
                }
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

    let mut prompt_target_tu_idx: Vec<Option<usize>> = Vec::new();

    if !active_mature.is_empty() {
        // B8c: Build O(M log M) coordinate-sorted spatial index for fast sweep-line / binary-search
        // queries (replacing O(T * M) linear scans) and genomic-span mature gene-body deduplication.
        let mature_index = MatureScorerSpatialIndex::new(&active_mature);

        let mut kept_tus = Vec::with_capacity(tus.len());
        for mut tu in tus {
            let tu_len = tu.end.saturating_sub(tu.start);
            if tu_len == 0 {
                continue;
            }

            if mature_index.has_chrom(tu.chrom_id) {
                if tu.strand != Strand::Unstranded
                    && mature_index.has_same_strand_gene_body_overlap(&tu)
                {
                    continue;
                }

                let best_pair = mature_index.find_best_divergent_prompt(&tu);
                let overlaps_opposite = tu.strand != Strand::Unstranded
                    && mature_index.overlaps_strand(
                        tu.chrom_id,
                        tu.strand.flip(),
                        tu.start,
                        tu.end,
                    );
                let overlaps_any =
                    overlaps_opposite || mature_index.overlaps_any(tu.chrom_id, tu.start, tu.end);

                if let Some(gid) = best_pair {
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
        // B8b: Standalone N = 0 mode.
        // Detect divergent head-to-head opposite-strand pairs in O(T log T) while preserving
        // TuClass::NascentTu for long productively elongating TUs (>= 3 kb), classifying short
        // divergent partners of long genes as DivergentPrompt, short symmetric pairs as
        // BidirectionalErna, and short unpaired regulatory TUs as UnidirectionalErna.
        let n = tus.len();
        let is_long_productive: Vec<bool> = tus
            .iter()
            .map(|tu| {
                let len = tu.end.saturating_sub(tu.start);
                let paused_only = tu.ndr_meta.as_ref().is_some_and(|m| m.is_paused_only);
                !paused_only
                    && len >= LONG_GENE_BODY_MIN_BP
                    && tu.nascent_rate > 0.0
                    && !matches!(
                        tu.tu_class,
                        TuClass::BidirectionalErna | TuClass::DivergentPrompt
                    )
            })
            .collect();

        let mut minus_by_tss: Vec<(usize, u32, usize)> = tus
            .iter()
            .enumerate()
            .filter(|(_, tu)| tu.strand == Strand::Minus)
            .map(|(idx, tu)| (tu.chrom_id, tu.end, idx))
            .collect();
        minus_by_tss.sort_unstable();

        let mut divergent_partners: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
        for (i, tu_p) in tus.iter().enumerate() {
            if tu_p.strand != Strand::Plus {
                continue;
            }
            let plus_tss = tu_p.start;
            let lo = plus_tss.saturating_sub(DIVERGENT_MAX_DIST_BP);
            let hi = plus_tss.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP);
            let start_idx =
                minus_by_tss.partition_point(|&(c, mt, _)| (c, mt) < (tu_p.chrom_id, lo));
            for &(c, mt, j) in &minus_by_tss[start_idx..] {
                if c != tu_p.chrom_id || mt > hi {
                    break;
                }
                if is_divergent_erna_pair(tu_p, &tus[j]) {
                    let dist = plus_tss.abs_diff(mt);
                    divergent_partners[i].push((j, dist));
                    divergent_partners[j].push((i, dist));
                }
            }
        }

        prompt_target_tu_idx = vec![None; n];
        for (i, tu) in tus.iter_mut().enumerate() {
            if is_long_productive[i] {
                tu.tu_class = TuClass::NascentTu;
                continue;
            }
            if !divergent_partners[i].is_empty() {
                let best_long = divergent_partners[i]
                    .iter()
                    .filter(|&&(p, _)| is_long_productive[p])
                    .min_by_key(|&&(p, d)| (d, p))
                    .map(|&(p, _)| p);
                if let Some(long_idx) = best_long {
                    tu.tu_class = TuClass::DivergentPrompt;
                    prompt_target_tu_idx[i] = Some(long_idx);
                } else if matches!(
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

    let mut scored: Vec<ScoredNascentTu> = tus
        .into_iter()
        .enumerate()
        .map(|(idx, tu)| {
            let g_num = idx + 1;
            ScoredNascentTu {
                tu,
                gene_id: format!("CONF.NG{g_num}"),
                transcript_id: format!("CONF.NG{g_num}.1"),
            }
        })
        .collect();

    // Link N=0 DivergentPrompts to their paired long gene-body CONF.NG<k> ID.
    if !prompt_target_tu_idx.is_empty() {
        for (i, target_opt) in prompt_target_tu_idx.into_iter().enumerate() {
            if let Some(target_idx) = target_opt {
                let target_gid = scored[target_idx].gene_id.clone();
                scored[i].tu.paired_gene_id = Some(target_gid);
            }
        }
    }

    // Upgrade temporary ARM_* NDR partner keys to final deterministic CONF.NG<k> IDs
    // (or clear if the partner was filtered out as a same-strand mature gene body).
    let arm_to_gene_id: HashMap<String, String> = scored
        .iter()
        .map(|snt| {
            let key = format!(
                "ARM_{}_{}_{}_{}",
                snt.tu.chrom_id,
                snt.tu.start,
                snt.tu.end,
                snt.tu.strand.to_gtf_char()
            );
            (key, snt.gene_id.clone())
        })
        .collect();
    for snt in &mut scored {
        if let Some(ref mut meta) = snt.tu.ndr_meta {
            if let Some(ref raw_id) = meta.paired_arm_id {
                if raw_id.starts_with("ARM_") {
                    meta.paired_arm_id = arm_to_gene_id.get(raw_id).cloned();
                }
            }
        }
    }

    scored
}

/// Returns `true` when `sub_introns` is a strict contiguous sub-slice of `par_introns` AND
/// the truncated 5'/3' outer boundary of `sub` terminates right at (`<= 25 bp`) the parent's
/// adjacent skipped splice site — the signature of minimap2 short-terminal-exon soft-clipping.
#[inline]
fn is_splice_boundary_clipped_subchain(
    sub_start: u32,
    sub_end: u32,
    sub_introns: &[(u32, u32)],
    par_introns: &[(u32, u32)],
) -> bool {
    let m = sub_introns.len();
    let n = par_introns.len();
    if m == 0 || m >= n {
        return false;
    }
    for k in 0..=(n - m) {
        if par_introns[k..(k + m)] != sub_introns[..] {
            continue;
        }
        let left_clip = k > 0 && sub_start.abs_diff(par_introns[k - 1].1) <= PURE_LR_SS_CLIP_TOL_BP;
        let right_clip =
            k + m < n && sub_end.abs_diff(par_introns[k + m].0) <= PURE_LR_SS_CLIP_TOL_BP;
        if left_clip || right_clip {
            return true;
        }
    }
    false
}

/// If `a` and `b` share the exact same intron count (`>= 1`), are not identical, and every
/// differing intron shifts by at most `±12 bp` on donor and acceptor, returns `Some(all_3n)`
/// where `true` indicates all shifts are in-frame multiples of 3 bp (potential biological NAGNAG)
/// and `false` indicates a frameshifting aligner indel micro-shift.
#[inline]
fn classify_splice_micro_shift(a: &[(u32, u32)], b: &[(u32, u32)]) -> Option<bool> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut any_diff = false;
    let mut all_3n = true;
    for (&(d1, a1), &(d2, a2)) in a.iter().zip(b.iter()) {
        let dd = d1.abs_diff(d2);
        let da = a1.abs_diff(a2);
        if dd > PURE_LR_MICRO_SHIFT_TOL_BP || da > PURE_LR_MICRO_SHIFT_TOL_BP {
            return None;
        }
        if dd > 0 || da > 0 {
            any_diff = true;
            if (dd % 3 != 0) || (da % 3 != 0) {
                all_3n = false;
            }
        }
    }
    if any_diff {
        Some(all_3n)
    } else {
        None
    }
}

#[derive(Copy, Clone)]
struct PureLrPenaltyInput {
    w_cov: f32,
    w_ev: f32,
    lrs: f32,
    loc_sum: f32,
    loc_max: f32,
    opp_cov: f32,
    rt_del_parent: f32,
    sub_parent: f32,
    ss_clip_parent: f32,
    shift_non3n_parent: f32,
    shift_3n_parent: f32,
    sev: f32,
    fl_locus: bool,
    locus_has_expressed_guide: bool,
    locus_overlaps_guide: bool,
    guide_loc_sum: f32,
    guide_sub_parent: f32,
    guide_ss_clip: bool,
}

#[inline]
fn compute_pure_lr_locus_penalty(inp: PureLrPenaltyInput) -> f32 {
    let w_cov = inp.w_cov.max(0.25);
    let w_ev = inp.w_ev.max(0.25);
    let d_excess = (inp.loc_sum - PURE_LR_SPARSE_LOCUS_DEPTH).max(0.0);

    // 1. Empirical Bayes locus-depth dispersion penalty:
    //    - Clean HiFi (`sev == 0`): logarithmic locus dispersion protects minor 10-50 read
    //      isoforms inside deep 10k-read loci while filtering 1-2 read artifacts.
    //    - Noisy ONT (`sev > 0`): smooth rational Michaelis-Menten onset (`d^2 / (d + K_d)`)
    //      stays gentle at shallow/moderate loci (`D = 6..35`, preserving genuine 2-6 read ONT
    //      isoforms) while ramping asymptotically linearly at deep loci (`D >= 90`) to crisply
    //      prune noisy ONT / deep spike-in debris.
    let mu_clean = PURE_LR_CLEAN_LOG_COEFF * (d_excess / PURE_LR_CLEAN_LOG_SCALE).ln_1p();
    let d_eff_lin = (d_excess * d_excess) / (d_excess + PURE_LR_NOISY_QUAD_KD);
    let mu_noisy = inp.sev * (PURE_LR_NOISY_LIN_COEFF * d_eff_lin);
    let mu_loc = mu_clean + mu_noisy;
    let rel_ev = (w_ev / inp.loc_max.max(1e-6)).clamp(0.0, 1.0);
    let pen_bg = if mu_loc > 0.0 {
        PURE_LR_BG_LAMBDA * ((mu_loc / w_ev) * (1.0 - rel_ev).max(0.0)).ln_1p()
    } else {
        0.0
    };

    // 2. Smooth strict contiguous intron sub-chain truncation penalty against dominant parent
    let pen_sub = if inp.sub_parent > 1.5 * w_ev && inp.loc_sum > PURE_LR_SPARSE_LOCUS_DEPTH {
        let rel_p = (w_ev / inp.sub_parent.max(1e-6)).clamp(0.0, 1.0);
        let damp = (-rel_p / PURE_LR_SUB_DAMP_SCALE).exp();
        PURE_LR_SUB_LAMBDA * ((PURE_LR_SUB_EPS * inp.sub_parent) / w_ev).ln_1p() * damp
    } else {
        0.0
    };

    // 2b. Splice-boundary soft-clip sub-chain penalty: when a non-guide sub-chain terminates right
    //     at (`<= 25 bp`) a stronger parent's skipped internal splice site (minimap2 short-first-
    //     exon soft-clip artifact), apply an undamped Empirical Bayes penalty even when the clipped
    //     fraction reaches 10-55% on ultra-long multi-exon genes.
    let pen_ss_clip = if inp.ss_clip_parent > w_ev && inp.loc_sum > PURE_LR_SPARSE_LOCUS_DEPTH {
        let rel_ss = (w_ev / inp.ss_clip_parent.max(1e-6)).clamp(0.0, 1.0);
        if rel_ss < PURE_LR_SS_CLIP_MAX_REL {
            PURE_LR_SS_CLIP_LAMBDA
                * ((1.5 * inp.ss_clip_parent) / w_ev).ln_1p()
                * (1.0 - rel_ss).max(0.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    // 2c. Low-fraction `±1..12 bp` splice-site micro-shift aligner jitter penalty:
    //     suppresses frameshifting non-3n shifts (`< 6%` of dominant sibling) and ultra-low
    //     in-frame 3n jitter (`< 2.5%`), while preserving real biological NAGNAG (`>= 2.5%`).
    let pen_shift = if inp.loc_sum > PURE_LR_SPARSE_LOCUS_DEPTH {
        if inp.shift_non3n_parent > 0.0
            && w_ev < PURE_LR_SHIFT_NON3N_MAX_REL * inp.shift_non3n_parent
        {
            PURE_LR_SHIFT_NON3N_LAMBDA * ((0.18 * inp.shift_non3n_parent) / w_ev).ln_1p()
        } else if inp.shift_3n_parent > 0.0 && w_ev < PURE_LR_SHIFT_3N_MAX_REL * inp.shift_3n_parent
        {
            PURE_LR_SHIFT_3N_LAMBDA * ((0.06 * inp.shift_3n_parent) / w_ev).ln_1p()
        } else {
            0.0
        }
    } else {
        0.0
    };

    // 3. Full-length locus flow-stealing / unphased recombinant penalty (`lrs << cov`)
    let pen_lrs = if inp.fl_locus
        && inp.loc_sum > PURE_LR_SPARSE_LOCUS_DEPTH
        && inp.lrs < 0.25 * w_cov
        && rel_ev < 0.25
    {
        let gap = w_cov / inp.lrs.max(0.25);
        PURE_LR_LRS_GAP_LAMBDA * gap.ln_1p() * (1.0 - rel_ev)
    } else {
        0.0
    };

    // 3b. Opposite-strand cDNA RT/alignment shadow penalty (noisy ONT / unoriented cDNA only):
    //     when an unannotated candidate sits opposite a deep (>= 100 read) sense locus at < 2%
    //     of sense coverage, apply a smooth Empirical Bayes antisense-leakage penalty. Genuine
    //     human antisense lncRNAs (>= 2% of sense or sense < 100 reads) and clean HiFi (`sev == 0`)
    //     incur zero penalty.
    let pen_opp = if inp.sev > 0.0
        && inp.opp_cov >= PURE_LR_OPP_SHADOW_MIN_COV
        && w_ev < PURE_LR_OPP_SHADOW_MAX_REL * inp.opp_cov
    {
        inp.sev
            * PURE_LR_OPP_SHADOW_LAMBDA
            * ((PURE_LR_OPP_SHADOW_COEFF * inp.opp_cov) / w_ev).ln_1p()
    } else {
        0.0
    };

    // 3c. Exon-internal RT template-switching deletion penalty (noisy ONT / cDNA only):
    //     suppresses low-fraction (< 10%) cryptic introns (<= 1000 bp) carved strictly inside a
    //     single exon of a >= 25-read sibling isoform (e.g. RT microhomology deletion inside a
    //     mono-exonic or terminal exon). Clean HiFi (`sev == 0`), genuine >= 10% intron-retention
    //     splicing, and expressed `-G` guides incur zero penalty.
    let pen_rt_del = if inp.sev > 0.0
        && inp.rt_del_parent >= PURE_LR_RT_DEL_MIN_PARENT
        && w_ev < PURE_LR_RT_DEL_MAX_REL * inp.rt_del_parent
    {
        inp.sev
            * PURE_LR_RT_DEL_LAMBDA
            * ((PURE_LR_RT_DEL_COEFF * inp.rt_del_parent) / w_ev).ln_1p()
    } else {
        0.0
    };

    // 4. Locus-local guided novel-isoform Bayesian prior:
    //    - Wholly unannotated gene loci (`!locus_has_expressed_guide && !locus_overlaps_guide`,
    //      including ALL masked `tusco_novel` genes and intergenic novel genes): ZERO penalty!
    //    - Expressed `-G` guide loci (`locus_has_expressed_guide`): noise-scaled low-support +
    //      relative-abundance prior, undamped splice-boundary soft-clip suppression (`guide_ss_clip`),
    //      damped exon-contained sub-chain penalty, and unphased recombinant guard.
    //    - Annotated `-G` loci with no exact guide admitted (`locus_overlaps_guide`, or a sample
    //      in a multi-sample cohort where guides are expressed in other samples): gentle
    //      low-support prior suppressing 1-2 read truncated/jitter artifacts without harming
    //      genuinely well-supported withheld novel isoforms (`cov >= 5+`).
    let ov_pen = if inp.locus_overlaps_guide {
        let ov_lam = PURE_LR_GUIDED_OV_LOW_COV_LAMBDA_CLEAN
            + PURE_LR_GUIDED_OV_LOW_COV_LAMBDA_NOISY_ADD * inp.sev;
        let ov_ref =
            PURE_LR_GUIDED_OV_REF_COV_CLEAN + PURE_LR_GUIDED_OV_REF_COV_NOISY_ADD * inp.sev;
        ov_lam * (ov_ref / w_ev).ln_1p()
    } else {
        0.0
    };
    let pen_guided = if inp.locus_has_expressed_guide && inp.guide_loc_sum > 0.0 {
        let g_sum = inp.guide_loc_sum.max(0.0);
        let g_share = g_sum / (g_sum + w_ev);
        let low_lam =
            PURE_LR_GUIDED_LOW_COV_LAMBDA_CLEAN + PURE_LR_GUIDED_LOW_COV_LAMBDA_NOISY_ADD * inp.sev;
        let low_ref = PURE_LR_GUIDED_REF_COV_CLEAN + PURE_LR_GUIDED_REF_COV_NOISY_ADD * inp.sev;
        let rel_lam =
            PURE_LR_GUIDED_REL_LAMBDA_CLEAN + PURE_LR_GUIDED_REL_LAMBDA_NOISY_ADD * inp.sev;
        let rel_coeff =
            PURE_LR_GUIDED_REL_COEFF_CLEAN + PURE_LR_GUIDED_REL_COEFF_NOISY_ADD * inp.sev;
        let g_nov = low_lam * (low_ref / w_ev).ln_1p() * g_share
            + rel_lam * ((rel_coeff * g_sum) / w_ev).ln_1p();
        let g_sub = if inp.guide_ss_clip {
            PURE_LR_GUIDED_SS_CLIP_PENALTY
        } else if inp.guide_sub_parent > 0.0 {
            let rel_g = (w_ev / inp.guide_sub_parent.max(1e-6)).clamp(0.0, 4.0);
            let damp_scale =
                PURE_LR_GUIDED_SUB_DAMP_CLEAN + PURE_LR_GUIDED_SUB_DAMP_NOISY_ADD * inp.sev;
            let damp = (-rel_g / damp_scale).exp();
            damp * (PURE_LR_GUIDED_SUB_BASE
                + PURE_LR_GUIDED_SUB_LAMBDA * ((1.5 * inp.guide_sub_parent) / w_ev).ln_1p())
        } else {
            0.0
        };
        let g_unphased = if inp.fl_locus && inp.lrs < 1.0 && w_cov >= 0.5 && g_share >= 0.15 {
            PURE_LR_GUIDED_UNPHASED_LAMBDA * (w_cov / inp.lrs.max(0.25)).ln_1p() * g_share
        } else {
            0.0
        };
        (g_nov + g_sub + g_unphased).max(ov_pen)
    } else {
        ov_pen
    };

    pen_bg + pen_sub.max(pen_ss_clip) + pen_shift + pen_lrs + pen_opp + pen_rt_del + pen_guided
}

/// Returns `true` when `cand_introns` contains an intron `<= 1000 bp` strictly contained
/// (`>= 10 bp` interior margin on both sides) inside any single exon of `sib_exons` — the
/// geometric signature of an RT intramolecular template-switching deletion aligned as a cryptic
/// intron inside an abundant unspliced or terminal exon.
#[inline]
fn has_exon_internal_rt_deletion_intron(
    cand_introns: &[(u32, u32)],
    sib_exons: &[(u32, u32)],
) -> bool {
    for &(d, a) in cand_introns {
        if a <= d || a - d > PURE_LR_RT_DEL_MAX_INTRON_BP {
            continue;
        }
        for &(es, ee) in sib_exons {
            if es.saturating_add(PURE_LR_RT_DEL_EXON_MARGIN_BP) < d
                && a.saturating_add(PURE_LR_RT_DEL_EXON_MARGIN_BP) < ee
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `sub_introns` is a strict contiguous sub-slice of `par_introns` AND
/// `sub`'s outer 5'/3' coordinates lie inside `par`'s flanking exons (within `±50 bp`). A real
/// biological alternative promoter or intronic polyadenylation isoform protruding `> 50 bp` into
/// a skipped intron of `par` cannot arise from 5'/3'-truncation of `par` and returns `false`.
#[inline]
fn is_exon_contained_truncation_subchain(
    sub_start: u32,
    sub_end: u32,
    sub_introns: &[(u32, u32)],
    par_introns: &[(u32, u32)],
    par_exons: &[(u32, u32)],
) -> bool {
    let m = sub_introns.len();
    let n = par_introns.len();
    if m == 0 || m >= n {
        return false;
    }
    let has_exons = par_exons.len() == n + 1;
    for k in 0..=(n - m) {
        if par_introns[k..(k + m)] != sub_introns[..] {
            continue;
        }
        if !has_exons {
            return true;
        }
        let left_ok = k == 0
            || sub_start.saturating_add(PURE_LR_TRUNC_EXON_PROTRUDE_TOL_BP) >= par_exons[k].0;
        let right_ok = k + m == n
            || sub_end
                <= par_exons[k + m]
                    .1
                    .saturating_add(PURE_LR_TRUNC_EXON_PROTRUDE_TOL_BP);
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Apply Empirical Bayes locus-depth calibration and sub-chain truncation pruning strictly
/// in standalone `--long` mode (`calib.is_pure_long_read()`).
///
/// - Sparse loci (`D <= 4` reads) incur zero penalty, preserving low-depth / 1% cohorts.
/// - Deep loci penalize low-fraction truncation fragments, noisy ONT artifacts (gated by
///   Pass-1 `LongReadCalibration::excess_noise_weight()`), and unphased `lrs << cov` paths.
/// - Multi-sample `--long` cohorts evaluate per-sample `(w_s, D_s, loc_max_s, sev_s)` across
///   active samples and take the minimum penalty across samples, protecting 1-of-N
///   cell-type-specific isoforms while keeping technical-replicate precision high.
/// - Expressed `-G` guide candidates and single-exon candidates are left unpenalized.
/// - Returns a per-candidate boolean vector marking unannotated candidates that share a locus
///   with at least one expressed `-G` guide (`locus_has_expressed_guide`).
fn apply_pure_long_read_locus_calibration(
    pre: &mut [(CandidateTranscript, f32, f32, f32, bool)],
    groups: &[Vec<usize>],
    calib: &CohortCalibration,
) -> Vec<bool> {
    let sev_pool = calib.pure_lr_pooled_noise_weight();
    let mut in_expressed_guide_locus = vec![false; pre.len()];

    // Precompute O(N log N) opposite-strand overlapping coverage index for noisy ONT / unoriented
    // cDNA libraries (`sev_pool > 0` or any sample with `excess_noise_weight() > 0`) to suppress
    // trace (< 2%) antisense cDNA shadows opposite ultra-deep (>= 100 read) sense genes.
    let any_noisy_lr = sev_pool > 0.0
        || calib
            .long_reads
            .iter()
            .any(|lc| lc.excess_noise_weight() > 0.0);
    let mut opp_cov_per_cand = vec![0.0_f32; pre.len()];
    if any_noisy_lr {
        // Store (start, end, w_cov, prefix_max_end) per (chrom_id, strand).
        type OppStrandCovMap = HashMap<(usize, Strand), Vec<(u32, u32, f32, u32)>>;
        let mut by_cs: OppStrandCovMap = HashMap::new();
        for (ci, (c, _, _, _, _)) in pre.iter().enumerate() {
            if c.strand == Strand::Unstranded {
                continue;
            }
            let w_sum = if !c.weights_per_sample.is_empty() {
                c.weights_per_sample
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .sum::<f32>()
            } else if c.cov_mean.is_finite() {
                c.cov_mean.max(0.0)
            } else {
                0.0
            };
            if w_sum <= 0.0 {
                continue;
            }
            let cs = c.exons.first().map(|e| e.0).unwrap_or(c.start);
            let ce = c.exons.last().map(|e| e.1).unwrap_or(c.end).max(cs + 1);
            let _ = ci;
            by_cs
                .entry((c.chrom_id, c.strand))
                .or_default()
                .push((cs, ce, w_sum, 0));
        }
        for ivs in by_cs.values_mut() {
            ivs.sort_unstable_by_key(|&(s, e, _, _)| (s, e));
            let mut max_e = 0u32;
            for item in ivs.iter_mut() {
                if item.1 > max_e {
                    max_e = item.1;
                }
                item.3 = max_e;
            }
        }
        for (ci, (c, _, _, _, _)) in pre.iter().enumerate() {
            if c.strand == Strand::Unstranded {
                continue;
            }
            let Some(opp_ivs) = by_cs.get(&(c.chrom_id, c.strand.flip())) else {
                continue;
            };
            let cs = c.exons.first().map(|e| e.0).unwrap_or(c.start);
            let ce = c.exons.last().map(|e| e.1).unwrap_or(c.end).max(cs + 1);
            let hi = opp_ivs.partition_point(|&(s, _, _, _)| s < ce);
            let mut idx = hi;
            let mut tot = 0.0_f32;
            while idx > 0 {
                idx -= 1;
                if opp_ivs[idx].3 <= cs {
                    break;
                }
                if opp_ivs[idx].1 > cs {
                    tot += opp_ivs[idx].2;
                }
            }
            opp_cov_per_cand[ci] = tot;
        }
    }

    for grp in groups {
        let m = grp.len();
        if m == 0 {
            continue;
        }

        let mut introns_list: Vec<Vec<(u32, u32)>> = Vec::with_capacity(m);
        let mut w_cov: Vec<f32> = Vec::with_capacity(m);
        let mut lrs: Vec<f32> = Vec::with_capacity(m);
        let mut max_w_len: usize = 0;
        let mut max_lrs_len: usize = 0;

        for &ci in grp {
            let c = &pre[ci].0;
            let intr = if !c.introns.is_empty() || c.exons.len() < 2 {
                c.introns.clone()
            } else {
                c.exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
            };
            introns_list.push(intr);

            let w_sum = if !c.weights_per_sample.is_empty() {
                c.weights_per_sample
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .sum::<f32>()
            } else if c.cov_mean.is_finite() {
                c.cov_mean.max(0.0)
            } else {
                0.0
            };
            w_cov.push(w_sum);

            let lrs_v = if c.long_read_support.is_finite() {
                c.long_read_support.max(0.0)
            } else {
                0.0
            };
            lrs.push(lrs_v);

            max_w_len = max_w_len.max(c.weights_per_sample.len());
            max_lrs_len = max_lrs_len.max(c.lr_support_per_sample.len());
        }

        let loc_sum_cov: f32 = w_cov.iter().sum();
        let loc_max_cov: f32 = w_cov.iter().copied().fold(0.0_f32, f32::max);
        // Track the longest intron chain in this locus that achieved strong full-length spanning
        // read support (`lrs >= 5` and `lrs >= 0.35 * cov`). A candidate is only expected to have
        // full-length spanning reads when a sibling of comparable or greater length (`len + 1 >=
        // n_int_i`) achieved full-length support — protecting genuinely long 5'-truncated isoforms
        // (`n_int = 8..40`, `lrs == 0`) from being penalized solely because a short 2-intron
        // sibling in the same locus had full-length reads.
        let max_fl_introns: usize = (0..m)
            .filter(|&j| lrs[j] >= 5.0 && lrs[j] >= 0.35 * w_cov[j].max(1.0))
            .map(|j| introns_list[j].len())
            .max()
            .unwrap_or(0);

        let mut locus_has_expressed_guide = false;
        let mut locus_overlaps_guide = false;
        let mut guide_loc_sum = 0.0_f32;
        for (j, &cj) in grp.iter().enumerate() {
            if pre[cj].0.overlaps_guide_locus {
                locus_overlaps_guide = true;
            }
            if pre[cj].4 {
                locus_has_expressed_guide = true;
                guide_loc_sum += w_cov[j];
            }
        }
        if locus_has_expressed_guide || locus_overlaps_guide {
            for &cj in grp {
                if !pre[cj].4 {
                    in_expressed_guide_locus[cj] = true;
                }
            }
        }

        let use_multi_weights = max_w_len > 1;
        let use_multi_lr = !use_multi_weights && max_lrs_len > 1;
        let has_multi_sample = use_multi_weights || use_multi_lr;
        let n_samp = if use_multi_weights {
            max_w_len
        } else if use_multi_lr {
            max_lrs_len
        } else {
            1
        };

        let mut samp_loc_sum = Vec::new();
        let mut samp_loc_max = Vec::new();
        let mut samp_guide_sum = Vec::new();
        let mut sev_locus = sev_pool;
        if has_multi_sample {
            samp_loc_sum.resize(n_samp, 0.0_f32);
            samp_loc_max.resize(n_samp, 0.0_f32);
            samp_guide_sum.resize(n_samp, 0.0_f32);
            let mut samp_total_depth = vec![0.0_f32; n_samp];
            for &ci in grp {
                let c = &pre[ci].0;
                let is_g_ci = pre[ci].4;
                let arr = if use_multi_weights {
                    &c.weights_per_sample
                } else {
                    &c.lr_support_per_sample
                };
                for s in 0..n_samp {
                    let v = arr.get(s).copied().unwrap_or(0.0);
                    let v = if v.is_finite() { v.max(0.0) } else { 0.0 };
                    samp_loc_sum[s] += v;
                    if is_g_ci {
                        samp_guide_sum[s] += v;
                    }
                    if v > samp_loc_max[s] {
                        samp_loc_max[s] = v;
                    }
                    if use_multi_lr {
                        let d = c.lr_locus_depth_per_sample.get(s).copied().unwrap_or(0.0);
                        if d.is_finite() && d > samp_total_depth[s] {
                            samp_total_depth[s] = d;
                        }
                    }
                }
            }
            if use_multi_lr {
                for s in 0..n_samp {
                    if samp_total_depth[s] > samp_loc_sum[s] {
                        samp_loc_sum[s] = samp_total_depth[s];
                        samp_loc_max[s] = samp_loc_max[s].max(0.25 * samp_total_depth[s]);
                    }
                }
            }
            // Locus-specific noise weight based on which sample(s) actually contribute reads here
            let mut loc_w_tot = 0.0_f64;
            let mut loc_n_tot = 0.0_f64;
            for (s, &ds) in samp_loc_sum.iter().enumerate() {
                if ds > 0.0 {
                    let sev_s = calib
                        .long_reads
                        .get(s)
                        .map(|lc| lc.excess_noise_weight())
                        .unwrap_or(sev_pool);
                    loc_w_tot += ds as f64;
                    loc_n_tot += (ds as f64) * (sev_s as f64);
                }
            }
            if loc_w_tot > 0.0 {
                sev_locus = (loc_n_tot / loc_w_tot).clamp(0.0, 1.0) as f32;
            }
        }

        let mut penalties = vec![0.0_f32; m];
        for i in 0..m {
            let ci = grp[i];
            let (ref c_i, _, _, _, is_guide) = pre[ci];
            if is_guide || c_i.exons.len() < 2 || introns_list[i].is_empty() {
                continue;
            }

            let ci_start = c_i.exons.first().map(|e| e.0).unwrap_or(c_i.start);
            let ci_end = c_i.exons.last().map(|e| e.1).unwrap_or(c_i.end);

            let mut sub_parent_cov = 0.0_f32;
            let mut ss_clip_parent_cov = 0.0_f32;
            let mut guide_sub_parent_cov = 0.0_f32;
            let mut guide_ss_clip = false;
            let mut shift_non3n_parent_cov = 0.0_f32;
            let mut shift_3n_parent_cov = 0.0_f32;
            let mut rt_del_parent_cov = 0.0_f32;
            let mut sub_rel: Vec<(usize, bool, bool)> = Vec::new();
            let mut shift_rel: Vec<(usize, bool)> = Vec::new();
            let mut rt_del_rel: Vec<usize> = Vec::new();
            for j in 0..m {
                if i == j {
                    continue;
                }
                if any_noisy_lr
                    && w_cov[j] >= PURE_LR_RT_DEL_MIN_PARENT
                    && has_exon_internal_rt_deletion_intron(&introns_list[i], &pre[grp[j]].0.exons)
                {
                    if has_multi_sample {
                        rt_del_rel.push(j);
                    }
                    if w_cov[j] > rt_del_parent_cov {
                        rt_del_parent_cov = w_cov[j];
                    }
                }
                if introns_list[j].len() > introns_list[i].len() {
                    if is_contiguous_intron_subchain(&introns_list[i], &introns_list[j]) {
                        let is_trunc_sub = is_exon_contained_truncation_subchain(
                            ci_start,
                            ci_end,
                            &introns_list[i],
                            &introns_list[j],
                            &pre[grp[j]].0.exons,
                        );
                        if !is_trunc_sub {
                            continue;
                        }
                        let is_ss_clip = is_splice_boundary_clipped_subchain(
                            ci_start,
                            ci_end,
                            &introns_list[i],
                            &introns_list[j],
                        );
                        let j_is_exp_guide = pre[grp[j]].4;
                        if has_multi_sample {
                            sub_rel.push((j, is_ss_clip, j_is_exp_guide));
                        }
                        if w_cov[j] > sub_parent_cov {
                            sub_parent_cov = w_cov[j];
                        }
                        if is_ss_clip && w_cov[j] > ss_clip_parent_cov {
                            ss_clip_parent_cov = w_cov[j];
                        }
                        if j_is_exp_guide {
                            if w_cov[j] > guide_sub_parent_cov {
                                guide_sub_parent_cov = w_cov[j];
                            }
                            if is_ss_clip && w_cov[j] >= 0.50 {
                                guide_ss_clip = true;
                            }
                        }
                    }
                } else if introns_list[j].len() == introns_list[i].len() {
                    if let Some(is_3n) =
                        classify_splice_micro_shift(&introns_list[i], &introns_list[j])
                    {
                        if has_multi_sample {
                            shift_rel.push((j, is_3n));
                        }
                        if is_3n {
                            if w_cov[j] > shift_3n_parent_cov {
                                shift_3n_parent_cov = w_cov[j];
                            }
                        } else if w_cov[j] > shift_non3n_parent_cov {
                            shift_non3n_parent_cov = w_cov[j];
                        }
                    }
                }
            }

            // An irreplaceable multi-exon isoform (`delta_mdl <= -200` with `cov >= 5`, `>= 7`
            // introns, OR overwhelming `delta_mdl <= -800` with `cov >= 25`, `>= 5` introns)
            // carries unique splice/exon coverage that no sibling can absorb; it is NOT an
            // unphased flow-recombined chimera even when 5'-truncation leaves `lrs == 0`.
            let irreplaceable_long = c_i.delta_mdl_on_removal.is_finite()
                && ((c_i.delta_mdl_on_removal <= PURE_LR_IRREPLACEABLE_DMDL
                    && w_cov[i] >= 5.0
                    && introns_list[i].len() >= PURE_LR_IRREPLACEABLE_MIN_INTRONS)
                    || (c_i.delta_mdl_on_removal <= PURE_LR_IRREPLACEABLE_STRONG_DMDL
                        && w_cov[i] >= PURE_LR_IRREPLACEABLE_STRONG_MIN_COV
                        && introns_list[i].len() >= PURE_LR_IRREPLACEABLE_STRONG_MIN_INTRONS));
            let fl_expected_i = !irreplaceable_long
                && max_fl_introns > 0
                && max_fl_introns.saturating_add(1) >= introns_list[i].len();
            let w_ev_pool = if fl_expected_i {
                w_cov[i].max(0.25).min(lrs[i].max(0.25))
            } else {
                w_cov[i].max(0.25)
            };

            let best_pen = if has_multi_sample {
                let arr_i = if use_multi_weights {
                    &c_i.weights_per_sample
                } else {
                    &c_i.lr_support_per_sample
                };
                let mut per_samp_best = f32::INFINITY;
                for s in 0..n_samp {
                    let w_s_raw = arr_i.get(s).copied().unwrap_or(0.0);
                    let w_s = if w_s_raw.is_finite() {
                        w_s_raw.max(0.0)
                    } else {
                        0.0
                    };
                    if w_s <= 0.0 {
                        continue;
                    }
                    let sev_s = calib
                        .long_reads
                        .get(s)
                        .map(|lc| lc.excess_noise_weight())
                        .unwrap_or(sev_locus);
                    let mut sub_p_s = 0.0_f32;
                    let mut ss_clip_p_s = 0.0_f32;
                    let mut guide_sub_p_s = 0.0_f32;
                    let mut guide_ss_clip_s = false;
                    for &(j, is_ss_clip, j_is_exp_guide) in &sub_rel {
                        let arr_j = if use_multi_weights {
                            &pre[grp[j]].0.weights_per_sample
                        } else {
                            &pre[grp[j]].0.lr_support_per_sample
                        };
                        let w_js = arr_j.get(s).copied().unwrap_or(0.0);
                        if w_js.is_finite() {
                            if w_js > sub_p_s {
                                sub_p_s = w_js;
                            }
                            if is_ss_clip && w_js > ss_clip_p_s {
                                ss_clip_p_s = w_js;
                            }
                            if j_is_exp_guide && w_js > 0.0 {
                                if w_js > guide_sub_p_s {
                                    guide_sub_p_s = w_js;
                                }
                                if is_ss_clip && w_js >= 0.50 {
                                    guide_ss_clip_s = true;
                                }
                            }
                        }
                    }
                    let mut shift_non3n_p_s = 0.0_f32;
                    let mut shift_3n_p_s = 0.0_f32;
                    for &(j, is_3n) in &shift_rel {
                        let arr_j = if use_multi_weights {
                            &pre[grp[j]].0.weights_per_sample
                        } else {
                            &pre[grp[j]].0.lr_support_per_sample
                        };
                        let w_js = arr_j.get(s).copied().unwrap_or(0.0);
                        if w_js.is_finite() {
                            if is_3n {
                                if w_js > shift_3n_p_s {
                                    shift_3n_p_s = w_js;
                                }
                            } else if w_js > shift_non3n_p_s {
                                shift_non3n_p_s = w_js;
                            }
                        }
                    }
                    let mut rt_del_p_s = 0.0_f32;
                    for &j in &rt_del_rel {
                        let arr_j = if use_multi_weights {
                            &pre[grp[j]].0.weights_per_sample
                        } else {
                            &pre[grp[j]].0.lr_support_per_sample
                        };
                        let w_js = arr_j.get(s).copied().unwrap_or(0.0);
                        if w_js.is_finite() && w_js > rt_del_p_s {
                            rt_del_p_s = w_js;
                        }
                    }
                    // For a noisy-ONT singleton (`w_s < 2` & `sev_s >= 0.25`) inside a deep
                    // cohort gene, floor sample depth at the mean per-sample cohort depth so a
                    // lone noisy read in a shallow technical replicate cannot escape deep-locus
                    // pruning; clean HiFi (`sev_s < 0.25`) and replicated (`w_s >= 2`) isoforms
                    // are evaluated strictly against their own sample's depth & parent abundance.
                    let n_f = n_samp as f32;
                    let (loc_sum_s, loc_max_s, sub_p_eff) =
                        if w_s < 2.0 && sev_s >= 0.25 && loc_sum_cov > PURE_LR_SPARSE_LOCUS_DEPTH {
                            (
                                samp_loc_sum[s].max(loc_sum_cov / n_f),
                                samp_loc_max[s].max(loc_max_cov / n_f),
                                sub_p_s.max(sub_parent_cov / n_f),
                            )
                        } else {
                            (samp_loc_sum[s], samp_loc_max[s], sub_p_s)
                        };
                    let guide_sum_s = if locus_has_expressed_guide && w_s < 3.0 {
                        samp_guide_sum[s].max(guide_loc_sum / n_f)
                    } else {
                        samp_guide_sum[s]
                    };
                    let guide_sub_s = if locus_has_expressed_guide && w_s < 3.0 {
                        guide_sub_p_s.max(guide_sub_parent_cov / n_f)
                    } else {
                        guide_sub_p_s
                    };
                    let pen_s = compute_pure_lr_locus_penalty(PureLrPenaltyInput {
                        w_cov: w_s,
                        w_ev: w_s,
                        lrs: w_s,
                        loc_sum: loc_sum_s,
                        loc_max: loc_max_s,
                        opp_cov: opp_cov_per_cand[ci] / n_f,
                        rt_del_parent: rt_del_p_s,
                        sub_parent: sub_p_eff,
                        ss_clip_parent: ss_clip_p_s,
                        shift_non3n_parent: shift_non3n_p_s,
                        shift_3n_parent: shift_3n_p_s,
                        sev: sev_s,
                        fl_locus: false,
                        locus_has_expressed_guide,
                        locus_overlaps_guide,
                        guide_loc_sum: guide_sum_s,
                        guide_sub_parent: guide_sub_s,
                        guide_ss_clip: guide_ss_clip_s,
                    });
                    if pen_s < per_samp_best {
                        per_samp_best = pen_s;
                    }
                }
                if per_samp_best.is_finite() {
                    per_samp_best
                } else {
                    // Unphased / zero-per-sample-chain candidate: evaluate against full locus depth
                    compute_pure_lr_locus_penalty(PureLrPenaltyInput {
                        w_cov: w_cov[i],
                        w_ev: w_ev_pool,
                        lrs: lrs[i],
                        loc_sum: loc_sum_cov,
                        loc_max: loc_max_cov,
                        opp_cov: opp_cov_per_cand[ci],
                        rt_del_parent: rt_del_parent_cov,
                        sub_parent: sub_parent_cov,
                        ss_clip_parent: ss_clip_parent_cov,
                        shift_non3n_parent: shift_non3n_parent_cov,
                        shift_3n_parent: shift_3n_parent_cov,
                        sev: sev_locus,
                        fl_locus: fl_expected_i,
                        locus_has_expressed_guide,
                        locus_overlaps_guide,
                        guide_loc_sum,
                        guide_sub_parent: guide_sub_parent_cov,
                        guide_ss_clip,
                    })
                }
            } else {
                compute_pure_lr_locus_penalty(PureLrPenaltyInput {
                    w_cov: w_cov[i],
                    w_ev: w_ev_pool,
                    lrs: lrs[i],
                    loc_sum: loc_sum_cov,
                    loc_max: loc_max_cov,
                    opp_cov: opp_cov_per_cand[ci],
                    rt_del_parent: rt_del_parent_cov,
                    sub_parent: sub_parent_cov,
                    ss_clip_parent: ss_clip_parent_cov,
                    shift_non3n_parent: shift_non3n_parent_cov,
                    shift_3n_parent: shift_3n_parent_cov,
                    sev: sev_pool,
                    fl_locus: fl_expected_i,
                    locus_has_expressed_guide,
                    locus_overlaps_guide,
                    guide_loc_sum,
                    guide_sub_parent: guide_sub_parent_cov,
                    guide_ss_clip,
                })
            };

            penalties[i] = best_pen;
        }

        for (i, &ci) in grp.iter().enumerate() {
            let pen = penalties[i];
            if pen > 0.0 && pen.is_finite() {
                let adj = pre[ci].2 - pen;
                pre[ci].2 = adj;
                pre[ci].3 = sigmoid(adj);
            }
        }
    }
    in_expressed_guide_locus
}

#[inline]
fn is_expressed_guide_candidate(candidate: &CandidateTranscript, is_pure_lr: bool) -> bool {
    if is_pure_lr {
        if !candidate.is_guide_seeded && candidate.reference_id.is_none() {
            return false;
        }
        // Promoted co-existing APA / Alt-TSS siblings (`is_guide_seeded && reference_id.is_none()`)
        // must carry at least 1.0 read of post-NNLS flow in at least one sample so sub-1-read NNLS
        // residual ghosts never bypass the locus-local guided novel-isoform prior.
        if candidate.reference_id.is_none() {
            return if candidate.weights_per_sample.is_empty() {
                candidate.cov_mean.is_finite() && candidate.cov_mean >= 1.0
            } else {
                candidate
                    .weights_per_sample
                    .iter()
                    .any(|&w| w.is_finite() && w >= 1.0)
            };
        }
        // In pure `--long` mode, `graph.guide_transcripts` contains ONLY pre-vetted long-read-
        // expressed guides. Accept annotated guides backed by direct FSM long-read support
        // (`>= 1.0`) or positive NNLS flow (`cov_mean >= 0.05` and some sample `w >= 0.05`)
        // so 1-of-N cohort guides and flow-shared guides are preserved while zero-flow ghosts
        // stay blocked.
        (candidate.long_read_support.is_finite() && candidate.long_read_support >= 1.0)
            || (candidate.cov_mean >= 0.05
                && (candidate.weights_per_sample.is_empty()
                    || candidate
                        .weights_per_sample
                        .iter()
                        .any(|&w| w.is_finite() && w >= 0.05)))
    } else {
        if candidate.reference_id.is_none() {
            return false;
        }
        candidate.cov_mean >= 0.25
            && candidate.tpm_mean > 0.0
            && candidate.weights_per_sample.iter().any(|&w| w >= 0.25)
    }
}

#[cfg(test)]
pub(crate) fn is_expressed_guide_candidate_for_test(
    candidate: &CandidateTranscript,
    is_pure_lr: bool,
) -> bool {
    is_expressed_guide_candidate(candidate, is_pure_lr)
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
    if !net.has_pair_bias() {
        return net
            .forward_locus_batch(&batch)
            .expect("PathScorerNet locus batch inference failed");
    }
    if grp.len() <= LOCUS_MAX_KEYS {
        let pair_rel = compute_locus_pair_relations(candidates, grp);
        net.forward_locus_batch_with_relations(&batch, Some(&pair_rel))
            .expect("PathScorerNet pair-biased locus batch inference failed")
    } else {
        let g0: Vec<f32> = grp
            .iter()
            .map(|&ci| candidates[ci].global_features[0])
            .collect();
        let key_indices = PathScorerNet::select_locus_key_indices(&g0);
        let pair_rel = compute_locus_pair_relations_subset(candidates, grp, &key_indices);
        net.forward_locus_batch_with_key_relations(&batch, &key_indices, Some(&pair_rel))
            .expect("PathScorerNet pair-biased mega-locus batch inference failed")
    }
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
    let n_rna = if calib.num_rna() > 0 {
        calib.num_rna()
    } else if calib.is_pure_long_read() {
        scored
            .iter()
            .filter(|st| st.passed_cutoff)
            .map(|st| {
                st.candidate
                    .weights_per_sample
                    .len()
                    .max(st.candidate.tpm_per_sample.len())
            })
            .max()
            .unwrap_or(0)
            .max(calib.long_reads.len())
            .max(1)
    } else {
        0
    };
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

#[derive(Clone, Copy)]
struct MatureSpanEntry<'a> {
    start: u32,
    end: u32,
    prefix_max_end: u32,
    st: &'a ScoredTranscript,
}

#[derive(Clone, Copy)]
struct MatureTssEntry<'a> {
    tss: u32,
    st: &'a ScoredTranscript,
}

/// Deterministic `O((T + M) log M)` coordinate-sorted spatial index over active mature transcripts.
struct MatureScorerSpatialIndex<'a> {
    by_chrom_strand: HashMap<(usize, Strand), Vec<MatureSpanEntry<'a>>>,
    by_chrom_any: HashMap<usize, Vec<MatureSpanEntry<'a>>>,
    tss_by_chrom_strand: HashMap<(usize, Strand), Vec<MatureTssEntry<'a>>>,
}

impl<'a> MatureScorerSpatialIndex<'a> {
    fn new(active_mature: &[&'a ScoredTranscript]) -> Self {
        let mut by_chrom_strand: HashMap<(usize, Strand), Vec<MatureSpanEntry<'a>>> =
            HashMap::new();
        let mut by_chrom_any: HashMap<usize, Vec<MatureSpanEntry<'a>>> = HashMap::new();
        let mut tss_by_chrom_strand: HashMap<(usize, Strand), Vec<MatureTssEntry<'a>>> =
            HashMap::new();

        for &st in active_mature {
            let mc = &st.candidate;
            let entry = MatureSpanEntry {
                start: mc.start,
                end: mc.end,
                prefix_max_end: mc.end,
                st,
            };
            by_chrom_strand
                .entry((mc.chrom_id, mc.strand))
                .or_default()
                .push(entry);
            by_chrom_any.entry(mc.chrom_id).or_default().push(entry);

            if mc.strand == Strand::Plus || mc.strand == Strand::Minus {
                let tss = match mc.strand {
                    Strand::Minus => mc.end,
                    Strand::Plus | Strand::Unstranded => mc.start,
                };
                tss_by_chrom_strand
                    .entry((mc.chrom_id, mc.strand))
                    .or_default()
                    .push(MatureTssEntry { tss, st });
            }
        }

        for list in by_chrom_strand.values_mut() {
            list.sort_unstable_by(|a, b| {
                a.start
                    .cmp(&b.start)
                    .then_with(|| a.end.cmp(&b.end))
                    .then_with(|| a.st.transcript_id.cmp(&b.st.transcript_id))
            });
            let mut cur_max = 0_u32;
            for e in list.iter_mut() {
                cur_max = cur_max.max(e.end);
                e.prefix_max_end = cur_max;
            }
        }
        for list in by_chrom_any.values_mut() {
            list.sort_unstable_by(|a, b| {
                a.start
                    .cmp(&b.start)
                    .then_with(|| a.end.cmp(&b.end))
                    .then_with(|| a.st.transcript_id.cmp(&b.st.transcript_id))
            });
            let mut cur_max = 0_u32;
            for e in list.iter_mut() {
                cur_max = cur_max.max(e.end);
                e.prefix_max_end = cur_max;
            }
        }
        for list in tss_by_chrom_strand.values_mut() {
            list.sort_unstable_by(|a, b| {
                a.tss
                    .cmp(&b.tss)
                    .then_with(|| a.st.gene_id.cmp(&b.st.gene_id))
                    .then_with(|| a.st.transcript_id.cmp(&b.st.transcript_id))
            });
        }

        Self {
            by_chrom_strand,
            by_chrom_any,
            tss_by_chrom_strand,
        }
    }

    #[inline]
    fn has_chrom(&self, chrom_id: usize) -> bool {
        self.by_chrom_any.contains_key(&chrom_id)
    }

    /// B8c genomic-span mature gene-body deduplication:
    /// suppresses a same-strand nascent TU if it covers `>= 50%` of a mature gene's genomic span
    /// OR overlaps at least one exon and covers `>= 50%` of the TU's own span within the mature
    /// gene's genomic span (properly suppressing ~5%-exonic multi-exon gene bodies while keeping
    /// compact intronic regulatory TUs strictly inside a single intron).
    fn has_same_strand_gene_body_overlap(&self, tu: &NascentTu) -> bool {
        let Some(list) = self.by_chrom_strand.get(&(tu.chrom_id, tu.strand)) else {
            return false;
        };
        let tu_len = tu.end.saturating_sub(tu.start);
        if tu_len == 0 || list.is_empty() {
            return false;
        }
        let hi = list.partition_point(|e| e.start < tu.end);
        let mut i = hi;
        while i > 0 {
            if list[i - 1].prefix_max_end <= tu.start {
                break;
            }
            i -= 1;
            let mc = &list[i].st.candidate;
            if mc.end <= tu.start {
                continue;
            }
            let span_ov = tu.end.min(mc.end).saturating_sub(tu.start.max(mc.start));
            if span_ov == 0 {
                continue;
            }
            let gene_span = mc.end.saturating_sub(mc.start).max(1);
            let exonic_ov: u32 = if mc.exons.is_empty() {
                span_ov
            } else {
                mc.exons
                    .iter()
                    .map(|&(es, ee)| tu.end.min(ee).saturating_sub(tu.start.max(es)))
                    .sum()
            };
            if (span_ov as f32 / gene_span as f32) >= 0.50
                || (exonic_ov > 0 && (span_ov as f32 / tu_len as f32) >= 0.50)
            {
                return true;
            }
        }
        false
    }

    fn overlaps_strand(&self, chrom_id: usize, strand: Strand, qs: u32, qe: u32) -> bool {
        let Some(list) = self.by_chrom_strand.get(&(chrom_id, strand)) else {
            return false;
        };
        has_span_overlap(list, qs, qe)
    }

    fn overlaps_any(&self, chrom_id: usize, qs: u32, qe: u32) -> bool {
        let Some(list) = self.by_chrom_any.get(&chrom_id) else {
            return false;
        };
        has_span_overlap(list, qs, qe)
    }

    fn find_best_divergent_prompt(&self, tu: &NascentTu) -> Option<&'a str> {
        let opp_strand = match tu.strand {
            Strand::Plus => Strand::Minus,
            Strand::Minus => Strand::Plus,
            Strand::Unstranded => return None,
        };
        let list = self.tss_by_chrom_strand.get(&(tu.chrom_id, opp_strand))?;
        if list.is_empty() {
            return None;
        }
        let (lo_tss, hi_tss) = match (opp_strand, tu.strand) {
            // Mature Plus gene TSS at mc.start; divergent Minus TU TSS at tu.end upstream
            (Strand::Plus, Strand::Minus) => (
                tu.end.saturating_sub(DIVERGENT_TSS_OVERLAP_TOL_BP),
                tu.end.saturating_add(DIVERGENT_PROMPT_UPSTREAM_BP),
            ),
            // Mature Minus gene TSS at mc.end; divergent Plus TU TSS at tu.start upstream
            (Strand::Minus, Strand::Plus) => (
                tu.start.saturating_sub(DIVERGENT_PROMPT_UPSTREAM_BP),
                tu.start.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP),
            ),
            _ => return None,
        };

        let start_idx = list.partition_point(|e| e.tss < lo_tss);
        let mut best: Option<(u32, &'a str)> = None;
        for e in &list[start_idx..] {
            if e.tss > hi_tss {
                break;
            }
            if let Some(dist) = divergent_prompt_tss_distance(tu, &e.st.candidate) {
                let gid = e.st.gene_id.as_str();
                let replace = match best {
                    None => true,
                    Some((best_d, best_gid)) => dist < best_d || (dist == best_d && gid < best_gid),
                };
                if replace {
                    best = Some((dist, gid));
                }
            }
        }
        best.map(|(_, gid)| gid)
    }
}

fn has_span_overlap(list: &[MatureSpanEntry<'_>], qs: u32, qe: u32) -> bool {
    if qs >= qe || list.is_empty() {
        return false;
    }
    let hi = list.partition_point(|e| e.start < qe);
    let mut i = hi;
    while i > 0 {
        if list[i - 1].prefix_max_end <= qs {
            break;
        }
        i -= 1;
        if list[i].end > qs {
            return true;
        }
    }
    false
}

fn divergent_prompt_tss_distance(tu: &NascentTu, mature: &CandidateTranscript) -> Option<u32> {
    match (mature.strand, tu.strand) {
        (Strand::Plus, Strand::Minus) => {
            // Mature TSS at `mature.start`; divergent `-` TU TSS at `tu.end` upstream (<= mature.start + tol).
            if tu.start < mature.start
                && tu.end <= mature.start.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP)
            {
                let dist = mature.start.abs_diff(tu.end);
                if dist <= DIVERGENT_PROMPT_UPSTREAM_BP {
                    return Some(dist);
                }
            }
            None
        }
        (Strand::Minus, Strand::Plus) => {
            // Mature TSS at `mature.end`; divergent `+` TU TSS at `tu.start` upstream (>= mature.end - tol).
            if tu.end > mature.end
                && tu.start.saturating_add(DIVERGENT_TSS_OVERLAP_TOL_BP) >= mature.end
            {
                let dist = tu.start.abs_diff(mature.end);
                if dist <= DIVERGENT_PROMPT_UPSTREAM_BP {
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

#[cfg(test)]
mod nascent_scorer_tests {
    use super::*;
    use crate::types::NdrTuMeta;

    fn mk_mature(
        chrom_id: usize,
        start: u32,
        end: u32,
        strand: Strand,
        exons: Vec<(u32, u32)>,
        gene_id: &str,
    ) -> ScoredTranscript {
        ScoredTranscript {
            candidate: CandidateTranscript {
                chrom_id,
                start,
                end,
                strand,
                exons,
                weights_per_sample: vec![15.0],
                present_prob_per_sample: vec![0.99],
                samples_active: 1,
                cov_mean: 15.0,
                tpm_mean: 100.0,
                ..Default::default()
            },
            raw_logit: 3.0,
            adj_logit: 3.0,
            conf: 0.95,
            passed_cutoff: true,
            gene_id: gene_id.to_string(),
            transcript_id: format!("{gene_id}.1"),
        }
    }

    fn mk_tu(chrom_id: usize, start: u32, end: u32, strand: Strand) -> NascentTu {
        NascentTu {
            chrom_id,
            start,
            end,
            strand,
            tu_class: TuClass::NascentTu,
            nascent_rate: 2.5,
            pause_index: 4.0,
            ttz_end: Some(if strand == Strand::Minus { start } else { end }),
            conf: 0.92,
            paired_gene_id: None,
            per_sample_rate: vec![2.5],
            per_sample_prob: vec![0.95],
            samples_active: 1,
            ndr_meta: None,
        }
    }

    #[test]
    fn b8b_n0_preserves_long_nascent_tu_and_classifies_ernas_and_prompts() {
        // 1. Long 12 kb productive gene body on Plus [10_000, 22_000) + short 600 bp divergent PROMPT [9_200, 9_800) Minus
        let mut long_gene = mk_tu(0, 10_000, 22_000, Strand::Plus);
        long_gene.ndr_meta = Some(NdrTuMeta {
            ndr_center: Some(9_900),
            ndr_width: 200,
            is_paused_only: false,
            ttz_start: Some(21_000),
            paired_arm_id: Some("ARM_0_9200_9800_-".to_string()),
            symmetry_score: 0.4,
        });
        let mut short_prompt = mk_tu(0, 9_200, 9_800, Strand::Minus);
        short_prompt.ndr_meta = Some(NdrTuMeta {
            ndr_center: Some(9_900),
            ndr_width: 200,
            is_paused_only: false,
            ttz_start: None,
            paired_arm_id: Some("ARM_0_10000_22000_+".to_string()),
            symmetry_score: 0.4,
        });

        // 2. Unpaired 5.5 kb long gene body on Plus [40_000, 45_500) -> MUST stay NascentTu!
        let unpaired_long = mk_tu(0, 40_000, 45_500, Strand::Plus);

        // 3. Symmetric bidirectional eRNA pair (< 3 kb): [60_000, 60_800) Minus & [61_050, 61_850) Plus
        let erna_m = mk_tu(0, 60_000, 60_800, Strand::Minus);
        let erna_p = mk_tu(0, 61_050, 61_850, Strand::Plus);

        // 4. Short unpaired enhancer (< 3 kb): [80_000, 81_200) Plus -> UnidirectionalErna
        let uni_erna = mk_tu(0, 80_000, 81_200, Strand::Plus);

        let scored = score_nascent_tus(
            vec![
                long_gene,
                short_prompt,
                unpaired_long,
                erna_m,
                erna_p,
                uni_erna,
            ],
            &[],
        );
        assert_eq!(scored.len(), 6);

        let s_prompt = scored.iter().find(|s| s.tu.start == 9_200).unwrap();
        let s_long = scored.iter().find(|s| s.tu.start == 10_000).unwrap();
        let s_unpaired_long = scored.iter().find(|s| s.tu.start == 40_000).unwrap();
        let s_erna_m = scored.iter().find(|s| s.tu.start == 60_000).unwrap();
        let s_erna_p = scored.iter().find(|s| s.tu.start == 61_050).unwrap();
        let s_uni = scored.iter().find(|s| s.tu.start == 80_000).unwrap();

        assert_eq!(s_long.tu.tu_class, TuClass::NascentTu);
        assert_eq!(s_prompt.tu.tu_class, TuClass::DivergentPrompt);
        assert_eq!(
            s_prompt.tu.paired_gene_id.as_deref(),
            Some(s_long.gene_id.as_str())
        );
        // Temporary ARM_ partner IDs upgraded cleanly to final CONF.NG<k> IDs
        assert_eq!(
            s_prompt
                .tu
                .ndr_meta
                .as_ref()
                .and_then(|m| m.paired_arm_id.as_deref()),
            Some(s_long.gene_id.as_str())
        );
        assert_eq!(
            s_long
                .tu
                .ndr_meta
                .as_ref()
                .and_then(|m| m.paired_arm_id.as_deref()),
            Some(s_prompt.gene_id.as_str())
        );
        assert_eq!(s_unpaired_long.tu.tu_class, TuClass::NascentTu);
        assert_eq!(s_erna_m.tu.tu_class, TuClass::BidirectionalErna);
        assert_eq!(s_erna_p.tu.tu_class, TuClass::BidirectionalErna);
        assert_eq!(s_uni.tu.tu_class, TuClass::UnidirectionalErna);
    }

    #[test]
    fn b8c_joint_suppresses_5pct_exonic_multi_exon_gene_body_while_keeping_prompt() {
        // 5%-exonic human-like multi-exon gene on Plus [10_000, 30_000):
        // 4 exons of 250 bp each = 1,000 bp exonic / 20,000 bp span = 5.0% exonic!
        let mature = mk_mature(
            0,
            10_000,
            30_000,
            Strand::Plus,
            vec![
                (10_000, 10_250),
                (16_000, 16_250),
                (23_000, 23_250),
                (29_750, 30_000),
            ],
            "CONF.G1",
        );

        // 1. Full-length nascent gene-body TU + 1.5 kb TTZ: [10_000, 31_500) Plus -> exonic_ov/tu_len = 4.6% << 50%,
        //    but genomic span overlap = 20_000 / 20_000 = 100% -> MUST be suppressed!
        let gene_body_tu = mk_tu(0, 10_000, 31_500, Strand::Plus);

        // 2. Partial nascent gene-body TU covering exon 1 + intron 1 + exon 2: [10_000, 18_000) Plus -> MUST be suppressed!
        let partial_body_tu = mk_tu(0, 10_000, 18_000, Strand::Plus);

        // 3. Upstream divergent PROMPT on Minus [8_300, 8_750) (1,250 bp upstream of TSS 10_000, inside [-2000, +200]) -> KEPT + linked!
        let prompt_tu = mk_tu(0, 8_300, 8_750, Strand::Minus);

        // 4. Distal bidirectional eRNA pair at [90_000, 91_800) -> KEPT!
        let mut erna_m = mk_tu(0, 90_000, 90_700, Strand::Minus);
        erna_m.tu_class = TuClass::BidirectionalErna;
        let mut erna_p = mk_tu(0, 90_900, 91_600, Strand::Plus);
        erna_p.tu_class = TuClass::BidirectionalErna;

        let scored = score_nascent_tus(
            vec![gene_body_tu, partial_body_tu, prompt_tu, erna_m, erna_p],
            &[mature],
        );

        assert_eq!(
            scored.len(),
            3,
            "both full and partial 5%-exonic gene-body TUs must be suppressed; got {scored:?}"
        );
        assert!(
            !scored
                .iter()
                .any(|s| s.tu.strand == Strand::Plus && s.tu.start == 10_000),
            "5%-exonic gene-body TU leaked into nascent output"
        );
        let kept_prompt = scored.iter().find(|s| s.tu.start == 8_300).unwrap();
        assert_eq!(kept_prompt.tu.tu_class, TuClass::DivergentPrompt);
        assert_eq!(kept_prompt.tu.paired_gene_id.as_deref(), Some("CONF.G1"));
        assert_eq!(scored[1].tu.tu_class, TuClass::BidirectionalErna);
        assert_eq!(scored[2].tu.tu_class, TuClass::BidirectionalErna);
    }

    #[test]
    fn b8c_sweepline_handles_many_mature_genes_deterministically() {
        let mut mature = Vec::new();
        let mut tus = Vec::new();
        for i in 0..500_u32 {
            let base = 10_000 + i * 25_000;
            let gid = format!("CONF.G{}", i + 1);
            mature.push(mk_mature(
                0,
                base,
                base + 12_000,
                Strand::Plus,
                vec![(base, base + 200), (base + 11_800, base + 12_000)],
                &gid,
            ));
            // Same-strand full gene-body TU -> suppressed
            tus.push(mk_tu(0, base, base + 13_000, Strand::Plus));
            // Upstream divergent PROMPT -> kept & paired
            tus.push(mk_tu(0, base - 700, base - 150, Strand::Minus));
        }

        let mut rev_tus = tus.clone();
        rev_tus.reverse();

        let out_fwd = score_nascent_tus(tus, &mature);
        let out_rev = score_nascent_tus(rev_tus, &mature);
        assert_eq!(out_fwd, out_rev);
        assert_eq!(out_fwd.len(), 500);
        for (i, snt) in out_fwd.iter().enumerate() {
            assert_eq!(snt.tu.tu_class, TuClass::DivergentPrompt);
            assert_eq!(
                snt.tu.paired_gene_id.as_deref(),
                Some(format!("CONF.G{}", i + 1).as_str())
            );
        }
    }
}
