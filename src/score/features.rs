use std::collections::{BTreeMap, HashSet};

use crate::io::FastaStore;
use crate::types::{
    CandidateTranscript, CohortCalibration, EdgeKind, ExonNode, GraphEdge, IdentifiabilityCert,
    SpliceGraph, Strand, PATH_GLOBAL_DIM, PATH_TOKEN_DIM,
};

const MAX_TTZ_DOWNSTREAM_DIST: u32 = 100_000;
const MAX_TSS_PAUSE_DIST: f32 = 1000.0;
const ISOFORM_TSS_PAUSE_WINDOW_BP: u32 = 150;
const TOTAL_RNA_PRE_MRNA_MIN: f32 = 0.08;
const TTZ_CLEAVAGE_SUPPORT_DIST_BP: u32 = 500;

/// Number of depth-normalized global feature slots (`g[36..40]` in extended 48-dim schema).
pub const PATH_DEPTH_NORM_DIM: usize = 4;

// Conserved mammalian/eukaryotic polyA hexamers (Beaudoing et al. / Tian et al.)
const TOP_POLYA_VARIANTS: [&[u8; 6]; 11] = [
    b"TATAAA", b"AGTAAA", b"AAGAAA", b"AATATA", b"AATACA", b"CATAAA", b"GATAAA", b"AATGAA",
    b"TTTAAA", b"ACTAAA", b"AATAGA",
];

/// Populate `token_features` (`[f32; 12]` per exon) and `global_features` (`[f32; 48]`)
/// on `candidate` (12 per-exon token features and 48 global, locus-context, Track C,
/// depth-normalized, SNV-phasing, SE-specificity, and cohort-context features).
///
/// If `candidate.tpm_per_sample` is empty while `weights_per_sample` is populated,
/// provisional local TPM values are computed temporarily until `score_candidates`
/// refreshes cohort-wide TPM across all loci.
/// If `candidate.locus_bg_ratio <= 0.0`, it is computed from `graph.locus_bg_per_sample`
/// and `calib.rna[s].mu_bg`.
pub fn populate_path_features(
    graph: &SpliceGraph,
    candidate: &mut CandidateTranscript,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) {
    let k = candidate.exons.len();
    let n_rna = effective_feature_samples(candidate, calib);

    // Ensure locus_bg_ratio is populated if caller left it <= 0.
    if !candidate.locus_bg_ratio.is_finite() || candidate.locus_bg_ratio <= 0.0 {
        candidate.locus_bg_ratio = compute_locus_bg_ratio(graph, candidate, calib);
    }

    if k == 0 {
        candidate.token_features.clear();
        candidate.global_features = [0.0; PATH_GLOBAL_DIM];
        return;
    }

    let active_samples = select_active_samples(candidate, n_rna);

    // Per-exon, per-sample stats extracted from overlapping SpliceGraph ExonNodes.
    let mut exon_cov = vec![vec![0.0_f32; n_rna]; k];
    let mut exon_cov_cv = vec![vec![0.0_f32; n_rna]; k];
    let mut exon_adj_intron = vec![vec![0.0_f32; n_rna]; k];

    for (ei, &(es, ee)) in candidate.exons.iter().enumerate() {
        let exon_len = ee.saturating_sub(es);
        let mut total_ov: u64 = 0;

        for node in &graph.exons {
            if node.start < ee && node.end > es {
                let ov = (node.end.min(ee) - node.start.max(es)) as u64;
                if ov == 0 {
                    continue;
                }
                total_ov += ov;
                for s in 0..n_rna {
                    let ov_f = ov as f32;
                    exon_cov[ei][s] += ov_f * node.cov_per_sample.get(s).copied().unwrap_or(0.0);
                    exon_cov_cv[ei][s] +=
                        ov_f * node.cov_cv_per_sample.get(s).copied().unwrap_or(0.0);
                    exon_adj_intron[ei][s] += ov_f
                        * node
                            .adj_intron_cov_per_sample
                            .get(s)
                            .copied()
                            .unwrap_or(0.0);
                }
            }
        }

        if total_ov > 0 {
            let denom = total_ov as f32;
            for s in 0..n_rna {
                exon_cov[ei][s] /= denom;
                exon_cov_cv[ei][s] = if exon_len <= 1 {
                    0.0
                } else {
                    (exon_cov_cv[ei][s] / denom).max(0.0)
                };
                exon_adj_intron[ei][s] /= denom;
            }
        } else {
            for s in 0..n_rna {
                exon_cov[ei][s] = candidate.weights_per_sample.get(s).copied().unwrap_or(0.0);
                exon_cov_cv[ei][s] = 0.0;
                exon_adj_intron[ei][s] = locus_bg_for_sample(graph, calib, s);
            }
        }
    }

    // Build 12-dim token features per exon and track unlogged mean active normalized cov & phasing.
    let mut tokens = Vec::with_capacity(k);
    let mut mean_active_norm_exon_covs = Vec::with_capacity(k);
    let mut phased_junc_count: usize = 0;

    for ei in 0..k {
        let (es, ee) = candidate.exons[ei];
        let exon_len = ee.saturating_sub(es) as f32;

        let (mean_norm_cov, mean_cv, mean_contrast) = if active_samples.is_empty() || n_rna == 0 {
            (0.0_f32, 0.0_f32, 0.0_f32)
        } else {
            let m = active_samples.len() as f32;
            let mut sum_norm_cov = 0.0_f32;
            let mut sum_cv = 0.0_f32;
            let mut sum_contrast = 0.0_f32;

            for &s in &active_samples {
                let norm_s = sample_norm(calib, s);
                let mu_bg = calib.rna.get(s).map(|r| r.mu_bg.max(0.0)).unwrap_or(0.05);
                let eps = ((2.0 * mu_bg) / norm_s.max(1.0)).clamp(0.005, 0.05);
                let norm_cov = exon_cov[ei][s].max(0.0) / norm_s;
                sum_norm_cov += norm_cov;
                sum_cv += exon_cov_cv[ei][s].max(0.0);

                let bg_raw = if k == 1 {
                    locus_bg_for_sample(graph, calib, s)
                } else {
                    exon_adj_intron[ei][s].max(0.0)
                };
                let norm_bg = bg_raw / norm_s;
                sum_contrast += norm_cov / (norm_bg + eps);
            }

            (sum_norm_cov / m, sum_cv / m, sum_contrast / m)
        };

        mean_active_norm_exon_covs.push(mean_norm_cov);

        let is_first = if ei == 0 { 1.0 } else { 0.0 };
        let is_last = if ei + 1 == k { 1.0 } else { 0.0 };
        let has_next = if ei + 1 < k { 1.0 } else { 0.0 };

        let (
            log_junc_support,
            junc_overhang_entropy,
            junc_canonical_logodds,
            junc_phasing_ratio,
            junc_active_sample_frac,
        ) = if ei + 1 < k {
            let donor = candidate.exons[ei].1;
            let acceptor = candidate.exons[ei + 1].0;
            let edge = find_junction_edge(graph, donor, acceptor);

            let (sup, ent, phase, act_frac) = match edge {
                Some(e) => (
                    e.junc_support.max(0.0).ln_1p(),
                    if e.overhang_entropy.is_finite() {
                        e.overhang_entropy.clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    e.junc_phasing_ratio.clamp(0.0, 1.0),
                    e.junc_active_sample_frac.clamp(0.0, 1.0),
                ),
                None => (0.0, 0.0, 0.0, 0.0),
            };
            if phase > 0.0 {
                phased_junc_count += 1;
            }
            let canon_lo = match fasta {
                Some(fa) => fasta_splice_dinuc_logodds(
                    fa,
                    candidate.chrom_id,
                    donor,
                    acceptor,
                    candidate.strand,
                ),
                None => 0.0,
            };
            (sup, ent, canon_lo, phase, act_frac)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let mut tok = [0.0_f32; PATH_TOKEN_DIM];
        tok[0] = exon_len.ln_1p();
        tok[1] = mean_norm_cov.max(0.0).ln_1p();
        tok[2] = if exon_len <= 1.0 { 0.0 } else { mean_cv };
        tok[3] = mean_contrast.max(0.0).ln_1p();
        tok[4] = is_first;
        tok[5] = is_last;
        tok[6] = has_next;
        tok[7] = log_junc_support;
        tok[8] = junc_overhang_entropy;
        tok[9] = junc_canonical_logodds;
        tok[10] = junc_phasing_ratio;
        tok[11] = junc_active_sample_frac;
        tokens.push(tok);
    }

    candidate.token_features = tokens;

    // Global features (22 dims)
    let mut g = [0.0_f32; PATH_GLOBAL_DIM];

    // 0 & 1: max_sample_tpm & second_max_sample_tpm
    let (max_tpm, second_tpm) = top2_tpm(candidate, calib);
    g[0] = max_tpm.max(0.0).ln_1p();
    g[1] = if n_rna > 1 {
        second_tpm.max(0.0).ln_1p()
    } else {
        0.0
    };

    // 2: active_sample_frac (# samples with present_prob >= 0.5 / N)
    let prob_active_cnt = if n_rna == 0 {
        0
    } else {
        (0..n_rna)
            .filter(|&s| {
                candidate
                    .present_prob_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    >= 0.5
            })
            .count()
    };
    g[2] = if n_rna > 0 {
        (prob_active_cnt as f32) / (n_rna as f32)
    } else {
        0.0
    };

    // 3: max_single_sample_evidence = max_s(log1p(w_s / norm_s) * present_prob_s)
    let mut max_single_ev = 0.0_f32;
    for s in 0..n_rna {
        let w_s = candidate
            .weights_per_sample
            .get(s)
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        let p_s = candidate
            .present_prob_per_sample
            .get(s)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let norm_s = sample_norm(calib, s);
        let ev = (w_s / norm_s).ln_1p() * p_s;
        if ev > max_single_ev {
            max_single_ev = ev;
        }
    }
    g[3] = max_single_ev;

    // 4: log1p(median_active_cov) (scale-normalized w_s / norm_s across active samples)
    let mut active_covs: Vec<f32> = active_samples
        .iter()
        .map(|&s| {
            let w_s = candidate
                .weights_per_sample
                .get(s)
                .copied()
                .unwrap_or(0.0)
                .max(0.0);
            w_s / sample_norm(calib, s)
        })
        .collect();
    g[4] = median_f32(&mut active_covs).max(0.0).ln_1p();

    // 5: cross_sample_exon_pearson (1.0 if active_samples < 2 or single-exon)
    g[5] = if k < 2 || active_samples.len() < 2 {
        1.0
    } else {
        let profiles: Vec<Vec<f32>> = active_samples
            .iter()
            .map(|&s| {
                let norm_s = sample_norm(calib, s);
                (0..k).map(|ei| exon_cov[ei][s].max(0.0) / norm_s).collect()
            })
            .collect();
        let mut sum_r = 0.0_f64;
        let mut pairs = 0_usize;
        for a in 0..profiles.len() {
            for b in (a + 1)..profiles.len() {
                sum_r += pearson_corr(&profiles[a], &profiles[b]) as f64;
                pairs += 1;
            }
        }
        if pairs > 0 {
            (sum_r / pairs as f64) as f32
        } else {
            1.0
        }
    };

    // 6: signed norm_delta_mdl_per_exon = asinh((-delta_mdl_on_removal) / num_exons).clamp(-15, 15)
    g[6] = if candidate.delta_mdl_on_removal.is_finite() {
        ((-candidate.delta_mdl_on_removal) / (k as f32))
            .asinh()
            .clamp(-15.0, 15.0)
    } else {
        0.0
    };

    // 7: phased_junc_frac (1.0 if single-exon, 0.5 neutral for 2-exon)
    g[7] = if k <= 1 {
        1.0
    } else if k == 2 {
        0.5
    } else {
        (phased_junc_count as f32) / ((k - 1) as f32)
    };

    // 8: exon_cov_gini (0.0 if single-exon)
    g[8] = if k <= 1 {
        0.0
    } else {
        gini_coefficient(&mean_active_norm_exon_covs)
    };

    // 9 & 10: p_tss & p_tes
    g[9] = if candidate.p_tss.is_finite() {
        candidate.p_tss.clamp(0.0, 1.0)
    } else {
        0.0
    };
    g[10] = if candidate.p_tes.is_finite() {
        candidate.p_tes.clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 11 & 12: fasta_polya_logodds & fasta_atract_penalty (0.0 without -f)
    let suppress_atract =
        has_total_rna_support(candidate, calib) || has_ttz_cleavage_support(graph, candidate);
    let (polya_lo, atract_pen) = match fasta {
        Some(fa) => {
            let polya = fasta_polya_logodds(
                fa,
                candidate.chrom_id,
                candidate.start,
                candidate.end,
                candidate.strand,
            );
            let atract = fasta_atract_penalty_gated(
                fa,
                candidate.chrom_id,
                candidate.start,
                candidate.end,
                candidate.strand,
                polya,
                suppress_atract,
            );
            (polya, atract)
        }
        None => (0.0, 0.0),
    };
    g[11] = polya_lo;
    g[12] = atract_pen;

    // 13..=17: isoform-specific nascent features (zeroed when !graph.has_nascent_locus
    // or when the isoform's active RNA samples have no matched nascent tracks).
    if graph.has_nascent_locus {
        let has_per_node_pause =
            graph.nascent_tss_pause_per_node.len() == graph.exons.len() && !graph.exons.is_empty();
        let has_per_node_ttz =
            graph.nascent_ttz_drop_per_node.len() == graph.exons.len() && !graph.exons.is_empty();
        let has_per_edge_rate = graph.nascent_intron_rate_per_edge.len() == graph.edges.len()
            && !graph.edges.is_empty();
        let has_isoform_nascent_maps = has_per_node_pause
            || has_per_node_ttz
            || has_per_edge_rate
            || candidate.kinetics.is_some();

        let has_affinity_info = calib.num_nascent() > 0 && !calib.affinity.matched.is_empty();
        let matched_tracks: Vec<usize> = if has_affinity_info {
            (0..calib.num_nascent())
                .filter(|&m| {
                    active_samples
                        .iter()
                        .any(|&s| calib.affinity.is_matched(s, m))
                })
                .collect()
        } else {
            (0..calib.num_nascent()).collect()
        };

        if has_isoform_nascent_maps
            && has_affinity_info
            && !active_samples.is_empty()
            && matched_tracks.is_empty()
        {
            candidate.nascent_matched = false;
            candidate.nascent_rate = 0.0;
            candidate.pause_index = 0.0;
            candidate.nascent_tss = None;
            g[13] = 0.0;
            g[14] = 0.0;
            g[15] = 0.0;
            g[16] = 0.0;
            g[17] = 0.0;
        } else if has_isoform_nascent_maps {
            let tss_node_idx = find_isoform_tss_node_idx(graph, candidate);
            let tes_node_idx = find_isoform_tes_node_idx(graph, candidate);

            let n_rate = if let Some(ref kin) = candidate.kinetics {
                if kin.synthesis_rate.is_finite() {
                    kin.synthesis_rate.max(0.0)
                } else {
                    0.0
                }
            } else if has_per_edge_rate {
                isoform_edge_nascent_rate(graph, candidate, calib, &matched_tracks)
            } else if candidate.nascent_rate > 0.0 {
                candidate.nascent_rate
            } else if candidate.nascent_matched {
                graph.nascent_rate_locus
            } else {
                0.0
            };

            let (p_idx, node_pause_opt) = if has_per_node_pause {
                if let Some(ti) = tss_node_idx {
                    let node_pause = graph.nascent_tss_pause_per_node[ti].max(0.0);
                    let pi = (node_pause / n_rate.max(0.05)).max(0.0);
                    (pi, Some(node_pause))
                } else {
                    (0.0, Some(0.0))
                }
            } else if candidate.pause_index > 0.0 {
                (candidate.pause_index, None)
            } else if candidate.nascent_matched {
                (graph.pause_index_locus, None)
            } else {
                (0.0, None)
            };

            let ttz_ok = if has_per_node_ttz {
                isoform_ttz_consistent(graph, candidate, tes_node_idx)
            } else {
                is_ttz_consistent(graph, candidate)
            };

            let pause_dist_feat = if let Some(node_pause) = node_pause_opt {
                isoform_tss_pause_dist_feature(
                    graph,
                    candidate,
                    calib,
                    &matched_tracks,
                    node_pause,
                    p_idx,
                )
            } else {
                tss_pause_dist_feature(graph, candidate)
            };

            candidate.nascent_matched = true;
            candidate.nascent_rate = n_rate;
            candidate.pause_index = p_idx;
            if node_pause_opt.is_some() && pause_dist_feat <= 0.0 {
                let is_locus_tss = is_at_locus_tss(graph, candidate);
                if !is_locus_tss || node_pause_opt.unwrap_or(0.0) <= 0.10 {
                    candidate.nascent_tss = None;
                }
            }

            let has_any_iso_nascent =
                n_rate > 0.0 || p_idx > 0.0 || ttz_ok || pause_dist_feat > 0.0;
            g[13] = n_rate.max(0.0).ln_1p();
            g[14] = p_idx.max(0.0).ln_1p();
            g[15] = if ttz_ok { 1.0 } else { 0.0 };
            g[16] = pause_dist_feat;
            g[17] = if has_any_iso_nascent { 1.0 } else { 0.0 };
        } else {
            let n_rate = if candidate.nascent_rate > 0.0 {
                candidate.nascent_rate
            } else if candidate.nascent_matched {
                graph.nascent_rate_locus
            } else {
                0.0
            };
            let p_idx = if candidate.pause_index > 0.0 {
                candidate.pause_index
            } else if candidate.nascent_matched {
                graph.pause_index_locus
            } else {
                0.0
            };

            g[13] = n_rate.max(0.0).ln_1p();
            g[14] = p_idx.max(0.0).ln_1p();
            g[15] = if is_ttz_consistent(graph, candidate) {
                1.0
            } else {
                0.0
            };
            g[16] = tss_pause_dist_feature(graph, candidate);
            g[17] = 1.0;
        }
    } else {
        g[13] = 0.0;
        g[14] = 0.0;
        g[15] = 0.0;
        g[16] = 0.0;
        g[17] = 0.0;
    }

    // 18..=21: modality & metadata indicators
    g[18] = if fasta.is_some() { 1.0 } else { 0.0 };
    g[19] = if k <= 1 { 1.0 } else { 0.0 };
    g[20] = if n_rna > 1 { 1.0 } else { 0.0 };
    g[21] = if candidate.is_guide_seeded { 1.0 } else { 0.0 };

    // 22..=28: default singleton (M=1) sibling-relative locus context features
    // (overwritten across multi-candidate loci by `populate_locus_relative_features`)
    let cov_proxy = g[4].max(0.0).exp_m1();
    g[22] = 0.0;
    g[23] = cov_proxy / cov_proxy.max(1e-3);
    g[24] = 1.0;
    g[25] = 0.0;
    g[26] = 0.0;
    g[27] = 0.0;
    g[28] = 2.0_f32.ln();

    // 29..=35: Identifiability, long-read support, and coupled kinetic features
    g[29] = if candidate.identifiability.identifiability_score.is_finite() {
        candidate
            .identifiability
            .identifiability_score
            .clamp(0.0, 1.0)
    } else {
        1.0
    };
    g[30] = if candidate.identifiability.safe_core_frac.is_finite() {
        candidate.identifiability.safe_core_frac.clamp(0.0, 1.0)
    } else {
        1.0
    };
    g[31] = if candidate.identifiability.total_bubbles > 0 {
        ((candidate.identifiability.phased_bubbles as f32)
            / (candidate.identifiability.total_bubbles as f32))
            .clamp(0.0, 1.0)
    } else {
        1.0
    };
    g[32] = if candidate.long_read_support.is_finite() {
        candidate.long_read_support.max(0.0).ln_1p()
    } else {
        0.0
    };
    g[33] = if calib.num_long_reads() > 0 { 1.0 } else { 0.0 };
    if graph.has_nascent_locus && candidate.nascent_matched && g[17] > 0.0 {
        if let Some(ref kin) = candidate.kinetics {
            g[34] = if kin.cotx_splicing_eff.is_finite() {
                kin.cotx_splicing_eff.clamp(0.0, 1.0)
            } else {
                0.0
            };
            g[35] = if kin.relative_half_life.is_finite() {
                kin.relative_half_life.max(0.0).ln_1p()
            } else {
                0.0
            };
        }
    }

    // 36..=39: Library-depth-normalized features (Track 2)
    let dn = compute_depth_normalized_features(graph, candidate, calib);
    g[36..40].copy_from_slice(&dn);

    // 40..=41: Heterozygous SNV haplotype phasing features (Track 1)
    let snv = compute_snv_phasing_features(&candidate.identifiability);
    g[40..42].copy_from_slice(&snv);

    // 42..=45: Single-exon biological specificity features (Track 4; g[45] updated per locus
    // in `populate_locus_relative_features_group`)
    let se_spec = compute_se_specificity_features(graph, candidate, calib, fasta, 0.0);
    g[42..46].copy_from_slice(&se_spec);

    // 46..=47: Locus background ratio & cohort RNA replicate scale (Track 5)
    g[46] = candidate.locus_bg_ratio.clamp(1.0, 1e9).ln();
    g[47] = (n_rna as f32).ln_1p();

    candidate.global_features = g;
}

/// Compute the 2 Track-1 SNV haplotype phasing features reserved for Stage-2
/// extended `PathScorerNet` slots `g[40..42]`:
/// - `g[40] = snv_phased_bubble_frac`: `snv_phased_bubbles / total_bubbles` in `[0, 1]`
///   when `total_bubbles > 0`, else `0.0`.
/// - `g[41] = log1p_snv_haplotype_support`: `ln(1 + max(0, snv_haplotype_support))`.
#[inline]
pub fn compute_snv_phasing_features(cert: &IdentifiabilityCert) -> [f32; 2] {
    let frac = if cert.total_bubbles > 0 {
        ((cert.snv_phased_bubbles as f32) / (cert.total_bubbles as f32)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let log_sup = if cert.snv_haplotype_support.is_finite() {
        cert.snv_haplotype_support.max(0.0).ln_1p()
    } else {
        0.0
    };
    [frac, log_sup]
}

/// Compute the 4 library-depth-normalized global features (`g[36..40]` in the v2.0 48-dim
/// unified `PathScorerNet` global schema) with bit-exact parity to
/// `training/features.py::compute_depth_normalized_features`:
/// - `[0]` (`g[36]`): `log1p_active_depth = ln(1 + active_depth)` where `active_depth = sum_{s in active} d_s`
///   and `d_s = mapped_bp_s / active_chrom_bp_s` (fallback `max(0.05, norm_factor_s / 10.0)`).
/// - `[1]` (`g[37]`): `log1p_min_junc_depth_norm = ln(1 + min_junc_support / max(0.10, 10 * active_depth))` (`0.0` if `k < 2`).
/// - `[2]` (`g[38]`): `log1p_med_junc_depth_norm = ln(1 + med_junc_support / max(0.10, 10 * active_depth))` (`0.0` if `k < 2`).
/// - `[3]` (`g[39]`): `log1p_cov_snr = ln(1 + max_{s in active}(w_s / max(locus_bg_s, mu_bg_s, 0.05)))`.
pub fn compute_depth_normalized_features(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
    calib: &CohortCalibration,
) -> [f32; PATH_DEPTH_NORM_DIM] {
    let k = candidate.exons.len();
    let n_rna = effective_feature_samples(candidate, calib);
    if k == 0 || n_rna == 0 {
        return [0.0; PATH_DEPTH_NORM_DIM];
    }

    let mut depth_samples = select_active_samples(candidate, n_rna);
    if depth_samples.is_empty() && n_rna > 0 {
        depth_samples = (0..n_rna).collect();
    }

    let active_depth: f32 = if n_rna == 0 {
        0.0
    } else {
        let mut sum = 0.0_f64;
        for &s in &depth_samples {
            let d_s = calib
                .rna
                .get(s)
                .map(|rc| {
                    rc.effective_active_depth().unwrap_or_else(|| {
                        if rc.norm_factor.is_finite() {
                            (rc.norm_factor / 10.0).max(0.05)
                        } else {
                            0.05
                        }
                    })
                })
                .unwrap_or(0.05);
            if d_s.is_finite() && d_s > 0.0 {
                sum += d_s as f64;
            }
        }
        sum as f32
    };

    let junc_scale = (10.0_f32 * active_depth).max(0.10);
    let g36 = if n_rna == 0 {
        0.0
    } else {
        active_depth.max(0.0).ln_1p()
    };

    let (g37, g38) = if k < 2 {
        (0.0, 0.0)
    } else {
        let mut supports = Vec::with_capacity(k - 1);
        for ei in 0..(k - 1) {
            let donor = candidate.exons[ei].1;
            let acceptor = candidate.exons[ei + 1].0;
            let sup = find_junction_edge(graph, donor, acceptor)
                .map(|e| {
                    if e.junc_support.is_finite() {
                        e.junc_support.max(0.0)
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            supports.push(sup);
        }
        let min_sup = supports
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
            .max(0.0);
        let med_sup = median_f32(&mut supports).max(0.0);
        (
            (min_sup / junc_scale).ln_1p(),
            (med_sup / junc_scale).ln_1p(),
        )
    };

    let g39 = if n_rna == 0 {
        0.0
    } else {
        let mut max_snr = 0.0_f32;
        for &s in &depth_samples {
            let w_raw = candidate.weights_per_sample.get(s).copied().unwrap_or(0.0);
            let w_s = if w_raw.is_finite() {
                w_raw.max(0.0)
            } else {
                0.0
            };
            let loc_raw = graph.locus_bg_per_sample.get(s).copied().unwrap_or(0.0);
            let loc_bg = if loc_raw.is_finite() {
                loc_raw.max(0.0)
            } else {
                0.0
            };
            let mu_raw = calib.rna.get(s).map(|r| r.mu_bg).unwrap_or(0.0);
            let mu_bg = if mu_raw.is_finite() {
                mu_raw.max(0.0)
            } else {
                0.0
            };
            let denom = loc_bg.max(mu_bg).max(0.05);
            let snr = w_s / denom;
            if snr > max_snr {
                max_snr = snr;
            }
        }
        max_snr.max(0.0).ln_1p()
    };

    [g36, g37, g38, g39]
}

/// Convenience helper to populate features for all candidates in a locus `SpliceGraph`.
pub fn populate_locus_path_features(
    graph: &SpliceGraph,
    candidates: &mut [CandidateTranscript],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
) {
    for cand in candidates.iter_mut() {
        populate_path_features(graph, cand, calib, fasta);
    }
    populate_locus_relative_features(candidates);
}

/// Deterministically group candidates into connected overlapping `(chrom_id, strand, [start, end))` loci
/// via sweep-line (`training/features.py::partition_loci_sweepline` parity).
pub fn partition_candidates_loci(candidates: &[CandidateTranscript]) -> Vec<Vec<usize>> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let mut by_cs: BTreeMap<(usize, Strand), Vec<usize>> = BTreeMap::new();
    for (idx, c) in candidates.iter().enumerate() {
        by_cs.entry((c.chrom_id, c.strand)).or_default().push(idx);
    }

    type LocusGroupItem = ((usize, Strand, u32, u32), Vec<usize>);
    let mut raw_groups: Vec<LocusGroupItem> = Vec::new();
    for ((chrom_id, strand), mut idxs) in by_cs {
        idxs.sort_by(|&a, &b| {
            let ca = &candidates[a];
            let cb = &candidates[b];
            ca.start
                .cmp(&cb.start)
                .then_with(|| ca.end.cmp(&cb.end))
                .then_with(|| ca.exons.cmp(&cb.exons))
                .then_with(|| a.cmp(&b))
        });

        let mut cur_group: Vec<usize> = Vec::new();
        let mut cur_start: u32 = 0;
        let mut cur_end: u32 = 0;

        for i in idxs {
            let cs = candidates[i].start;
            let ce = candidates[i].end.max(cs.saturating_add(1));
            if cur_group.is_empty() {
                cur_group.push(i);
                cur_start = cs;
                cur_end = ce;
            } else if cs < cur_end {
                cur_group.push(i);
                if ce > cur_end {
                    cur_end = ce;
                }
            } else {
                raw_groups.push(((chrom_id, strand, cur_start, cur_end), cur_group));
                cur_group = vec![i];
                cur_start = cs;
                cur_end = ce;
            }
        }
        if !cur_group.is_empty() {
            raw_groups.push(((chrom_id, strand, cur_start, cur_end), cur_group));
        }
    }

    raw_groups.sort_by_key(|item| item.0);
    raw_groups.into_iter().map(|(_, grp)| grp).collect()
}

/// Return `true` iff `short_introns` is a strict contiguous slice of `long_introns`.
#[inline]
pub fn is_contiguous_intron_subchain(
    short_introns: &[(u32, u32)],
    long_introns: &[(u32, u32)],
) -> bool {
    let ls = short_introns.len();
    let ll = long_introns.len();
    if ls == 0 || ls >= ll {
        return false;
    }
    long_introns.windows(ls).any(|w| w == short_introns)
}

/// Populate sibling-relative locus context features `global_features[22..29]` across all
/// connected `(chrom_id, strand, [start, end))` loci in `candidates`.
pub fn populate_locus_relative_features(candidates: &mut [CandidateTranscript]) {
    let groups = partition_candidates_loci(candidates);
    for grp in &groups {
        populate_locus_relative_features_group(candidates, grp);
    }
}

/// Populate `global_features[22..29]` for a single pre-partitioned locus group `group_indices`.
///
/// Exact parity with `training/features.py::populate_locus_relative_features`:
/// pure function of `g[0..22]` and `exons`/`introns`.
pub fn populate_locus_relative_features_group(
    candidates: &mut [CandidateTranscript],
    group_indices: &[usize],
) {
    let m = group_indices.len();
    if m == 0 {
        return;
    }

    let mut introns_list: Vec<Vec<(u32, u32)>> = Vec::with_capacity(m);
    let mut tpm_vals: Vec<f64> = Vec::with_capacity(m);
    let mut cov_vals: Vec<f64> = Vec::with_capacity(m);
    let mut abs_dmdl_vals: Vec<f64> = Vec::with_capacity(m);

    for &ci in group_indices {
        let c = &candidates[ci];
        let intr = if !c.introns.is_empty() || c.exons.len() < 2 {
            c.introns.clone()
        } else {
            c.exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
        };
        introns_list.push(intr);

        let k_i = c.exons.len().max(1) as f64;
        let g0 = if c.global_features[0].is_finite() {
            c.global_features[0].max(0.0)
        } else {
            0.0
        };
        let g4 = if c.global_features[4].is_finite() {
            c.global_features[4].max(0.0)
        } else {
            0.0
        };
        let g6 = if c.global_features[6].is_finite() {
            c.global_features[6].max(0.0)
        } else {
            0.0
        };
        tpm_vals.push((g0 as f64).exp_m1());
        cov_vals.push((g4 as f64).exp_m1());
        abs_dmdl_vals.push((g6 as f64).sinh() * k_i);
    }

    // Deterministic descending rank maximizing (tpm, cov, -abs_delta_mdl, -pos)
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        tpm_vals[b]
            .total_cmp(&tpm_vals[a])
            .then_with(|| cov_vals[b].total_cmp(&cov_vals[a]))
            .then_with(|| (-abs_dmdl_vals[b]).total_cmp(&(-abs_dmdl_vals[a])))
            .then_with(|| a.cmp(&b))
    });

    let mut rank_of = vec![0_usize; m];
    for (r, &idx) in order.iter().enumerate() {
        rank_of[idx] = r;
    }

    let top_idx = order[0];
    let top_g0 = candidates[group_indices[top_idx]].global_features[0];
    let top_introns = &introns_list[top_idx];
    let top_intron_set: HashSet<(u32, u32)> = top_introns.iter().copied().collect();
    let max_cov = cov_vals.iter().copied().fold(0.0_f64, f64::max);
    let cov_denom = max_cov.max(1e-3);
    let rank_denom = m.saturating_sub(1).max(1) as f32;
    let log_m = (1.0 + m as f32).ln();

    let host_rt = compute_se_host_intron_readthrough_frac(candidates, group_indices);

    for i in 0..m {
        let ci = group_indices[i];
        let cov_i = cov_vals[i];
        let introns_i = &introns_list[i];

        let g22 = candidates[ci].global_features[0] - top_g0;
        let g23 = (cov_i / cov_denom) as f32;

        let g24 = if introns_i.is_empty() && top_introns.is_empty() {
            1.0_f32
        } else if introns_i.is_empty() || top_introns.is_empty() {
            0.0_f32
        } else {
            let set_i: HashSet<(u32, u32)> = introns_i.iter().copied().collect();
            let inter = set_i.intersection(&top_intron_set).count();
            let union = set_i.union(&top_intron_set).count().max(1);
            (inter as f32) / (union as f32)
        };

        let mut is_sub = 0.0_f32;
        let mut is_sup = 0.0_f32;
        let thresh = 1.5 * cov_i;
        let exons_i = &candidates[ci].exons;
        let has_strong_bounds_i =
            candidates[ci].global_features[9] >= 0.40 && candidates[ci].global_features[10] >= 0.40;

        for j in 0..m {
            if j == i || cov_vals[j] < thresh || cov_vals[j] <= 0.0 {
                continue;
            }
            let introns_j = &introns_list[j];
            if introns_i.is_empty() && !introns_j.is_empty() && !exons_i.is_empty() {
                let es0 = exons_i[0].0;
                let ee0 = exons_i[exons_i.len() - 1].1;
                let exons_j = &candidates[group_indices[j]].exons;
                let any_overlap = exons_j.iter().any(|&(je_s, je_e)| je_s < ee0 && es0 < je_e);
                if any_overlap {
                    let distinct_endpoints_with_bounds = has_strong_bounds_i
                        && exons_j
                            .iter()
                            .filter(|&&(je_s, je_e)| je_s < ee0 && es0 < je_e)
                            .all(|&(je_s, je_e)| {
                                es0.saturating_add(50) <= je_s && ee0 >= je_e.saturating_add(50)
                            });
                    if !distinct_endpoints_with_bounds {
                        is_sub = 1.0;
                    }
                }
            } else if is_contiguous_intron_subchain(introns_i, introns_j) {
                is_sub = 1.0;
            }

            if is_contiguous_intron_subchain(introns_j, introns_i) {
                is_sup = 1.0;
            }

            if is_sub > 0.5 && is_sup > 0.5 {
                break;
            }
        }

        let gf = &mut candidates[ci].global_features;
        gf[22] = g22;
        gf[23] = g23;
        gf[24] = g24;
        gf[25] = is_sub;
        gf[26] = is_sup;
        gf[27] = (rank_of[i] as f32) / rank_denom;
        gf[28] = log_m;
        gf[45] = host_rt[i];
    }
}

/// Compute the deterministic row-major `M * M` pairwise structural relation tensor
/// (`pair_rel[i * M + j] = [overlap_jaccard, is_subchain_of_j, is_superchain_of_j, rel_log_cov_diff]`)
/// for a pre-partitioned locus group `group_indices`.
///
/// Exact parity with `training/features.py::compute_locus_pair_relations`.
pub fn compute_locus_pair_relations(
    candidates: &[CandidateTranscript],
    group_indices: &[usize],
) -> Vec<[f32; 4]> {
    let m = group_indices.len();
    let all_keys: Vec<usize> = (0..m).collect();
    compute_locus_pair_relations_subset(candidates, group_indices, &all_keys)
}

/// Compute the deterministic row-major `M * key_indices.len()` pairwise structural relation tensor
/// (`pair_rel[i * K + kj]` for query `i in 0..M` and key local index `j = key_indices[kj]`)
/// for bounded mega-locus attention (`M > LOCUS_MAX_KEYS`).
pub fn compute_locus_pair_relations_subset(
    candidates: &[CandidateTranscript],
    group_indices: &[usize],
    key_indices: &[usize],
) -> Vec<[f32; 4]> {
    let m = group_indices.len();
    let k_len = key_indices.len();
    if m == 0 || k_len == 0 {
        return Vec::new();
    }

    let mut introns_list: Vec<Vec<(u32, u32)>> = Vec::with_capacity(m);
    let mut intron_sets: Vec<HashSet<(u32, u32)>> = Vec::with_capacity(m);
    let mut g4_vals: Vec<f32> = Vec::with_capacity(m);

    for &ci in group_indices {
        let c = &candidates[ci];
        let intr: Vec<(u32, u32)> = if !c.introns.is_empty() || c.exons.len() < 2 {
            c.introns.clone()
        } else {
            c.exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
        };
        let iset: HashSet<(u32, u32)> = intr.iter().copied().collect();
        introns_list.push(intr);
        intron_sets.push(iset);
        let g4 = c.global_features[4];
        g4_vals.push(if g4.is_finite() { g4 } else { 0.0 });
    }

    let mut out = Vec::with_capacity(m * k_len);
    for i in 0..m {
        let exons_i = &candidates[group_indices[i]].exons;
        let introns_i = &introns_list[i];
        let set_i = &intron_sets[i];
        let g4_i = g4_vals[i];

        for &j in key_indices {
            if i == j {
                out.push([1.0, 0.0, 0.0, 0.0]);
                continue;
            }
            let exons_j = &candidates[group_indices[j]].exons;
            let introns_j = &introns_list[j];
            let set_j = &intron_sets[j];

            // rel[0]: overlap_jaccard
            let rel0 = if !introns_i.is_empty() && !introns_j.is_empty() {
                let inter = set_i.intersection(set_j).count();
                let union = set_i.union(set_j).count().max(1);
                (inter as f32) / (union as f32)
            } else if introns_i.is_empty()
                && introns_j.is_empty()
                && !exons_i.is_empty()
                && !exons_j.is_empty()
            {
                let si = exons_i[0].0;
                let ei = exons_i[exons_i.len() - 1].1;
                let sj = exons_j[0].0;
                let ej = exons_j[exons_j.len() - 1].1;
                let ov_bp = ei.min(ej).saturating_sub(si.max(sj)) as u64;
                if ov_bp == 0 {
                    0.0
                } else {
                    let len_i = ei.saturating_sub(si) as u64;
                    let len_j = ej.saturating_sub(sj) as u64;
                    let union_bp = (len_i + len_j).saturating_sub(ov_bp).max(1);
                    ((ov_bp as f32) / (union_bp as f32)).clamp(0.0, 1.0)
                }
            } else {
                0.0
            };

            // rel[1]: is_subchain_of_j
            let rel1 = if !introns_i.is_empty() && !introns_j.is_empty() {
                if is_contiguous_intron_subchain(introns_i, introns_j) {
                    1.0
                } else {
                    0.0
                }
            } else if introns_i.is_empty() && !introns_j.is_empty() && !exons_i.is_empty() {
                let es0 = exons_i[0].0;
                let ee0 = exons_i[exons_i.len() - 1].1;
                if exons_j.iter().any(|&(js, je)| js < ee0 && es0 < je) {
                    1.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // rel[2]: is_superchain_of_j
            let rel2 = if !introns_j.is_empty() && !introns_i.is_empty() {
                if is_contiguous_intron_subchain(introns_j, introns_i) {
                    1.0
                } else {
                    0.0
                }
            } else if !introns_i.is_empty() && introns_j.is_empty() && !exons_j.is_empty() {
                let js0 = exons_j[0].0;
                let je0 = exons_j[exons_j.len() - 1].1;
                if exons_i.iter().any(|&(is_, ie)| is_ < je0 && js0 < ie) {
                    1.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // rel[3]: rel_log_cov_diff
            let rel3 = ((g4_i - g4_vals[j]) / 5.0).clamp(-1.0, 1.0);
            out.push([rel0, rel1, rel2, rel3]);
        }
    }
    out
}

/// Exact FASTA splice-dinucleotide log-odds:
/// `GT-AG` (+2.5), `GC-AG` (+1.0), `AT-AC` (+0.5), non-canonical (-3.5),
/// or `0.0` if sequence cannot be fetched or contains `N`.
pub fn fasta_splice_dinuc_logodds(
    fasta: &FastaStore,
    chrom_id: usize,
    donor: u32,
    acceptor: u32,
    strand: Strand,
) -> f32 {
    if acceptor < donor + 4 {
        return 0.0;
    }
    let Some(left) = fasta.get_seq(chrom_id, donor, donor + 2) else {
        return 0.0;
    };
    let Some(right) = fasta.get_seq(chrom_id, acceptor - 2, acceptor) else {
        return 0.0;
    };
    if left.len() != 2 || right.len() != 2 {
        return 0.0;
    }
    if left.iter().chain(right.iter()).any(|&b| !is_acgt(b)) {
        return 0.0;
    }

    match strand {
        Strand::Plus => score_dinuc_pair([left[0], left[1]], [right[0], right[1]]),
        Strand::Minus => {
            let d = [complement_base(right[1]), complement_base(right[0])];
            let a = [complement_base(left[1]), complement_base(left[0])];
            score_dinuc_pair(d, a)
        }
        Strand::Unstranded => {
            let plus_score = score_dinuc_pair([left[0], left[1]], [right[0], right[1]]);
            let d = [complement_base(right[1]), complement_base(right[0])];
            let a = [complement_base(left[1]), complement_base(left[0])];
            let minus_score = score_dinuc_pair(d, a);
            plus_score.max(minus_score)
        }
    }
}

/// Exact FASTA upstream polyA hexamer log-odds in `[-40, -10]` relative to TES:
/// `AATAAA` (+2.2), `ATTAAA` (+1.6), top 11 variants (+0.8), else `0.0`.
pub fn fasta_polya_logodds(
    fasta: &FastaStore,
    chrom_id: usize,
    start: u32,
    end: u32,
    strand: Strand,
) -> f32 {
    let sense_seq = match strand {
        Strand::Plus => {
            let ws = end.saturating_sub(40);
            let we = end.saturating_sub(10);
            if we <= ws + 5 {
                return 0.0;
            }
            match fasta.get_seq(chrom_id, ws, we) {
                Some(s) => s,
                None => return 0.0,
            }
        }
        Strand::Minus => {
            let ws = start.saturating_add(10);
            let we = start.saturating_add(40);
            if we <= ws + 5 {
                return 0.0;
            }
            match fasta.get_seq(chrom_id, ws, we) {
                Some(s) => revcomp(&s),
                None => return 0.0,
            }
        }
        Strand::Unstranded => return 0.0,
    };

    if sense_seq.len() < 6 {
        return 0.0;
    }

    let mut best = 0.0_f32;
    for win in sense_seq.windows(6) {
        if win == b"AATAAA" {
            return 2.2;
        } else if win == b"ATTAAA" {
            best = best.max(1.6);
        } else if TOP_POLYA_VARIANTS.iter().any(|v| win == v.as_slice()) {
            best = best.max(0.8);
        }
    }
    best
}

/// Exact FASTA downstream internal-priming A-tract penalty in `[0, +25]`:
/// `-4.0` logit if `>= 6 A in 8 bp` or `>= 12 A in 18 bp` without an upstream polyA hexamer, else `0.0`.
pub fn fasta_atract_penalty(
    fasta: &FastaStore,
    chrom_id: usize,
    start: u32,
    end: u32,
    strand: Strand,
    polya_logodds: f32,
) -> f32 {
    fasta_atract_penalty_gated(fasta, chrom_id, start, end, strand, polya_logodds, false)
}

/// Gated FASTA downstream internal-priming A-tract penalty in `[0, +25]`:
/// suppresses `-4.0` to `0.0` when `suppress_atract` is true (total-RNA support or downstream TTZ cleavage support)
/// or when `polya_logodds > 0.0`.
pub fn fasta_atract_penalty_gated(
    fasta: &FastaStore,
    chrom_id: usize,
    start: u32,
    end: u32,
    strand: Strand,
    polya_logodds: f32,
    suppress_atract: bool,
) -> f32 {
    if polya_logodds > 0.0 || suppress_atract {
        return 0.0;
    }

    let sense_seq = match strand {
        Strand::Plus => {
            let ws = end;
            let we = end.saturating_add(25);
            match fasta.get_seq(chrom_id, ws, we) {
                Some(s) => s,
                None => return 0.0,
            }
        }
        Strand::Minus => {
            let ws = start.saturating_sub(25);
            let we = start;
            if we <= ws {
                return 0.0;
            }
            match fasta.get_seq(chrom_id, ws, we) {
                Some(s) => revcomp(&s),
                None => return 0.0,
            }
        }
        Strand::Unstranded => return 0.0,
    };

    let has_8bp = sense_seq
        .windows(8)
        .any(|w| w.iter().filter(|&&b| b == b'A').count() >= 6);
    if has_8bp {
        return -4.0;
    }

    let has_18bp = sense_seq
        .windows(18)
        .any(|w| w.iter().filter(|&&b| b == b'A').count() >= 12);
    if has_18bp {
        return -4.0;
    }

    0.0
}

/// Pure-FASTA ungated contrast `pas_norm - down_a_frac` in `[-1.0, 1.0]` for Stage 2 `g[43]`
/// (`pas_vs_atract_contrast`; `0.0` if `strand == Strand::Unstranded` or sequence unavailable):
/// - `pas_norm = (fasta_polya_logodds(...) / 2.5).clamp(0.0, 1.0)`
/// - `down_a_frac = max_{12-bp window in sense[0..+25] downstream of TES}(A_count / win_len)`
///   (full-slice fallback if `< 12 bp`).
pub fn fasta_pas_vs_atract_contrast(
    fasta: &FastaStore,
    chrom_id: usize,
    start: u32,
    end: u32,
    strand: Strand,
) -> f32 {
    if strand == Strand::Unstranded {
        return 0.0;
    }
    let pas_norm = (fasta_polya_logodds(fasta, chrom_id, start, end, strand) / 2.5).clamp(0.0, 1.0);
    let sense_seq = match strand {
        Strand::Plus => {
            let ws = end;
            let we = end.saturating_add(25);
            fasta.get_seq(chrom_id, ws, we).unwrap_or_default()
        }
        Strand::Minus => {
            let ws = start.saturating_sub(25);
            let we = start;
            if we <= ws {
                Vec::new()
            } else {
                fasta
                    .get_seq(chrom_id, ws, we)
                    .map(|s| revcomp(&s))
                    .unwrap_or_default()
            }
        }
        Strand::Unstranded => Vec::new(),
    };
    let down_a_frac = if sense_seq.is_empty() {
        0.0_f32
    } else if sense_seq.len() < 12 {
        let a_cnt = sense_seq
            .iter()
            .filter(|&&b| matches!(b, b'A' | b'a'))
            .count();
        (a_cnt as f32) / (sense_seq.len() as f32)
    } else {
        let mut max_a = 0usize;
        for win in sense_seq.windows(12) {
            let a_cnt = win.iter().filter(|&&b| matches!(b, b'A' | b'a')).count();
            if a_cnt > max_a {
                max_a = a_cnt;
            }
        }
        (max_a as f32) / 12.0
    };
    (pas_norm - down_a_frac).clamp(-1.0, 1.0)
}

/// Computes Stage 2 `g[45]` (`host_intron_readthrough_frac`) for every candidate in a
/// pre-partitioned locus group `group_indices`:
/// - `0.0` for multi-exon candidates (`k >= 2`);
/// - for single-exon candidates (`k == 1`, `[cs, ce)`), finds `max_host_cov = max expm1(g[4])`
///   over same-strand multi-exon siblings in `group_indices` having an intron `(d, a)` covering
///   `>= 80%` of `[cs, ce)`. If `max_host_cov > 0`, returns
///   `max_host_cov / (max_host_cov + expm1(c.g[4]) + 1e-6)` in `[0.0, 1.0]`, else `0.0`.
pub fn compute_se_host_intron_readthrough_frac(
    candidates: &[CandidateTranscript],
    group_indices: &[usize],
) -> Vec<f32> {
    let m = group_indices.len();
    let mut out = vec![0.0_f32; m];
    if m == 0 {
        return out;
    }

    let mut introns_list: Vec<Vec<(u32, u32)>> = Vec::with_capacity(m);
    let mut cov_vals: Vec<f64> = Vec::with_capacity(m);
    for &ci in group_indices {
        let c = &candidates[ci];
        let intr = if !c.introns.is_empty() || c.exons.len() < 2 {
            c.introns.clone()
        } else {
            c.exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
        };
        introns_list.push(intr);
        let g4 = if c.global_features[4].is_finite() {
            c.global_features[4].max(0.0)
        } else {
            0.0
        };
        cov_vals.push((g4 as f64).exp_m1());
    }

    for i in 0..m {
        let c = &candidates[group_indices[i]];
        if c.exons.len() != 1 {
            continue;
        }
        let (cs, ce) = c.exons[0];
        let clen = ce.saturating_sub(cs).max(1) as u64;
        let mut max_host_cov = 0.0_f64;
        for j in 0..m {
            if j == i || introns_list[j].is_empty() {
                continue;
            }
            if candidates[group_indices[j]].strand != c.strand {
                continue;
            }
            let covered_80pct = introns_list[j].iter().any(|&(d, a)| {
                let ov = a.min(ce).saturating_sub(d.max(cs)) as u64;
                ov.saturating_mul(5) >= clen.saturating_mul(4)
            });
            if covered_80pct && cov_vals[j] > max_host_cov {
                max_host_cov = cov_vals[j];
            }
        }
        if max_host_cov > 0.0 {
            out[i] = (max_host_cov / (max_host_cov + cov_vals[i] + 1e-6)).clamp(0.0, 1.0) as f32;
        }
    }
    out
}

/// Computes the 4 Stage 2 single-exon biological specificity features (`g[42..46]` in
/// `PATH_GLOBAL_DIM_EXTENDED = 48`):
/// - `[0]` (`g[42]` `polya_clip_density_3p`): `ln(1 + clip_sum / max(cov_sum, 1)).clamp(0, 4)`
/// - `[1]` (`g[43]` `pas_vs_atract_contrast`): `fasta_pas_vs_atract_contrast(...)` in `[-1, 1]`
/// - `[2]` (`g[44]` `cov_rise_steepness_5p`): `ln((in_cov + 0.05) / (up_cov + 0.05)).clamp(-6, 6)`
/// - `[3]` (`g[45]` `host_intron_readthrough_frac`): passed in from
///   `compute_se_host_intron_readthrough_frac` (clamped `[0, 1]`; `0.0` for `k >= 2`).
///
/// Pure function leaving `PATH_GLOBAL_DIM = 36` unchanged for Stage 1 compatibility;
/// degrades gracefully to `0.0` when optional per-node or FASTA inputs are absent.
pub fn compute_se_specificity_features(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    host_intron_readthrough_frac: f32,
) -> [f32; 4] {
    let n_rna = effective_feature_samples(candidate, calib);
    let active_samples = select_active_samples(candidate, n_rna);

    // g[42]: polya_clip_density_3p
    let g42 = if candidate.strand == Strand::Unstranded
        || active_samples.is_empty()
        || graph.exon_polya_clip_3p.len() != graph.exons.len()
    {
        0.0_f32
    } else if let Some(tes_idx) = find_isoform_tes_node_idx(graph, candidate) {
        let mut clip_sum = 0.0_f32;
        let mut cov_sum = 0.0_f32;
        for &s in &active_samples {
            let clip_s = graph.exon_polya_clip_3p[tes_idx]
                .get(s)
                .copied()
                .unwrap_or(0.0);
            if clip_s.is_finite() && clip_s > 0.0 {
                clip_sum += clip_s;
            }
            let w_s = candidate.weights_per_sample.get(s).copied().unwrap_or(0.0);
            if w_s.is_finite() && w_s > 0.0 {
                cov_sum += w_s;
            }
        }
        (clip_sum / cov_sum.max(1.0)).ln_1p().clamp(0.0, 4.0)
    } else {
        0.0_f32
    };

    // g[43]: pas_vs_atract_contrast
    let g43 = match fasta {
        Some(fa) => fasta_pas_vs_atract_contrast(
            fa,
            candidate.chrom_id,
            candidate.start,
            candidate.end,
            candidate.strand,
        ),
        None => 0.0_f32,
    };

    // g[44]: cov_rise_steepness_5p
    let g44 = if active_samples.is_empty() || graph.exon_upstream_5p_cov.len() != graph.exons.len()
    {
        0.0_f32
    } else if let Some(tss_idx) = find_isoform_tss_node_idx(graph, candidate) {
        let m = active_samples.len() as f32;
        let mut up_sum = 0.0_f32;
        let mut in_sum = 0.0_f32;
        let has_first100 = graph.exon_first100_5p_cov.len() == graph.exons.len();
        for &s in &active_samples {
            let norm_s = sample_norm(calib, s);
            let up_raw = graph.exon_upstream_5p_cov[tss_idx]
                .get(s)
                .copied()
                .unwrap_or(0.0);
            let in_raw = if has_first100 {
                graph.exon_first100_5p_cov[tss_idx]
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
            } else {
                graph.exons[tss_idx]
                    .cov_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
            };
            if up_raw.is_finite() && up_raw > 0.0 {
                up_sum += up_raw / norm_s;
            }
            if in_raw.is_finite() && in_raw > 0.0 {
                in_sum += in_raw / norm_s;
            }
        }
        let up_cov = up_sum / m;
        let in_cov = in_sum / m;
        ((in_cov + 0.05) / (up_cov + 0.05)).ln().clamp(-6.0, 6.0)
    } else {
        0.0_f32
    };

    // g[45]: host_intron_readthrough_frac
    let g45 = if candidate.exons.len() == 1 && host_intron_readthrough_frac.is_finite() {
        host_intron_readthrough_frac.clamp(0.0, 1.0)
    } else {
        0.0_f32
    };

    [g42, g43, g44, g45]
}

#[inline]
fn score_dinuc_pair(donor_di: [u8; 2], acceptor_di: [u8; 2]) -> f32 {
    match (&donor_di, &acceptor_di) {
        (b"GT", b"AG") => 2.5,
        (b"GC", b"AG") => 1.0,
        (b"AT", b"AC") => 0.5,
        _ => -3.5,
    }
}

#[inline]
fn is_acgt(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T')
}

#[inline]
fn complement_base(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        other => other,
    }
}

fn revcomp(seq: &[u8]) -> Vec<u8> {
    seq.iter().rev().map(|&b| complement_base(b)).collect()
}

#[inline]
fn sample_norm(calib: &CohortCalibration, s: usize) -> f32 {
    calib
        .rna
        .get(s)
        .map(|r| r.norm_factor.max(1.0))
        .unwrap_or(1.0)
}

#[inline]
fn locus_bg_for_sample(graph: &SpliceGraph, calib: &CohortCalibration, s: usize) -> f32 {
    let g_bg = graph.locus_bg_per_sample.get(s).copied().unwrap_or(0.0);
    let c_bg = calib.rna.get(s).map(|r| r.mu_bg).unwrap_or(0.0);
    if g_bg > 0.0 {
        g_bg
    } else {
        c_bg.max(0.0)
    }
}

fn candidate_has_splice_edge(graph: &SpliceGraph, candidate: &CandidateTranscript) -> bool {
    if candidate.exons.len() < 2 {
        return false;
    }
    for w in candidate.exons.windows(2) {
        let donor = w[0].1;
        let acceptor = w[1].0;
        if let Some(edge) = find_junction_edge(graph, donor, acceptor) {
            if edge.kind == EdgeKind::Splice {
                return true;
            }
        }
    }
    false
}

#[inline]
fn effective_feature_samples(candidate: &CandidateTranscript, calib: &CohortCalibration) -> usize {
    let n_rna = calib.num_rna();
    if n_rna > 0 {
        n_rna
    } else if calib.is_pure_long_read() {
        candidate
            .weights_per_sample
            .len()
            .max(candidate.tpm_per_sample.len())
            .max(calib.long_reads.len())
            .max(1)
    } else {
        0
    }
}

fn compute_locus_bg_ratio(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
    calib: &CohortCalibration,
) -> f32 {
    if candidate.strand != Strand::Unstranded && candidate_has_splice_edge(graph, candidate) {
        return 1.0;
    }
    let n_rna = effective_feature_samples(candidate, calib);
    if n_rna == 0 || graph.locus_bg_per_sample.is_empty() {
        return 1.0;
    }
    let active = select_active_samples(candidate, n_rna);
    let indices: Vec<usize> = if active.is_empty() {
        (0..n_rna).collect()
    } else {
        active
    };
    let mut ratios = Vec::with_capacity(indices.len());
    for s in indices {
        let loc_bg = graph.locus_bg_per_sample.get(s).copied().unwrap_or(0.0);
        let gen_bg = calib.rna.get(s).map(|r| r.mu_bg).unwrap_or(0.0).max(0.05);
        let w_s = candidate
            .weights_per_sample
            .get(s)
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        if !loc_bg.is_finite() || loc_bg <= 0.0 || w_s >= 4.0 * loc_bg || loc_bg <= 2.0 * gen_bg {
            ratios.push(1.0);
        } else {
            ratios.push((loc_bg / gen_bg).max(1.0));
        }
    }
    median_f32(&mut ratios).max(1.0)
}

fn has_total_rna_support(candidate: &CandidateTranscript, calib: &CohortCalibration) -> bool {
    let n_rna = calib.num_rna();
    if n_rna == 0 {
        return false;
    }
    let has_prob_active = (0..n_rna).any(|s| {
        candidate
            .present_prob_per_sample
            .get(s)
            .copied()
            .unwrap_or(0.0)
            >= 0.5
    });
    let mut total_norm = 0.0_f64;
    let mut all_norm = 0.0_f64;
    for (s, rna_calib) in calib.rna.iter().enumerate().take(n_rna) {
        let w = candidate.weights_per_sample.get(s).copied().unwrap_or(0.0);
        let p = candidate
            .present_prob_per_sample
            .get(s)
            .copied()
            .unwrap_or(0.0);
        let use_sample = if has_prob_active { p >= 0.5 } else { w > 0.0 };
        if !use_sample || !w.is_finite() || w <= 0.0 {
            continue;
        }
        let norm = (rna_calib.norm_factor as f64).max(1e-3);
        let nw = (w as f64) / norm;
        all_norm += nw;
        if rna_calib.pre_mrna_ratio >= TOTAL_RNA_PRE_MRNA_MIN {
            total_norm += nw;
        }
    }
    if all_norm > 0.0 {
        return total_norm >= 0.5 * all_norm;
    }
    calib
        .rna
        .iter()
        .all(|r| r.pre_mrna_ratio >= TOTAL_RNA_PRE_MRNA_MIN)
}

fn has_ttz_cleavage_support(graph: &SpliceGraph, candidate: &CandidateTranscript) -> bool {
    if !(graph.has_nascent_locus || candidate.nascent_matched) {
        return false;
    }
    if graph.nascent_ttz_drop_per_node.len() == graph.exons.len() && !graph.exons.is_empty() {
        if let Some(tes_idx) = find_isoform_tes_node_idx(graph, candidate) {
            if graph.nascent_ttz_drop_per_node[tes_idx] >= 0.55 {
                return true;
            }
        }
    }
    let Some(ttz) = candidate.ttz_end.or(graph.ttz_end_locus) else {
        return false;
    };
    match candidate.strand {
        Strand::Plus => ttz >= candidate.end && ttz - candidate.end <= TTZ_CLEAVAGE_SUPPORT_DIST_BP,
        Strand::Minus => {
            ttz <= candidate.start && candidate.start - ttz <= TTZ_CLEAVAGE_SUPPORT_DIST_BP
        }
        Strand::Unstranded => false,
    }
}

fn find_isoform_tss_node_idx(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
) -> Option<usize> {
    if graph.exons.is_empty() {
        return None;
    }
    match candidate.strand {
        Strand::Minus => {
            let tss = candidate.end;
            graph.exons.iter().position(|n| n.end == tss).or_else(|| {
                let probe = tss.saturating_sub(1);
                graph
                    .exons
                    .iter()
                    .position(|n| n.start <= probe && probe < n.end)
            })
        }
        Strand::Plus | Strand::Unstranded => {
            let tss = candidate.start;
            graph.exons.iter().position(|n| n.start == tss).or_else(|| {
                graph
                    .exons
                    .iter()
                    .position(|n| n.start <= tss && tss < n.end)
            })
        }
    }
}

fn find_isoform_tes_node_idx(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
) -> Option<usize> {
    if graph.exons.is_empty() {
        return None;
    }
    match candidate.strand {
        Strand::Minus => {
            let tes = candidate.start;
            graph.exons.iter().position(|n| n.start == tes).or_else(|| {
                graph
                    .exons
                    .iter()
                    .position(|n| n.start <= tes && tes < n.end)
            })
        }
        Strand::Plus | Strand::Unstranded => {
            let tes = candidate.end;
            graph.exons.iter().position(|n| n.end == tes).or_else(|| {
                let probe = tes.saturating_sub(1);
                graph
                    .exons
                    .iter()
                    .position(|n| n.start <= probe && probe < n.end)
            })
        }
    }
}

#[inline]
fn is_at_locus_tss(graph: &SpliceGraph, candidate: &CandidateTranscript) -> bool {
    match candidate.strand {
        Strand::Minus => candidate.end.saturating_add(25) >= graph.end,
        Strand::Plus | Strand::Unstranded => candidate.start <= graph.start.saturating_add(25),
    }
}

#[inline]
fn is_at_locus_tes(graph: &SpliceGraph, candidate: &CandidateTranscript) -> bool {
    match candidate.strand {
        Strand::Minus => candidate.start <= graph.start.saturating_add(25),
        Strand::Plus | Strand::Unstranded => candidate.end.saturating_add(25) >= graph.end,
    }
}

/// Computes isoform-specific depth-normalized nascent transcription rate from
/// `graph.nascent_intron_rate_per_edge` over edges overlapping `[candidate.start, candidate.end)`
/// across ONLY `matched_tracks`.
fn isoform_edge_nascent_rate(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
    calib: &CohortCalibration,
    matched_tracks: &[usize],
) -> f32 {
    if matched_tracks.is_empty() || graph.nascent_intron_rate_per_edge.len() != graph.edges.len() {
        return 0.0;
    }
    let tx_s = candidate.start;
    let tx_e = candidate.end;
    if tx_e <= tx_s {
        return 0.0;
    }

    let mut intron_wsum = 0.0_f64;
    let mut intron_vsum = 0.0_f64;
    let mut fallback_wsum = 0.0_f64;
    let mut fallback_vsum = 0.0_f64;

    for (eid, e) in graph.edges.iter().enumerate() {
        let row = &graph.nascent_intron_rate_per_edge[eid];
        if row.is_empty() {
            continue;
        }
        let (seg_s, seg_e, is_intronic) = match e.kind {
            EdgeKind::Splice | EdgeKind::RetainedIntron => {
                if e.from < graph.exons.len() && e.to < graph.exons.len() {
                    (graph.exons[e.from].end, graph.exons[e.to].start, true)
                } else {
                    continue;
                }
            }
            EdgeKind::Contiguous => {
                if e.from < graph.exons.len() && e.to < graph.exons.len() {
                    (graph.exons[e.from].start, graph.exons[e.to].end, false)
                } else {
                    continue;
                }
            }
            EdgeKind::SourceToExon => {
                if e.to < graph.exons.len() {
                    (graph.exons[e.to].start, graph.exons[e.to].end, false)
                } else {
                    continue;
                }
            }
            EdgeKind::ExonToSink => {
                if e.from < graph.exons.len() {
                    (graph.exons[e.from].start, graph.exons[e.from].end, false)
                } else {
                    continue;
                }
            }
        };
        if seg_e <= seg_s {
            continue;
        }
        let ov = seg_e.min(tx_e).saturating_sub(seg_s.max(tx_s));
        if ov == 0 {
            continue;
        }
        let ov_frac = (ov as f64) / ((seg_e - seg_s) as f64);
        if ov_frac < 0.5 {
            continue;
        }
        let mut tr_sum = 0.0_f64;
        let mut tr_cnt = 0usize;
        for &m in matched_tracks {
            if let Some(&raw) = row.get(m) {
                let norm_m = calib
                    .nascent
                    .get(m)
                    .map(|c| c.active_uq_norm.max(1e-3))
                    .unwrap_or(1.0) as f64;
                tr_sum += (raw.max(0.0) as f64) / norm_m;
                tr_cnt += 1;
            }
        }
        if tr_cnt == 0 {
            continue;
        }
        let rate_e = tr_sum / (tr_cnt as f64);
        let w = (ov as f64).clamp(10.0, 2000.0);
        if is_intronic {
            intron_wsum += w;
            intron_vsum += w * rate_e;
        } else {
            fallback_wsum += w;
            fallback_vsum += w * rate_e;
        }
    }

    if intron_wsum > 0.0 {
        (intron_vsum / intron_wsum) as f32
    } else if fallback_wsum > 0.0 {
        (fallback_vsum / fallback_wsum) as f32
    } else {
        graph.nascent_rate_locus.max(0.0)
    }
}

fn isoform_ttz_consistent(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
    tes_node_idx: Option<usize>,
) -> bool {
    let node_drop = tes_node_idx
        .and_then(|idx| graph.nascent_ttz_drop_per_node.get(idx).copied())
        .unwrap_or(0.0);
    if is_at_locus_tes(graph, candidate) {
        node_drop >= 0.35 || is_ttz_consistent(graph, candidate)
    } else {
        // Internal TES must show local downstream nascent TTZ cleavage drop or a close local TTZ
        // (never blindly inheriting a distant locus-end TTZ 20 kb downstream!).
        if node_drop >= 0.45 {
            return true;
        }
        if let Some(ttz) = candidate.ttz_end {
            match candidate.strand {
                Strand::Plus => ttz >= candidate.end && ttz.saturating_sub(candidate.end) <= 2_000,
                Strand::Minus => {
                    ttz <= candidate.start && candidate.start.saturating_sub(ttz) <= 2_000
                }
                Strand::Unstranded => false,
            }
        } else {
            false
        }
    }
}

fn isoform_tss_pause_dist_feature(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
    calib: &CohortCalibration,
    matched_tracks: &[usize],
    node_pause: f32,
    isoform_pause_idx: f32,
) -> f32 {
    let mean_nf_norm = if matched_tracks.is_empty() {
        0.01_f32
    } else {
        matched_tracks
            .iter()
            .map(|&m| {
                calib
                    .nascent
                    .get(m)
                    .map(|c| c.noise_floor / c.active_uq_norm.max(1e-3))
                    .unwrap_or(0.01)
            })
            .sum::<f32>()
            / (matched_tracks.len() as f32)
    };
    let pause_floor = (1.5 * mean_nf_norm).max(0.10);
    if node_pause <= pause_floor {
        return 0.0;
    }

    let at_locus_tss = is_at_locus_tss(graph, candidate);
    // Internal exon without a distinct promoter pause peak (flat elongation body) has no pause dist.
    if !at_locus_tss && isoform_pause_idx < 1.5 {
        return 0.0;
    }

    let max_d = ISOFORM_TSS_PAUSE_WINDOW_BP as f32;
    if let Some(ntss) = candidate.nascent_tss {
        let tx_tss = match candidate.strand {
            Strand::Minus => candidate.end,
            Strand::Plus | Strand::Unstranded => candidate.start,
        };
        let downstream_dist = match candidate.strand {
            Strand::Minus if ntss <= tx_tss => Some((tx_tss - ntss) as f32),
            Strand::Plus | Strand::Unstranded if ntss >= tx_tss => Some((ntss - tx_tss) as f32),
            _ => None,
        };
        if let Some(dist) = downstream_dist {
            if dist <= max_d {
                return dist.ln_1p();
            }
        }
    }
    if at_locus_tss
        && graph.tss_pause_dist_locus.is_finite()
        && graph.tss_pause_dist_locus > 0.0
        && graph.tss_pause_dist_locus <= max_d
    {
        return graph.tss_pause_dist_locus.ln_1p();
    }
    0.0
}

fn select_active_samples(candidate: &CandidateTranscript, n_rna: usize) -> Vec<usize> {
    let mut active: Vec<usize> = (0..n_rna)
        .filter(|&s| {
            candidate
                .present_prob_per_sample
                .get(s)
                .copied()
                .unwrap_or(0.0)
                >= 0.5
        })
        .collect();
    if active.is_empty() {
        active = (0..n_rna)
            .filter(|&s| candidate.weights_per_sample.get(s).copied().unwrap_or(0.0) > 0.0)
            .collect();
    }
    active
}

fn find_exon_node(graph: &SpliceGraph, node_id: usize) -> Option<&ExonNode> {
    if let Some(n) = graph.exons.get(node_id) {
        if n.id == node_id {
            return Some(n);
        }
    }
    graph.exons.iter().find(|n| n.id == node_id)
}

fn find_junction_edge(graph: &SpliceGraph, donor: u32, acceptor: u32) -> Option<&GraphEdge> {
    if acceptor <= donor {
        return None;
    }
    let mut fallback: Option<&GraphEdge> = None;
    for e in &graph.edges {
        if e.kind != EdgeKind::Splice && e.kind != EdgeKind::RetainedIntron {
            continue;
        }
        let Some(from_node) = find_exon_node(graph, e.from) else {
            continue;
        };
        let Some(to_node) = find_exon_node(graph, e.to) else {
            continue;
        };
        if from_node.end == donor && to_node.start == acceptor {
            if e.kind == EdgeKind::Splice {
                return Some(e);
            }
            if fallback.is_none() {
                fallback = Some(e);
            }
        }
    }
    fallback
}

fn top2_tpm(candidate: &CandidateTranscript, calib: &CohortCalibration) -> (f32, f32) {
    let mut vals: Vec<f32> = if !candidate.tpm_per_sample.is_empty() {
        candidate
            .tpm_per_sample
            .iter()
            .copied()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .collect()
    } else if !candidate.weights_per_sample.is_empty() {
        // Provisional fallback when populate_path_features is invoked directly before cohort pass.
        candidate
            .weights_per_sample
            .iter()
            .enumerate()
            .map(|(s, &w)| {
                let norm_s = sample_norm(calib, s);
                (w.max(0.0) / norm_s) * 100.0
            })
            .collect()
    } else {
        return (0.0, 0.0);
    };

    if vals.is_empty() {
        return (0.0, 0.0);
    }
    vals.sort_by(|a, b| b.total_cmp(a));
    let first = vals[0];
    let second = vals.get(1).copied().unwrap_or(0.0);
    (first, second)
}

fn is_ttz_consistent(graph: &SpliceGraph, candidate: &CandidateTranscript) -> bool {
    let Some(ttz) = candidate.ttz_end.or(graph.ttz_end_locus) else {
        return false;
    };
    match candidate.strand {
        Strand::Plus => {
            ttz >= candidate.end
                && ttz
                    <= graph
                        .end
                        .max(candidate.end)
                        .saturating_add(MAX_TTZ_DOWNSTREAM_DIST)
        }
        Strand::Minus => {
            ttz <= candidate.start
                && candidate.start.saturating_sub(ttz)
                    <= candidate
                        .start
                        .saturating_sub(graph.start)
                        .saturating_add(MAX_TTZ_DOWNSTREAM_DIST)
        }
        Strand::Unstranded => false,
    }
}

fn tss_pause_dist_feature(graph: &SpliceGraph, candidate: &CandidateTranscript) -> f32 {
    if let Some(ntss) = candidate.nascent_tss {
        let tx_tss = match candidate.strand {
            Strand::Minus => candidate.end,
            Strand::Plus | Strand::Unstranded => candidate.start,
        };
        let dist = ntss.abs_diff(tx_tss) as f32;
        if dist <= MAX_TSS_PAUSE_DIST {
            return dist.min(MAX_TSS_PAUSE_DIST).ln_1p();
        }
        return 0.0;
    }
    if graph.tss_pause_dist_locus.is_finite()
        && graph.tss_pause_dist_locus > 0.0
        && graph.tss_pause_dist_locus <= MAX_TSS_PAUSE_DIST
    {
        graph.tss_pause_dist_locus.min(MAX_TSS_PAUSE_DIST).ln_1p()
    } else {
        0.0
    }
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

pub(crate) fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    if n < 2 || b.len() != n {
        return 1.0;
    }
    let n_f = n as f64;
    let mean_a: f64 = a.iter().map(|&x| x as f64).sum::<f64>() / n_f;
    let mean_b: f64 = b.iter().map(|&x| x as f64).sum::<f64>() / n_f;

    let mut num = 0.0_f64;
    let mut da2 = 0.0_f64;
    let mut db2 = 0.0_f64;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        let da = (xa as f64) - mean_a;
        let db = (xb as f64) - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }

    if da2 <= 1e-12 && db2 <= 1e-12 {
        1.0
    } else if da2 <= 1e-12 || db2 <= 1e-12 {
        0.0
    } else {
        (num / (da2 * db2).sqrt()).clamp(-1.0, 1.0) as f32
    }
}

pub(crate) fn gini_coefficient(vals: &[f32]) -> f32 {
    let n = vals.len();
    if n <= 1 {
        return 0.0;
    }
    let mut sorted: Vec<f64> = vals.iter().map(|&v| v.max(0.0) as f64).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = sorted.iter().sum();
    if sum <= 1e-12 {
        return 0.0;
    }
    let n_f = n as f64;
    let weighted: f64 = sorted
        .iter()
        .enumerate()
        .map(|(i, &v)| ((i + 1) as f64) * v)
        .sum();
    let g = (2.0 * weighted) / (n_f * sum) - (n_f + 1.0) / n_f;
    g.clamp(0.0, 1.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChromRegistry, RnaCalibration, TssSupport};
    use std::io::Write;
    use tempfile::TempDir;

    fn make_test_fasta(seq: &[u8]) -> (TempDir, FastaStore) {
        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("test.fa");
        let fai_path = dir.path().join("test.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(
                f,
                "chr1\t{}\t6\t{}\t{}",
                seq.len(),
                seq.len(),
                seq.len() + 1
            )
            .unwrap();
        }
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", seq.len() as u32);
        let store = FastaStore::open_with_registry(&fa_path, &reg).unwrap();
        (dir, store)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_single_exon_graph_and_cand(
        strand: Strand,
        start: u32,
        end: u32,
        pre_mrna_ratios: &[f32],
        weights: &[f32],
        probs: &[f32],
        has_nascent_locus: bool,
        nascent_matched: bool,
        ttz_end: Option<u32>,
    ) -> (SpliceGraph, CandidateTranscript, CohortCalibration) {
        let n = pre_mrna_ratios.len();
        let graph = SpliceGraph {
            chrom_id: 0,
            start,
            end,
            strand,
            source_node: 1,
            sink_node: 2,
            exons: vec![ExonNode {
                id: 0,
                start,
                end,
                is_tss_candidate: true,
                is_tes_candidate: true,
                p_tss: 0.8,
                p_tes: 0.8,
                cov_per_sample: weights.to_vec(),
                cov_cv_per_sample: vec![0.1; n],
                adj_intron_cov_per_sample: vec![0.1; n],
            }],
            edges: Vec::new(),
            phased_subpaths: Vec::new(),
            guide_transcripts: Vec::new(),
            has_nascent_locus,
            locus_bg_per_sample: vec![0.1; n],
            nascent_rate_locus: 2.0,
            pause_index_locus: 3.0,
            ttz_end_locus: ttz_end,
            tss_pause_dist_locus: 25.0,
            ..Default::default()
        };
        let cand = CandidateTranscript {
            chrom_id: 0,
            start,
            end,
            strand,
            exons: vec![(start, end)],
            introns: Vec::new(),
            weights_per_sample: weights.to_vec(),
            present_prob_per_sample: probs.to_vec(),
            samples_active: probs.iter().filter(|&&p| p >= 0.5).count(),
            delta_mdl_on_removal: -10.0,
            p_tss: 0.8,
            p_tes: 0.8,
            alt_tss: Vec::new(),
            alt_tes: Vec::new(),
            is_guide_seeded: false,
            reference_id: None,
            ref_gene_name: None,
            nascent_matched,
            nascent_rate: 2.0,
            pause_index: 3.0,
            ttz_end,
            tss_support: TssSupport::RnaOnly,
            nascent_tss: None,
            token_features: Vec::new(),
            global_features: [0.0; PATH_GLOBAL_DIM],
            locus_bg_ratio: 1.0,
            cov_mean: 10.0,
            fpkm: 1.0,
            tpm_mean: 1.0,
            tpm_per_sample: vec![10.0; n],
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        for (i, &r) in pre_mrna_ratios.iter().enumerate() {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{i}"),
                pre_mrna_ratio: r,
                norm_factor: 10.0,
                mu_bg: 0.1,
                ..Default::default()
            });
        }
        (graph, cand, calib)
    }

    #[test]
    fn polya_variants_include_aataga_and_tttaaa_and_suppress_atract() {
        assert_eq!(TOP_POLYA_VARIANTS.len(), 11);
        for (hex, rc_hex) in [(b"AATAGA", b"TCTATT"), (b"TTTAAA", b"TTTAAA")] {
            let mut seq = vec![b'C'; 1000];
            // Plus TES = 500: hexamer at [475, 481), downstream A-tract at [502, 510)
            seq[475..481].copy_from_slice(hex);
            seq[502..510].copy_from_slice(b"AAAAAAAA");
            // Minus TES = 700: downstream A-tract at [680, 688) (TTTTTTTT), hexamer at [720, 726)
            seq[680..688].copy_from_slice(b"TTTTTTTT");
            seq[720..726].copy_from_slice(rc_hex);

            let (_dir, fasta) = make_test_fasta(&seq);

            let (g_p, mut c_p, cal_p) = make_single_exon_graph_and_cand(
                Strand::Plus,
                200,
                500,
                &[0.02],
                &[20.0],
                &[0.9],
                false,
                false,
                None,
            );
            populate_path_features(&g_p, &mut c_p, &cal_p, Some(&fasta));
            assert_eq!(c_p.global_features[11], 0.8);
            assert_eq!(c_p.global_features[12], 0.0);

            let (g_m, mut c_m, cal_m) = make_single_exon_graph_and_cand(
                Strand::Minus,
                700,
                950,
                &[0.02],
                &[20.0],
                &[0.9],
                false,
                false,
                None,
            );
            populate_path_features(&g_m, &mut c_m, &cal_m, Some(&fasta));
            assert_eq!(c_m.global_features[11], 0.8);
            assert_eq!(c_m.global_features[12], 0.0);
        }
    }

    #[test]
    fn atract_penalty_gated_by_total_rna_and_downstream_ttz() {
        let mut seq = vec![b'C'; 2000];
        // Plus TES = 1000: downstream A-tract at [1002, 1010)
        seq[1002..1010].copy_from_slice(b"AAAAAAAA");
        // Minus TES = 1500: downstream A-tract at [1485, 1493)
        seq[1485..1493].copy_from_slice(b"TTTTTTTT");
        let (_dir, fasta) = make_test_fasta(&seq);

        // 1. PolyA-selected (< 0.08), no TTZ -> -4.0
        let (g1, mut c1, cal1) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02],
            &[20.0],
            &[0.9],
            false,
            false,
            None,
        );
        populate_path_features(&g1, &mut c1, &cal1, Some(&fasta));
        assert_eq!(c1.global_features[12], -4.0);

        // 2. Mixed cohort: polyA sample dominates (20.0 vs inactive 5.0) -> keeps -4.0 A-tract penalty
        let (g2, mut c2, cal2) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02, 0.08],
            &[20.0, 5.0],
            &[0.9, 0.3],
            false,
            false,
            None,
        );
        populate_path_features(&g2, &mut c2, &cal2, Some(&fasta));
        assert_eq!(c2.global_features[12], -4.0);

        // 2b. Mixed cohort: total-RNA sample dominates (>= 50% normalized active weight) -> suppresses to 0.0
        let (g2b, mut c2b, cal2b) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02, 0.08],
            &[5.0, 20.0],
            &[0.9, 0.9],
            false,
            false,
            None,
        );
        populate_path_features(&g2b, &mut c2b, &cal2b, Some(&fasta));
        assert_eq!(c2b.global_features[12], 0.0);

        // 3. Mixed cohort where total-RNA sample is inactive (w=0, p=0.1) -> -4.0
        let (g3, mut c3, cal3) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02, 0.25],
            &[20.0, 0.0],
            &[0.9, 0.1],
            false,
            false,
            None,
        );
        populate_path_features(&g3, &mut c3, &cal3, Some(&fasta));
        assert_eq!(c3.global_features[12], -4.0);

        // 4. All weights/probs zero fallback: pure total-RNA cohort suppresses -> 0.0; mixed keeps -4.0
        let (g4, mut c4, cal4) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.10, 0.12],
            &[0.0, 0.0],
            &[0.0, 0.0],
            false,
            false,
            None,
        );
        populate_path_features(&g4, &mut c4, &cal4, Some(&fasta));
        assert_eq!(c4.global_features[12], 0.0);

        let (g4m, mut c4m, cal4m) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02, 0.12],
            &[0.0, 0.0],
            &[0.0, 0.0],
            false,
            false,
            None,
        );
        populate_path_features(&g4m, &mut c4m, &cal4m, Some(&fasta));
        assert_eq!(c4m.global_features[12], -4.0);

        // 5. TTZ within 500 bp downstream on Plus (1000 -> 1500) -> 0.0; 501 bp away -> -4.0
        let (g5, mut c5, cal5) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02],
            &[20.0],
            &[0.9],
            false,
            true,
            Some(1500),
        );
        populate_path_features(&g5, &mut c5, &cal5, Some(&fasta));
        assert_eq!(c5.global_features[12], 0.0);

        let (g6, mut c6, cal6) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02],
            &[20.0],
            &[0.9],
            true,
            true,
            Some(1501),
        );
        populate_path_features(&g6, &mut c6, &cal6, Some(&fasta));
        assert_eq!(c6.global_features[12], -4.0);

        // 6. TTZ within 500 bp downstream on Minus (1500 -> 1000) -> 0.0; 501 bp away -> -4.0
        let (g7, mut c7, cal7) = make_single_exon_graph_and_cand(
            Strand::Minus,
            1500,
            1900,
            &[0.02],
            &[20.0],
            &[0.9],
            true,
            false,
            Some(1000),
        );
        populate_path_features(&g7, &mut c7, &cal7, Some(&fasta));
        assert_eq!(c7.global_features[12], 0.0);

        let (g8, mut c8, cal8) = make_single_exon_graph_and_cand(
            Strand::Minus,
            1500,
            1900,
            &[0.02],
            &[20.0],
            &[0.9],
            true,
            true,
            Some(999),
        );
        populate_path_features(&g8, &mut c8, &cal8, Some(&fasta));
        assert_eq!(c8.global_features[12], -4.0);
    }

    #[test]
    fn tok3_uses_dynamic_eps_clamped_to_0005_to_005() {
        let (g, mut c, mut cal) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02],
            &[10.0],
            &[0.9],
            false,
            false,
            None,
        );
        let mut g_zero_bg = g;
        g_zero_bg.locus_bg_per_sample = vec![0.0];
        cal.rna[0].norm_factor = 100.0;
        cal.rna[0].mu_bg = 0.05;
        // norm_cov = 10 / 100 = 0.1; locus_bg_for_sample falls back to mu_bg=0.05 -> norm_bg=0.0005;
        // eps = (2*0.05/100).clamp(0.005, 0.05) = 0.005
        populate_path_features(&g_zero_bg, &mut c, &cal, None);
        let expected_low = (0.1_f32 / (0.0005_f32 + 0.005_f32)).ln_1p();
        assert!(
            (c.token_features[0][3] - expected_low).abs() < 1e-5,
            "expected dynamic eps=0.005 tok[3]={expected_low}, got {}",
            c.token_features[0][3]
        );
    }

    #[test]
    fn b3_isoform_specific_nascent_features_differentiate_full_vs_internal_and_unmatched() {
        use crate::types::{NascentCalibration, SampleAffinityMatrix};

        // 3-exon Plus locus:
        // Exon 0 [1000, 1300): true promoter TSS with strong pause peak = 12.0, TTZ drop = 0.05
        // Exon 1 [2000, 2300): internal elongating exon with flat pause = 2.0, TTZ drop = 0.05
        // Exon 2 [3000, 3500): true locus TES with flat pause = 2.0, sharp TTZ drop = 0.92
        let exons = vec![
            ExonNode {
                id: 0,
                start: 1_000,
                end: 1_300,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.9,
                p_tes: 0.05,
                cov_per_sample: vec![40.0, 0.0],
                cov_cv_per_sample: vec![0.1, 0.0],
                adj_intron_cov_per_sample: vec![1.0, 0.0],
            },
            ExonNode {
                id: 1,
                start: 2_000,
                end: 2_300,
                is_tss_candidate: false,
                is_tes_candidate: false,
                p_tss: 0.1,
                p_tes: 0.1,
                cov_per_sample: vec![40.0, 30.0],
                cov_cv_per_sample: vec![0.1, 0.1],
                adj_intron_cov_per_sample: vec![1.0, 0.5],
            },
            ExonNode {
                id: 2,
                start: 3_000,
                end: 3_500,
                is_tss_candidate: false,
                is_tes_candidate: true,
                p_tss: 0.05,
                p_tes: 0.9,
                cov_per_sample: vec![40.0, 30.0],
                cov_cv_per_sample: vec![0.1, 0.1],
                adj_intron_cov_per_sample: vec![1.0, 0.5],
            },
        ];
        let edges = vec![
            GraphEdge {
                id: 0,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![40.0, 0.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 0.5,
                junc_support: 40.0,
                junc_phasing_ratio: 0.5,
            },
            GraphEdge {
                id: 1,
                from: 1,
                to: 2,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![40.0, 30.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 70.0,
                junc_phasing_ratio: 0.5,
            },
        ];

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 1_000,
            end: 3_500,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            has_nascent_locus: true,
            locus_bg_per_sample: vec![0.1, 0.1],
            nascent_rate_locus: 2.0,
            pause_index_locus: 6.0,
            ttz_end_locus: Some(4_200),
            tss_pause_dist_locus: 40.0,
            nascent_intron_rate_per_edge: vec![vec![2.0], vec![2.0]],
            nascent_tss_pause_per_node: vec![12.0, 2.0, 2.0],
            nascent_ttz_drop_per_node: vec![0.05, 0.05, 0.92],
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "matched_rna".into(),
            norm_factor: 10.0,
            mu_bg: 0.1,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            sample_name: "unmatched_rna".into(),
            norm_factor: 10.0,
            mu_bg: 0.1,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            noise_floor: 0.05,
            active_uq_norm: 1.0,
            ..Default::default()
        });
        let mut aff = SampleAffinityMatrix::new(2, 1);
        aff.matched[0][0] = true;
        aff.matched[1][0] = false; // sample 1 is UNMATCHED
        calib.affinity = aff;

        // Isoform 1: full-length [1000..3500) active in matched sample 0
        let mut full = CandidateTranscript {
            chrom_id: 0,
            start: 1_000,
            end: 3_500,
            strand: Strand::Plus,
            exons: vec![(1_000, 1_300), (2_000, 2_300), (3_000, 3_500)],
            introns: vec![(1_300, 2_000), (2_300, 3_000)],
            weights_per_sample: vec![40.0, 0.0],
            present_prob_per_sample: vec![0.95, 0.0],
            samples_active: 1,
            delta_mdl_on_removal: -25.0,
            p_tss: 0.9,
            p_tes: 0.9,
            nascent_matched: true,
            nascent_rate: 2.0,
            pause_index: 6.0,
            ttz_end: Some(4_200),
            nascent_tss: Some(1_040),
            tpm_per_sample: vec![500_000.0, 0.0],
            ..Default::default()
        };

        // Isoform 2: internal truncated [2000..2300) active in matched sample 0 (no TSS pause, no TTZ drop!)
        let mut internal_trunc = CandidateTranscript {
            chrom_id: 0,
            start: 2_000,
            end: 2_300,
            strand: Strand::Plus,
            exons: vec![(2_000, 2_300)],
            introns: vec![],
            weights_per_sample: vec![10.0, 0.0],
            present_prob_per_sample: vec![0.8, 0.0],
            samples_active: 1,
            delta_mdl_on_removal: -5.0,
            p_tss: 0.1,
            p_tes: 0.1,
            nascent_matched: true,
            nascent_rate: 2.0,
            pause_index: 6.0,         // stale locus constant from collapse.rs
            ttz_end: Some(5_500),     // distant locus TTZ > 2000 bp away
            nascent_tss: Some(2_040), // stale locus pause offset from collapse.rs
            tpm_per_sample: vec![100_000.0, 0.0],
            ..Default::default()
        };

        // Isoform 3: active ONLY in unmatched RNA sample 1
        let mut unmatched_iso = CandidateTranscript {
            chrom_id: 0,
            start: 2_000,
            end: 3_500,
            strand: Strand::Plus,
            exons: vec![(2_000, 2_300), (3_000, 3_500)],
            introns: vec![(2_300, 3_000)],
            weights_per_sample: vec![0.0, 30.0],
            present_prob_per_sample: vec![0.0, 0.95],
            samples_active: 1,
            delta_mdl_on_removal: -20.0,
            p_tss: 0.8,
            p_tes: 0.9,
            nascent_matched: true,
            nascent_rate: 2.0,
            pause_index: 6.0,
            ttz_end: Some(4_200),
            nascent_tss: Some(2_040),
            tpm_per_sample: vec![0.0, 500_000.0],
            ..Default::default()
        };

        populate_path_features(&graph, &mut full, &calib, None);
        populate_path_features(&graph, &mut internal_trunc, &calib, None);
        populate_path_features(&graph, &mut unmatched_iso, &calib, None);

        // Full-length isoform gets true TSS pause_index = 12/2 = 6.0, TTZ consistent = 1.0, pause dist = ln(41)
        assert!((full.global_features[14] - 6.0_f32.ln_1p()).abs() < 1e-4);
        assert_eq!(full.global_features[15], 1.0);
        assert!((full.global_features[16] - 40.0_f32.ln_1p()).abs() < 1e-4);
        assert_eq!(full.global_features[17], 1.0);

        // Internal truncated isoform must NOT copy locus pause (6.0), TTZ (1.0), or pause dist!
        assert!(
            internal_trunc.global_features[14] < full.global_features[14] - 0.5,
            "internal truncated isoform must have much lower pause_index than true TSS"
        );
        assert_eq!(
            internal_trunc.global_features[15], 0.0,
            "internal truncated TES without local TTZ drop must get ttz_consistent=0.0"
        );
        assert_eq!(
            internal_trunc.global_features[16], 0.0,
            "internal exon without promoter pause peak must get tss_pause_dist=0.0"
        );

        // Unmatched sample isoform gets zero nascent features
        assert!(!unmatched_iso.nascent_matched);
        for (d, &val) in unmatched_iso
            .global_features
            .iter()
            .enumerate()
            .take(18)
            .skip(13)
        {
            assert_eq!(
                val, 0.0,
                "unmatched sample isoform must have global_features[{d}] == 0.0"
            );
        }
    }

    #[test]
    fn signed_asinh_g6_mechanistic_features_g29_to_g35_and_pair_relations() {
        use crate::types::{IdentifiabilityCert, IsoformKineticMetrics, LongReadCalibration};

        // 1. Signed asinh g[6] preserves positive AND negative delta_mdl_on_removal and clamps [-15, 15]
        let (g_base, mut c_pos, mut calib) = make_single_exon_graph_and_cand(
            Strand::Plus,
            500,
            1000,
            &[0.02],
            &[20.0],
            &[0.9],
            true,
            true,
            Some(1200),
        );
        c_pos.delta_mdl_on_removal = -10.0;
        c_pos.identifiability = IdentifiabilityCert {
            identifiability_score: 0.72,
            safe_core_frac: 0.85,
            phased_bubbles: 3,
            total_bubbles: 4,
            solver_exact: true,
            ..Default::default()
        };
        c_pos.long_read_support = 15.0;
        c_pos.kinetics = Some(IsoformKineticMetrics {
            synthesis_rate: 2.5,
            relative_half_life: 4.5,
            cotx_splicing_eff: 0.68,
            pause_release_ratio: 0.4,
            ..Default::default()
        });
        calib.long_reads.push(LongReadCalibration {
            sample_name: "pacbio1".into(),
            read_count: 1000,
            ..Default::default()
        });

        populate_path_features(&g_base, &mut c_pos, &calib, None);
        assert!((c_pos.global_features[6] - 10.0_f32.asinh()).abs() < 1e-5);
        assert!((c_pos.global_features[29] - 0.72).abs() < 1e-6);
        assert!((c_pos.global_features[30] - 0.85).abs() < 1e-6);
        assert!((c_pos.global_features[31] - 0.75).abs() < 1e-6);
        assert!((c_pos.global_features[32] - 15.0_f32.ln_1p()).abs() < 1e-6);
        assert_eq!(c_pos.global_features[33], 1.0);
        assert!((c_pos.global_features[34] - 0.68).abs() < 1e-6);
        assert!((c_pos.global_features[35] - 4.5_f32.ln_1p()).abs() < 1e-6);

        // Positive delta_mdl_on_removal (> 0 -> removing candidate improves MDL) yields negative g[6]!
        let mut c_neg = c_pos.clone();
        c_neg.delta_mdl_on_removal = 8.0;
        populate_path_features(&g_base, &mut c_neg, &calib, None);
        assert!((c_neg.global_features[6] - (-8.0_f32).asinh()).abs() < 1e-5);
        assert!(c_neg.global_features[6] < -2.0);

        // Huge delta_mdl clamps to [-15, 15]; non-finite maps to 0.0
        let mut c_huge = c_pos.clone();
        c_huge.delta_mdl_on_removal = -1.0e12;
        populate_path_features(&g_base, &mut c_huge, &calib, None);
        assert_eq!(c_huge.global_features[6], 15.0);
        c_huge.delta_mdl_on_removal = 1.0e12;
        populate_path_features(&g_base, &mut c_huge, &calib, None);
        assert_eq!(c_huge.global_features[6], -15.0);
        c_huge.delta_mdl_on_removal = f32::NAN;
        populate_path_features(&g_base, &mut c_huge, &calib, None);
        assert_eq!(c_huge.global_features[6], 0.0);

        // When !has_nascent_locus, g[34] and g[35] must be 0.0 even if kinetics is Some
        let mut g_no_nasc = g_base.clone();
        g_no_nasc.has_nascent_locus = false;
        let mut c_no_nasc = c_pos.clone();
        populate_path_features(&g_no_nasc, &mut c_no_nasc, &calib, None);
        assert_eq!(c_no_nasc.global_features[34], 0.0);
        assert_eq!(c_no_nasc.global_features[35], 0.0);

        // 2. Pairwise structural relations: ME superchain, ME subchain, overlapping SE, disjoint SE
        let mk_cand = |exons: Vec<(u32, u32)>, g4: f32| -> CandidateTranscript {
            let introns = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
            let mut c = CandidateTranscript {
                start: exons[0].0,
                end: exons.last().unwrap().1,
                exons,
                introns,
                ..Default::default()
            };
            c.global_features[4] = g4;
            c
        };
        let cands = vec![
            mk_cand(vec![(100, 200), (400, 500), (800, 900)], 5.0), // 0: 3-exon (introns A, B)
            mk_cand(vec![(400, 500), (800, 900)], 2.5),             // 1: 2-exon subchain (intron B)
            mk_cand(vec![(420, 520)], 1.0), // 2: SE overlapping exon [400, 500)
            mk_cand(vec![(470, 570)], 0.0), // 3: SE overlapping SE 2 (50/150 = 1/3)
        ];
        let grp = [0usize, 1, 2, 3];
        let pr = compute_locus_pair_relations(&cands, &grp);
        assert_eq!(pr.len(), 16);

        // Diagonal: [1, 0, 0, 0]
        for i in 0..4 {
            assert_eq!(pr[i * 4 + i], [1.0, 0.0, 0.0, 0.0]);
        }
        // (0, 1): Jaccard=1/2=0.5, sub=0, sup=1, cov_diff=(5-2.5)/5=0.5
        assert!((pr[1][0] - 0.5).abs() < 1e-6);
        assert_eq!(pr[1][1], 0.0);
        assert_eq!(pr[1][2], 1.0);
        assert!((pr[1][3] - 0.5).abs() < 1e-6);
        // (1, 0): symmetric Jaccard, antisymmetric sub/sup/cov_diff
        assert!((pr[4][0] - 0.5).abs() < 1e-6);
        assert_eq!(pr[4][1], 1.0);
        assert_eq!(pr[4][2], 0.0);
        assert!((pr[4][3] - (-0.5)).abs() < 1e-6);
        // (2, 0): SE overlapping ME exon -> Jaccard=0, sub=1, sup=0
        assert_eq!(pr[2 * 4][0], 0.0);
        assert_eq!(pr[2 * 4][1], 1.0);
        assert_eq!(pr[2 * 4][2], 0.0);
        // (0, 2): ME overlapping SE -> Jaccard=0, sub=0, sup=1
        assert_eq!(pr[2][0], 0.0);
        assert_eq!(pr[2][1], 0.0);
        assert_eq!(pr[2][2], 1.0);
        // (2, 3): SE [420,520) vs SE [470,570) -> ov=50, union=150 -> Jaccard=1/3, sub=0, sup=0
        assert!((pr[2 * 4 + 3][0] - (1.0 / 3.0)).abs() < 1e-6);
        assert_eq!(pr[2 * 4 + 3][1], 0.0);
        assert_eq!(pr[2 * 4 + 3][2], 0.0);

        // Subset helper matches exact slice of full matrix
        let keys = [3usize, 0];
        let pr_sub = compute_locus_pair_relations_subset(&cands, &grp, &keys);
        assert_eq!(pr_sub.len(), 8);
        for i in 0..4 {
            assert_eq!(pr_sub[i * 2], pr[i * 4 + 3]);
            assert_eq!(pr_sub[i * 2 + 1], pr[i * 4]);
        }
    }

    #[test]
    fn depth_normalized_features_exact_parity_vectors() {
        // Exact mirror of `tests/py/test_low_depth_pipeline.py::test_depth_normalized_features_exact_parity_vectors`
        let make_me_case = |j_sups: [f32; 2],
                            weights: Vec<f32>,
                            probs: Vec<f32>,
                            norms: [f32; 2],
                            loc_bg: Vec<f32>,
                            mu_bgs: [f32; 2],
                            mapped_bps: [f64; 2],
                            active_chrom_bps: [f64; 2]| {
            let mk_exon = |id: usize, start: u32, end: u32| ExonNode {
                id,
                start,
                end,
                is_tss_candidate: id == 0,
                is_tes_candidate: id == 2,
                p_tss: 0.5,
                p_tes: 0.5,
                cov_per_sample: vec![1.0, 1.0],
                cov_cv_per_sample: vec![0.1, 0.1],
                adj_intron_cov_per_sample: vec![0.05, 0.05],
            };
            let mk_edge = |id: usize, from: usize, to: usize, sup: f32| GraphEdge {
                id,
                from,
                to,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![sup, 0.0],
                eff_len: 1.0,
                overhang_entropy: 0.8,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: sup,
                junc_phasing_ratio: 0.5,
            };
            let exons = vec![
                mk_exon(0, 1000, 1200),
                mk_exon(1, 2000, 2200),
                mk_exon(2, 3000, 3200),
            ];
            let edges = vec![mk_edge(0, 0, 1, j_sups[0]), mk_edge(1, 1, 2, j_sups[1])];
            let graph = SpliceGraph {
                chrom_id: 0,
                start: 1000,
                end: 3200,
                strand: Strand::Plus,
                exons,
                edges,
                locus_bg_per_sample: loc_bg,
                ..Default::default()
            };
            let cand = CandidateTranscript {
                chrom_id: 0,
                start: 1000,
                end: 3200,
                strand: Strand::Plus,
                exons: vec![(1000, 1200), (2000, 2200), (3000, 3200)],
                introns: vec![(1200, 2000), (2200, 3000)],
                weights_per_sample: weights,
                present_prob_per_sample: probs,
                ..Default::default()
            };
            let calib = CohortCalibration {
                rna: vec![
                    RnaCalibration {
                        sample_name: "s0".into(),
                        norm_factor: norms[0],
                        mu_bg: mu_bgs[0],
                        mapped_bp: mapped_bps[0],
                        active_chrom_bp: active_chrom_bps[0],
                        ..Default::default()
                    },
                    RnaCalibration {
                        sample_name: "s1".into(),
                        norm_factor: norms[1],
                        mu_bg: mu_bgs[1],
                        mapped_bp: mapped_bps[1],
                        active_chrom_bp: active_chrom_bps[1],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            };
            (graph, cand, calib)
        };

        // Case A: Deep 2-sample cohort
        let (ga, ca, cala) = make_me_case(
            [30.0, 90.0],
            vec![45.0, 20.0],
            vec![0.9, 0.8],
            [20.0, 10.0],
            vec![0.5, 0.2],
            [0.1, 0.3],
            [1_000_000_000.0, 500_000_000.0],
            [100_000_000.0, 100_000_000.0],
        );
        let dn_a = compute_depth_normalized_features(&ga, &ca, &cala);
        let exp_a = [
            15.0_f32.ln_1p(),
            (30.0_f32 / 150.0).ln_1p(),
            (60.0_f32 / 150.0).ln_1p(),
            90.0_f32.ln_1p(),
        ];
        for i in 0..PATH_DEPTH_NORM_DIM {
            assert!(
                (dn_a[i] - exp_a[i]).abs() < 1e-6,
                "Case A slot {i}: {} vs {}",
                dn_a[i],
                exp_a[i]
            );
        }

        // Case B: Exact 2% downsampled version -> g37/g38 strictly invariant to Case A!
        let (gb, cb, calb) = make_me_case(
            [0.6, 1.8],
            vec![0.9, 0.4],
            vec![0.9, 0.8],
            [1.0, 1.0],
            vec![0.01, 0.004],
            [0.002, 0.006],
            [20_000_000.0, 10_000_000.0],
            [100_000_000.0, 100_000_000.0],
        );
        let dn_b = compute_depth_normalized_features(&gb, &cb, &calb);
        assert!((dn_b[0] - 0.30_f32.ln_1p()).abs() < 1e-6);
        assert!((dn_b[1] - dn_a[1]).abs() < 1e-6);
        assert!((dn_b[2] - dn_a[2]).abs() < 1e-6);
        assert!((dn_b[3] - (0.9_f32 / 0.05).ln_1p()).abs() < 1e-6);

        // Case C: Single-exon (k=1) with fallback norm_factor/10 and only sample 1 active
        let (mut gc, cc, mut calc) = make_single_exon_graph_and_cand(
            Strand::Plus,
            1000,
            1500,
            &[0.02, 0.02],
            &[0.0, 12.0],
            &[0.1, 0.85],
            false,
            false,
            None,
        );
        gc.locus_bg_per_sample = vec![0.1, 0.4];
        calc.rna[0].norm_factor = 30.0;
        calc.rna[1].norm_factor = 15.0;
        calc.rna[0].mu_bg = 0.1;
        calc.rna[1].mu_bg = 0.2;
        let dn_c = compute_depth_normalized_features(&gc, &cc, &calc);
        let exp_c = [1.5_f32.ln_1p(), 0.0, 0.0, 30.0_f32.ln_1p()];
        for i in 0..PATH_DEPTH_NORM_DIM {
            assert!(
                (dn_c[i] - exp_c[i]).abs() < 1e-6,
                "Case C slot {i}: {} vs {}",
                dn_c[i],
                exp_c[i]
            );
        }

        // Case D: Zero RNA samples -> strictly zeros
        let dn_d = compute_depth_normalized_features(&ga, &ca, &CohortCalibration::default());
        assert_eq!(dn_d, [0.0; PATH_DEPTH_NORM_DIM]);
    }

    #[test]
    fn stage2_se_specificity_features_g42_to_g45_exact_values() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 3_000);
        let mut seq = vec![b'C'; 3_000];
        // Plus TES at 1500: upstream [-40, -10) = [1460, 1490) has AATAAA (+2.2 -> 0.88);
        // downstream [1500, 1525) has 3 A's in best 12-bp window (3/12 = 0.25) -> contrast = 0.63.
        seq[1470..1476].copy_from_slice(b"AATAAA");
        seq[1502] = b'A';
        seq[1505] = b'A';
        seq[1509] = b'A';
        // Minus TES at 2000: revcomp([1975, 2000)) has 9 A's in 12-bp window (9 T's on fwd) -> -0.75.
        for b in &mut seq[1985..1994] {
            *b = b'T';
        }
        let dir = tempfile::tempdir().unwrap();
        let fa_path = dir.path().join("se.fa");
        let fai_path = dir.path().join("se.fa.fai");
        std::fs::write(
            &fa_path,
            format!(">chr1\n{}\n", String::from_utf8(seq).unwrap()),
        )
        .unwrap();
        std::fs::write(&fai_path, "chr1\t3000\t6\t3000\t3001\n").unwrap();
        let fasta = FastaStore::open(&fa_path).unwrap();
        fasta.bind_registry(&chrom_reg);

        // Verify g[43] pas_vs_atract_contrast on Plus, Minus, and Unstranded
        let c_plus = fasta_pas_vs_atract_contrast(&fasta, chr1, 1000, 1500, Strand::Plus);
        assert!(
            (c_plus - (2.2 / 2.5 - 3.0 / 12.0)).abs() < 1e-6,
            "got {c_plus}"
        );
        let c_minus = fasta_pas_vs_atract_contrast(&fasta, chr1, 2000, 2500, Strand::Minus);
        assert!((c_minus - (-9.0 / 12.0)).abs() < 1e-6, "got {c_minus}");
        assert_eq!(
            fasta_pas_vs_atract_contrast(&fasta, chr1, 1000, 1500, Strand::Unstranded),
            0.0
        );

        // Verify g[45] host_intron_readthrough_frac
        let mut host = CandidateTranscript {
            chrom_id: chr1,
            start: 500,
            end: 2500,
            strand: Strand::Plus,
            exons: vec![(500, 800), (1800, 2500)],
            introns: vec![(800, 1800)],
            ..Default::default()
        };
        host.global_features[4] = 100.0_f32.ln_1p();

        let mut se_nested_low = CandidateTranscript {
            chrom_id: chr1,
            start: 1000,
            end: 1500,
            strand: Strand::Plus,
            exons: vec![(1000, 1500)],
            weights_per_sample: vec![2.0, 2.0],
            present_prob_per_sample: vec![0.9, 0.9],
            ..Default::default()
        };
        se_nested_low.global_features[4] = 2.0_f32.ln_1p();

        let mut se_nested_high = se_nested_low.clone();
        se_nested_high.global_features[4] = 500.0_f32.ln_1p();

        let cands = vec![host, se_nested_low.clone(), se_nested_high];
        let h_frac = compute_se_host_intron_readthrough_frac(&cands, &[0, 1, 2]);
        assert_eq!(h_frac[0], 0.0, "multi-exon host must get 0.0");
        assert!(
            (h_frac[1] - (100.0 / 102.0) as f32).abs() < 1e-4,
            "low-cov host-intron SE should have high readthrough frac, got {}",
            h_frac[1]
        );
        assert!(
            (h_frac[2] - (100.0 / 600.0) as f32).abs() < 1e-4,
            "high-cov independent nested SE should have low readthrough frac, got {}",
            h_frac[2]
        );

        // Verify full 4-dim compute_se_specificity_features (g[42..46])
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            norm_factor: 10.0,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            norm_factor: 20.0,
            ..Default::default()
        });
        let graph = SpliceGraph {
            chrom_id: chr1,
            start: 1000,
            end: 1500,
            strand: Strand::Plus,
            exons: vec![ExonNode {
                id: 0,
                start: 1000,
                end: 1500,
                is_tss_candidate: true,
                is_tes_candidate: true,
                p_tss: 0.9,
                p_tes: 0.9,
                cov_per_sample: vec![20.0, 40.0],
                cov_cv_per_sample: vec![0.1, 0.1],
                adj_intron_cov_per_sample: vec![0.0, 0.0],
            }],
            exon_upstream_5p_cov: vec![vec![1.0, 2.0]], // norm_up = (0.1 + 0.1)/2 = 0.1
            exon_first100_5p_cov: vec![vec![20.0, 40.0]], // norm_in = (2.0 + 2.0)/2 = 2.0
            exon_polya_clip_3p: vec![vec![6.0, 4.0]],   // clip_sum = 10, cov_sum = 4 -> ln(1 + 2.5)
            ..Default::default()
        };
        let feats = compute_se_specificity_features(
            &graph,
            &se_nested_low,
            &calib,
            Some(&fasta),
            h_frac[1],
        );
        assert!((feats[0] - (10.0_f32 / 4.0).ln_1p()).abs() < 1e-6);
        assert!((feats[1] - c_plus).abs() < 1e-6);
        assert!((feats[2] - ((2.0_f32 + 0.05) / (0.1 + 0.05)).ln()).abs() < 1e-6);
        assert!((feats[3] - h_frac[1]).abs() < 1e-6);
    }

    #[test]
    fn populate_locus_path_features_wires_all_48_global_slots() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 4_000);
        let mut seq = vec![b'C'; 4_000];
        seq[1470..1476].copy_from_slice(b"AATAAA");
        let dir = tempfile::tempdir().unwrap();
        let fa_path = dir.path().join("full48.fa");
        let fai_path = dir.path().join("full48.fa.fai");
        std::fs::write(
            &fa_path,
            format!(">chr1\n{}\n", String::from_utf8(seq).unwrap()),
        )
        .unwrap();
        std::fs::write(&fai_path, "chr1\t4000\t6\t4000\t4001\n").unwrap();
        let fasta = FastaStore::open(&fa_path).unwrap();
        fasta.bind_registry(&chrom_reg);

        let graph = SpliceGraph {
            chrom_id: chr1,
            start: 500,
            end: 2500,
            strand: Strand::Plus,
            exons: vec![
                ExonNode {
                    id: 0,
                    start: 500,
                    end: 800,
                    is_tss_candidate: true,
                    is_tes_candidate: false,
                    p_tss: 0.9,
                    p_tes: 0.0,
                    cov_per_sample: vec![100.0, 100.0],
                    cov_cv_per_sample: vec![0.1, 0.1],
                    adj_intron_cov_per_sample: vec![0.5, 0.5],
                },
                ExonNode {
                    id: 1,
                    start: 1000,
                    end: 1500,
                    is_tss_candidate: true,
                    is_tes_candidate: true,
                    p_tss: 0.8,
                    p_tes: 0.85,
                    cov_per_sample: vec![20.0, 20.0],
                    cov_cv_per_sample: vec![0.1, 0.1],
                    adj_intron_cov_per_sample: vec![0.2, 0.2],
                },
                ExonNode {
                    id: 2,
                    start: 1800,
                    end: 2500,
                    is_tss_candidate: false,
                    is_tes_candidate: true,
                    p_tss: 0.0,
                    p_tes: 0.9,
                    cov_per_sample: vec![100.0, 100.0],
                    cov_cv_per_sample: vec![0.1, 0.1],
                    adj_intron_cov_per_sample: vec![0.5, 0.5],
                },
            ],
            edges: vec![GraphEdge {
                id: 0,
                from: 0,
                to: 2,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![80.0, 60.0],
                eff_len: 1.0,
                overhang_entropy: 0.85,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 140.0,
                junc_phasing_ratio: 0.8,
            }],
            locus_bg_per_sample: vec![0.5, 0.5],
            exon_upstream_5p_cov: vec![vec![0.5, 0.5], vec![1.0, 1.0], vec![0.5, 0.5]],
            exon_first100_5p_cov: vec![vec![100.0, 100.0], vec![20.0, 20.0], vec![100.0, 100.0]],
            exon_polya_clip_3p: vec![vec![0.0, 0.0], vec![5.0, 5.0], vec![2.0, 2.0]],
            ..Default::default()
        };

        let mut host = CandidateTranscript {
            chrom_id: chr1,
            start: 500,
            end: 2500,
            strand: Strand::Plus,
            exons: vec![(500, 800), (1800, 2500)],
            introns: vec![(800, 1800)],
            weights_per_sample: vec![100.0, 100.0],
            present_prob_per_sample: vec![0.95, 0.95],
            identifiability: IdentifiabilityCert {
                identifiability_score: 0.9,
                safe_core_frac: 0.9,
                phased_bubbles: 2,
                total_bubbles: 2,
                snv_phased_bubbles: 1,
                snv_haplotype_support: 25.0,
                solver_exact: true,
            },
            ..Default::default()
        };
        let se = CandidateTranscript {
            chrom_id: chr1,
            start: 1000,
            end: 1500,
            strand: Strand::Plus,
            exons: vec![(1000, 1500)],
            weights_per_sample: vec![2.0, 2.0],
            present_prob_per_sample: vec![0.9, 0.9],
            locus_bg_ratio: 4.0,
            ..Default::default()
        };
        host.locus_bg_ratio = 1.0;

        let calib = CohortCalibration {
            rna: vec![
                RnaCalibration {
                    norm_factor: 10.0,
                    mu_bg: 0.1,
                    mapped_bp: 500_000_000.0,
                    active_chrom_bp: 100_000_000.0,
                    ..Default::default()
                },
                RnaCalibration {
                    norm_factor: 10.0,
                    mu_bg: 0.1,
                    mapped_bp: 500_000_000.0,
                    active_chrom_bp: 100_000_000.0,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let mut cands = vec![host, se];
        populate_locus_path_features(&graph, &mut cands, &calib, Some(&fasta));
        assert_eq!(cands[0].global_features.len(), 48);
        // g[36..40]: depth-normalized
        assert!((cands[0].global_features[36] - 10.0_f32.ln_1p()).abs() < 1e-6);
        assert!((cands[0].global_features[37] - (140.0_f32 / 100.0).ln_1p()).abs() < 1e-6);
        // g[40..42]: Track 1 SNV phasing
        assert!((cands[0].global_features[40] - 0.5).abs() < 1e-6);
        assert!((cands[0].global_features[41] - 25.0_f32.ln_1p()).abs() < 1e-6);
        // g[42..46]: Track 4 SE specificity (including locus g[45] host_intron_readthrough_frac)
        assert!((cands[1].global_features[42] - (10.0_f32 / 4.0).ln_1p()).abs() < 1e-6);
        assert!((cands[1].global_features[43] - (2.2_f32 / 2.5)).abs() < 1e-6);
        assert!(cands[1].global_features[44] > 1.0);
        assert!(cands[1].global_features[45] > 0.90);
        assert_eq!(cands[0].global_features[45], 0.0);
        // g[46..48]: Track 5 locus_bg_ratio & log1p(n_rna)
        assert!((cands[0].global_features[46] - 0.0).abs() < 1e-6);
        assert!((cands[1].global_features[46] - 4.0_f32.ln()).abs() < 1e-6);
        assert!((cands[0].global_features[47] - 2.0_f32.ln_1p()).abs() < 1e-6);
    }
}
