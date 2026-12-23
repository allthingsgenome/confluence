use std::collections::{BTreeMap, HashSet};

use crate::io::FastaStore;
use crate::types::{
    CandidateTranscript, CohortCalibration, EdgeKind, ExonNode, GraphEdge, SpliceGraph, Strand,
    PATH_GLOBAL_DIM, PATH_TOKEN_DIM,
};

const MAX_TTZ_DOWNSTREAM_DIST: u32 = 100_000;
const MAX_TSS_PAUSE_DIST: f32 = 1000.0;
const TOTAL_RNA_PRE_MRNA_MIN: f32 = 0.08;
const TTZ_CLEAVAGE_SUPPORT_DIST_BP: u32 = 500;

// Conserved mammalian/eukaryotic polyA hexamers (Beaudoing et al. / Tian et al.)
const TOP_POLYA_VARIANTS: [&[u8; 6]; 11] = [
    b"TATAAA", b"AGTAAA", b"AAGAAA", b"AATATA", b"AATACA", b"CATAAA", b"GATAAA", b"AATGAA",
    b"TTTAAA", b"ACTAAA", b"AATAGA",
];

/// Populate `token_features` (`[f32; 12]` per exon) and `global_features` (`[f32; 29]`)
/// on `candidate` (12 per-exon token features and 29 global + locus-context features).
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
    let n_rna = calib.num_rna();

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
                    e.overhang_entropy.max(0.0),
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

    // 6: norm_delta_mdl_per_exon = log1p((-delta_mdl_on_removal).max(0.0) / num_exons)
    g[6] = if candidate.delta_mdl_on_removal.is_finite() {
        ((-candidate.delta_mdl_on_removal).max(0.0) / (k as f32)).ln_1p()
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

    // 13..=17: nascent locus features (zeroed when !graph.has_nascent_locus)
    if graph.has_nascent_locus {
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

    candidate.global_features = g;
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
        abs_dmdl_vals.push((g6 as f64).exp_m1() * k_i);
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
    }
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

fn compute_locus_bg_ratio(
    graph: &SpliceGraph,
    candidate: &CandidateTranscript,
    calib: &CohortCalibration,
) -> f32 {
    if candidate.strand != Strand::Unstranded && candidate_has_splice_edge(graph, candidate) {
        return 1.0;
    }
    let n_rna = calib.num_rna();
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
}
