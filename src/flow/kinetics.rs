//! Coupled Two-Compartment Nascent-Mature Kinetic Flow & Post-Cutoff Effective-Length Quantification Refit
//! (Confluence v1.0, Track C Pillar 1).
//!
//! Solves per-locus pre-mRNA synthesis deconvolution, intron-level co-transcriptional splicing efficiency,
//! mature-to-nascent relative RNA half-life (with cohort median normalization to 1.0), Pol II pause-release
//! ratio, and post-cutoff effective-length (`L_eff`) quantification refit strictly over surviving transcripts.

use std::collections::{BTreeMap, HashMap};

use crate::types::{
    CandidateTranscript, CohortCalibration, EdgeKind, IsoformKineticMetrics, RnaCalibration,
    ScoredTranscript, SpliceGraph, Strand,
};

const MAX_NNLS_CD_ITERS: usize = 500;
const NNLS_CONVERGENCE_TOL: f64 = 1e-9;
const MAX_REFIT_EM_ITERS: usize = 40;
const REFIT_EM_TOL: f64 = 1e-6;
const PAUSE_RELEASE_EPS: f32 = 0.05;

#[derive(Clone, Debug)]
struct NascentObsRow {
    seg_s: u32,
    seg_e: u32,
    omega: f64,
    y_raw: Vec<f32>,
}

/// Effective transcript length `L_eff = max(1, L - insert_median + 1)` with a smooth
/// continuous lower floor (`0.1 * L`, clamped `>= 1.0`) below the fragment length to
/// prevent singularities on ultra-short (< 220 bp) transcripts while remaining bit-exact
/// `L - insert_median + 1` for all standard transcripts (`L >= 222 bp` at `insert_median = 200`).
#[inline]
pub fn effective_transcript_length(exonic_len: u32, insert_median: f32) -> f64 {
    let l = (exonic_len.max(1)) as f64;
    let f = if insert_median.is_finite() && insert_median > 0.0 {
        insert_median as f64
    } else {
        1.0
    };
    let raw_eff = l - f + 1.0;
    let smooth_floor = (0.1 * l).max(1.0);
    raw_eff.max(smooth_floor)
}

#[inline]
fn transcript_exonic_len(c: &CandidateTranscript) -> u32 {
    if c.exons.is_empty() {
        c.end.saturating_sub(c.start).max(1)
    } else {
        c.exons
            .iter()
            .map(|&(s, e)| e.saturating_sub(s))
            .sum::<u32>()
            .max(1)
    }
}

/// Solves the coupled two-compartment pre-mRNA / mature-mRNA kinetic model per locus:
///
/// 1. Pre-RNA synthesis rate deconvolution $y^{\text{nasc}}_{r,m} \approx \sum_k A^{\text{pre}}_{r,k} s_{k,m}$
///    via deterministic non-negative projected coordinate descent with exact collinear-class reduction
///    over each isoform's full transcribed genomic span `[start, end)` (including introns).
/// 2. Intron-level co-transcriptional splicing efficiency `cotx_splicing_eff` in `[0, 1]`,
///    comparing observed intronic RNA retention against predicted unspliced pre-RNA load $\hat{\beta}_{\text{nasc}} s_k$.
/// 3. Mature-to-nascent relative RNA half-life $h_{k,s} = \tilde{w}^{\text{mat}}_{k,s} / (s_{k,s} + \epsilon)$
///    (raw un-normalized ratios; call `normalize_cohort_half_lives` across the cohort to normalize median to `1.0`).
/// 4. Pol II pause-release ratio `elongating_body / (promoter_pause + eps)`.
pub fn solve_locus_kinetics(
    graph: &SpliceGraph,
    calib: &CohortCalibration,
    candidates: &mut [CandidateTranscript],
) {
    let k_len = candidates.len();
    let n_rna = calib.num_rna();
    let n_nasc = calib.num_nascent();

    if k_len == 0 || !graph.has_nascent_locus || n_nasc == 0 {
        for cand in candidates.iter_mut() {
            cand.kinetics = None;
        }
        return;
    }

    // Build deterministic nascent observation rows from `graph.nascent_intron_rate_per_edge`
    // (or fallback locus row when edge-level nascent vectors were not populated in mock graphs).
    let rows = build_nascent_obs_rows(graph, calib, candidates);
    if rows.is_empty() {
        for cand in candidates.iter_mut() {
            cand.kinetics = None;
        }
        return;
    }

    let n_rows = rows.len();

    // Build pre-mRNA design matrix A^pre[r][k] over each isoform's FULL transcribed span [start, end)
    // (including introns, because Pol II transcribes continuously across exons and introns).
    let mut a_mat = vec![0.0_f64; n_rows * k_len];
    for (r, row) in rows.iter().enumerate() {
        let seg_len = row.seg_e.saturating_sub(row.seg_s).max(1) as f64;
        for (k, cand) in candidates.iter().enumerate() {
            let tx_s = cand.start;
            let tx_e = cand.end;
            if tx_e > tx_s {
                let ov = row.seg_e.min(tx_e).saturating_sub(row.seg_s.max(tx_s));
                if ov > 0 {
                    a_mat[r * k_len + k] = (ov as f64) / seg_len;
                }
            }
        }
    }

    // Group candidates with identical A^pre columns (e.g., isoforms sharing the exact same [TSS, TES])
    // into collinear equivalence classes so projected coordinate descent is strictly well-conditioned
    // and bit-invariant to candidate ordering.
    let classes = build_collinear_classes(&a_mat, n_rows, k_len);

    // Determine which nascent tracks are matched to at least one RNA sample in the cohort
    let has_affinity_info = n_rna > 0 && !calib.affinity.matched.is_empty();
    let track_matched_any: Vec<bool> = (0..n_nasc)
        .map(|m| {
            if !has_affinity_info {
                true
            } else {
                (0..n_rna).any(|s| calib.affinity.is_matched(s, m))
            }
        })
        .collect();

    // Solve synthesis rates s[k][m] >= 0 (in depth-normalized units) for each matched nascent track m
    let mut synth = vec![vec![0.0_f32; n_nasc]; k_len];
    for m in 0..n_nasc {
        if !track_matched_any[m] {
            continue;
        }
        let norm_m = calib
            .nascent
            .get(m)
            .map(|nc| nc.active_uq_norm.max(1e-3))
            .unwrap_or(1.0) as f64;
        let y_norm: Vec<f64> = rows
            .iter()
            .map(|row| (row.y_raw.get(m).copied().unwrap_or(0.0).max(0.0) as f64) / norm_m)
            .collect();
        let sol = solve_nnls_class_reduced(&a_mat, &rows, &y_norm, &classes, k_len);
        for k in 0..k_len {
            let v = sol[k];
            synth[k][m] = if v.is_finite() && v > 0.0 {
                v as f32
            } else {
                0.0
            };
        }
    }

    // Pre-index graph edges by (donor, acceptor) for O(1) intron co-tx splicing lookups
    let mut splice_edge_by_intron: HashMap<(u32, u32), usize> = HashMap::new();
    let mut ri_edge_by_intron: HashMap<(u32, u32), usize> = HashMap::new();
    for (eid, e) in graph.edges.iter().enumerate() {
        if e.from < graph.exons.len() && e.to < graph.exons.len() {
            let d = graph.exons[e.from].end;
            let a = graph.exons[e.to].start;
            if a > d {
                match e.kind {
                    EdgeKind::Splice => {
                        splice_edge_by_intron.entry((d, a)).or_insert(eid);
                    }
                    EdgeKind::RetainedIntron => {
                        ri_edge_by_intron.entry((d, a)).or_insert(eid);
                    }
                    _ => {}
                }
            }
        }
    }

    // Populate IsoformKineticMetrics for each candidate isoform
    for (k, cand) in candidates.iter_mut().enumerate() {
        let per_sample_synthesis = synth[k].clone();
        let active_samples = select_active_rna_samples(cand, n_rna);

        // Matched nascent tracks for this isoform's active RNA samples
        let iso_matched_tracks: Vec<usize> = if has_affinity_info && !active_samples.is_empty() {
            (0..n_nasc)
                .filter(|&m| {
                    active_samples
                        .iter()
                        .any(|&s| calib.affinity.is_matched(s, m))
                })
                .collect()
        } else {
            (0..n_nasc).filter(|&m| track_matched_any[m]).collect()
        };

        if has_affinity_info && !active_samples.is_empty() && iso_matched_tracks.is_empty() {
            cand.nascent_matched = false;
            cand.kinetics = None;
            continue;
        }

        let synthesis_rate = if iso_matched_tracks.is_empty() {
            0.0_f32
        } else {
            let sum: f64 = iso_matched_tracks
                .iter()
                .map(|&m| per_sample_synthesis[m] as f64)
                .sum();
            (sum / (iso_matched_tracks.len() as f64)) as f32
        };

        let (per_sample_half_life, relative_half_life) = compute_half_lives_for_candidate(
            &cand.weights_per_sample,
            &cand.present_prob_per_sample,
            &per_sample_synthesis,
            calib,
        );

        let cotx_splicing_eff = compute_cotx_splicing_eff(
            graph,
            cand,
            &per_sample_synthesis,
            &active_samples,
            &splice_edge_by_intron,
            &ri_edge_by_intron,
            calib,
        );

        let promoter_pause = resolve_promoter_pause(graph, cand, synthesis_rate);
        let pause_release_ratio =
            (synthesis_rate.max(0.0) / (promoter_pause.max(0.0) + PAUSE_RELEASE_EPS)).max(0.0);

        cand.nascent_matched = true;
        if synthesis_rate > 0.0 {
            cand.nascent_rate = synthesis_rate;
        }
        if graph.nascent_tss_pause_per_node.len() == graph.exons.len() && !graph.exons.is_empty() {
            cand.pause_index = (promoter_pause.max(0.0) / synthesis_rate.max(0.05)).max(0.0);
        }

        cand.kinetics = Some(IsoformKineticMetrics {
            synthesis_rate,
            relative_half_life,
            cotx_splicing_eff,
            pause_release_ratio,
            per_sample_synthesis,
            per_sample_half_life,
        });
    }
}

/// Pre-normalizes cohort-wide median `relative_half_life` (and per-sample half-lives) to `1.0`
/// across expressed nascent-matched `CandidateTranscript`s (`synthesis_rate > 0.0`) before
/// `PathScorerNet` scoring, refreshing `global_features[35]` (`log1p(relative_half_life)`).
pub fn normalize_candidate_half_lives(candidates: &mut [CandidateTranscript]) {
    if candidates.is_empty() {
        return;
    }

    let mut global_vals = Vec::new();
    let mut max_samples = 0usize;
    for c in candidates.iter() {
        if !c.nascent_matched {
            continue;
        }
        let expressed = c.cov_mean > 0.0
            || c.samples_active > 0
            || c.weights_per_sample.iter().any(|&w| w > 0.0);
        if !expressed {
            continue;
        }
        if let Some(ref kin) = c.kinetics {
            max_samples = max_samples.max(kin.per_sample_half_life.len());
            if kin.synthesis_rate > 0.0
                && kin.relative_half_life.is_finite()
                && kin.relative_half_life > 0.0
            {
                global_vals.push(kin.relative_half_life);
            }
        }
    }

    if global_vals.is_empty() {
        return;
    }

    let global_med = median_f32(&mut global_vals);
    let mut per_sample_meds = vec![0.0_f32; max_samples];
    for (s, med_slot) in per_sample_meds.iter_mut().enumerate().take(max_samples) {
        let mut s_vals = Vec::new();
        for c in candidates.iter() {
            if !c.nascent_matched {
                continue;
            }
            if let Some(ref kin) = c.kinetics {
                if kin.synthesis_rate > 0.0 {
                    if let Some(&h) = kin.per_sample_half_life.get(s) {
                        if h.is_finite() && h > 0.0 {
                            s_vals.push(h);
                        }
                    }
                }
            }
        }
        if !s_vals.is_empty() {
            *med_slot = median_f32(&mut s_vals);
        }
    }

    for c in candidates.iter_mut() {
        let has_g35 =
            c.global_features.len() > 35 && c.nascent_matched && c.global_features[17] > 0.0;
        let Some(ref mut kin) = c.kinetics else {
            continue;
        };
        if global_med > 0.0 && kin.relative_half_life.is_finite() && kin.relative_half_life > 0.0 {
            kin.relative_half_life /= global_med;
            if has_g35 {
                c.global_features[35] = kin.relative_half_life.max(0.0).ln_1p();
            }
        }
        for (s, h) in kin.per_sample_half_life.iter_mut().enumerate() {
            let ms = per_sample_meds.get(s).copied().unwrap_or(0.0);
            if ms > 0.0 && h.is_finite() && *h > 0.0 {
                *h /= ms;
            }
        }
    }
}

/// Normalizes cohort-wide median `relative_half_life` (and each per-sample column in
/// `per_sample_half_life`) to `1.0` across expressed nascent-matched `passed_cutoff == true`
/// isoforms, preserving exact within-sample and across-isoform stability ratios.
pub fn normalize_cohort_half_lives(transcripts: &mut [ScoredTranscript]) {
    if transcripts.is_empty() {
        return;
    }

    let collect_vals = |require_passed: bool| -> (Vec<f32>, usize) {
        let mut global_vals = Vec::new();
        let mut max_samples = 0usize;
        for st in transcripts.iter() {
            if require_passed && !st.passed_cutoff {
                continue;
            }
            let c = &st.candidate;
            if !c.nascent_matched {
                continue;
            }
            let expressed = c.cov_mean > 0.0
                || c.samples_active > 0
                || c.weights_per_sample.iter().any(|&w| w > 0.0);
            if !expressed {
                continue;
            }
            if let Some(ref kin) = c.kinetics {
                max_samples = max_samples.max(kin.per_sample_half_life.len());
                if kin.synthesis_rate > 0.0
                    && kin.relative_half_life.is_finite()
                    && kin.relative_half_life > 0.0
                {
                    global_vals.push(kin.relative_half_life);
                }
            }
        }
        (global_vals, max_samples)
    };

    let (mut global_vals, mut max_samples) = collect_vals(true);
    let use_passed_filter = !global_vals.is_empty();
    if !use_passed_filter {
        let (fallback_vals, fb_max) = collect_vals(false);
        global_vals = fallback_vals;
        max_samples = fb_max;
    }

    if global_vals.is_empty() {
        return;
    }

    let global_med = median_f32(&mut global_vals);

    let mut per_sample_meds = vec![0.0_f32; max_samples];
    for (s, med_slot) in per_sample_meds.iter_mut().enumerate().take(max_samples) {
        let mut s_vals = Vec::new();
        for st in transcripts.iter() {
            if use_passed_filter && !st.passed_cutoff {
                continue;
            }
            let c = &st.candidate;
            if !c.nascent_matched {
                continue;
            }
            if let Some(ref kin) = c.kinetics {
                if let Some(&h) = kin.per_sample_half_life.get(s) {
                    if h.is_finite() && h > 0.0 {
                        s_vals.push(h);
                    }
                }
            }
        }
        if !s_vals.is_empty() {
            *med_slot = median_f32(&mut s_vals);
        }
    }

    for st in transcripts.iter_mut() {
        let Some(ref mut kin) = st.candidate.kinetics else {
            continue;
        };
        if global_med > 0.0 && kin.relative_half_life.is_finite() && kin.relative_half_life > 0.0 {
            kin.relative_half_life /= global_med;
        }
        for (s, h) in kin.per_sample_half_life.iter_mut().enumerate() {
            let ms = per_sample_meds.get(s).copied().unwrap_or(0.0);
            if ms > 0.0 && h.is_finite() && *h > 0.0 {
                *h /= ms;
            }
        }
    }
}

/// Post-cutoff locus-grouped effective-length (`L_eff = max(1, L - insert_median + 1)`)
/// coverage/TPM refit strictly over surviving `passed_cutoff == true` transcripts.
///
/// Reclaims exon-level coverage mass previously absorbed by rejected decoy transcripts
/// via deterministic multiplicative EM per connected locus, then computes effective-length-
/// normalized TPM and FPKM across surviving transcripts while guaranteeing exact
/// $\sum_{t \in \text{passed}} \text{TPM}_{t,s} = 10^6$ for every active sample `s`.
pub fn refit_post_cutoff_quantification(
    transcripts: &mut [ScoredTranscript],
    calib: &CohortCalibration,
) {
    let is_pure_lr = calib.is_pure_long_read();
    let n_rna = if calib.num_rna() > 0 {
        calib.num_rna()
    } else if is_pure_lr {
        transcripts
            .iter()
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
    if n_rna == 0 || transcripts.is_empty() {
        return;
    }

    let any_weights = transcripts
        .iter()
        .any(|st| st.passed_cutoff && !st.candidate.weights_per_sample.is_empty());

    // 1. Locus-grouped deterministic EM refit reclaiming coverage stolen by rejected decoys
    if any_weights {
        let groups = partition_scored_loci(transcripts);
        for grp in groups {
            refit_locus_group_em(transcripts, &grp, n_rna);
        }
    }

    // 2. Refresh raw half-lives if kinetic metrics were already attached to surviving transcripts
    if any_weights && calib.num_nascent() > 0 {
        for st in transcripts.iter_mut().filter(|st| st.passed_cutoff) {
            if let Some(ref mut kin) = st.candidate.kinetics {
                if kin.per_sample_synthesis.len() == calib.num_nascent() {
                    let (per_s_hl, rel_hl) = compute_half_lives_for_candidate(
                        &st.candidate.weights_per_sample,
                        &st.candidate.present_prob_per_sample,
                        &kin.per_sample_synthesis,
                        calib,
                    );
                    kin.per_sample_half_life = per_s_hl;
                    kin.relative_half_life = rel_hl;
                }
            }
        }
    }

    // 2b. Pure-LR post-refit prune of dead (`cov < 0.05`) promoted novel-UTR multi-UTR siblings:
    //     if NNLS/EM leaves `< 0.05` coverage on a promoted `is_guide_seeded && reference_id.is_none()`
    //     multi-UTR sibling while another surviving transcript on the same intron chain carries
    //     `cov >= 0.05`, mark the dead sibling `passed_cutoff = false` BEFORE final TPM
    //     normalization so `.gtf` and `.quant.tsv` stay in exact sync and sum(TPM) == 1e6.
    if is_pure_lr {
        let post_cov_for = |c: &CandidateTranscript| -> f32 {
            if c.weights_per_sample.is_empty() {
                return c.cov_mean;
            }
            let n_f = n_rna as f64;
            let mut cov_active_total = 0.0_f64;
            let mut cov_active_cnt = 0usize;
            let mut cov_all_total = 0.0_f64;
            for s in 0..n_rna {
                let w = c
                    .weights_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0) as f64;
                let w = if w.is_finite() { w } else { 0.0 };
                let p = c.present_prob_per_sample.get(s).copied().unwrap_or(0.0);
                cov_all_total += w;
                if p >= 0.5 {
                    cov_active_total += w;
                    cov_active_cnt += 1;
                }
            }
            if cov_active_cnt > 0 {
                (cov_active_total / cov_active_cnt as f64) as f32
            } else {
                (cov_all_total / n_f) as f32
            }
        };
        let mut ic_has_live_sibling: std::collections::BTreeSet<(
            usize,
            Strand,
            Vec<(u32, u32)>,
        )> = std::collections::BTreeSet::new();
        for st in transcripts.iter() {
            let c = &st.candidate;
            if st.passed_cutoff && !c.introns.is_empty() && post_cov_for(c) >= 0.05 {
                ic_has_live_sibling.insert((c.chrom_id, c.strand, c.introns.clone()));
            }
        }
        for st in transcripts.iter_mut() {
            let c = &st.candidate;
            if st.passed_cutoff
                && c.is_guide_seeded
                && c.reference_id.is_none()
                && !c.introns.is_empty()
                && post_cov_for(c) < 0.05
                && ic_has_live_sibling.contains(&(c.chrom_id, c.strand, c.introns.clone()))
            {
                st.passed_cutoff = false;
                st.candidate.cov_mean = 0.0;
            }
        }
    }

    // 3. Effective-length-normalized cohort TPM / FPKM across surviving transcripts
    //    (computed in canonical sorted order for bit-determinism across thread counts)
    let mut passed_order: Vec<usize> = transcripts
        .iter()
        .enumerate()
        .filter_map(|(i, st)| if st.passed_cutoff { Some(i) } else { None })
        .collect();
    passed_order.sort_by(|&a, &b| {
        let ca = &transcripts[a].candidate;
        let cb = &transcripts[b].candidate;
        ca.chrom_id
            .cmp(&cb.chrom_id)
            .then_with(|| ca.start.cmp(&cb.start))
            .then_with(|| ca.end.cmp(&cb.end))
            .then_with(|| ca.strand.cmp(&cb.strand))
            .then_with(|| ca.exons.cmp(&cb.exons))
            .then_with(|| {
                transcripts[a]
                    .transcript_id
                    .cmp(&transcripts[b].transcript_id)
            })
            .then_with(|| a.cmp(&b))
    });

    // Zero rejected decoy TPMs so decoys never contribute or retain stale TPM
    for st in transcripts.iter_mut().filter(|st| !st.passed_cutoff) {
        st.candidate.tpm_per_sample = vec![0.0_f32; n_rna];
        st.candidate.tpm_mean = 0.0;
    }

    if passed_order.is_empty() {
        return;
    }

    let default_rc = RnaCalibration::default();

    if any_weights {
        let mut sum_rate = vec![0.0_f64; n_rna];
        let mut sum_bp = vec![0.0_f64; n_rna];

        for &idx in &passed_order {
            let c = &transcripts[idx].candidate;
            let len_u = transcript_exonic_len(c);
            let len_f = len_u as f64;
            for s in 0..n_rna {
                let w = c.weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                if w.is_finite() && w > 0.0 {
                    // In standalone long-read mode, each full-length read directly represents
                    // one molecule (`rate = w`); short-read/hybrid retain exact effective-length
                    // (`L_eff = max(1, L - insert_median + 1)`) normalization.
                    let rate = if is_pure_lr {
                        w
                    } else {
                        let rc = calib.rna.get(s).unwrap_or(&default_rc);
                        let l_eff = effective_transcript_length(len_u, rc.insert_median);
                        (w * len_f) / l_eff
                    };
                    sum_rate[s] += rate;
                    sum_bp[s] += w * len_f;
                }
            }
        }

        let n_f = n_rna as f64;
        for &idx in &passed_order {
            let c = &mut transcripts[idx].candidate;
            if c.weights_per_sample.is_empty() {
                continue;
            }
            let len_u = transcript_exonic_len(c);
            let len_f = len_u as f64;
            let mut tpm_vec = vec![0.0_f32; n_rna];
            let mut tpm_total = 0.0_f64;
            let mut cov_active_total = 0.0_f64;
            let mut cov_active_cnt = 0usize;
            let mut cov_all_total = 0.0_f64;
            let mut fpkm_total = 0.0_f64;

            for s in 0..n_rna {
                let w = c.weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                let w = if w.is_finite() { w } else { 0.0 };
                let p = c.present_prob_per_sample.get(s).copied().unwrap_or(0.0);
                let rc = calib.rna.get(s).unwrap_or(&default_rc);
                let rate = if is_pure_lr {
                    w
                } else {
                    let l_eff = effective_transcript_length(len_u, rc.insert_median);
                    (w * len_f) / l_eff
                };

                let tpm = if sum_rate[s] > 0.0 {
                    (rate / sum_rate[s]) * 1_000_000.0
                } else {
                    0.0
                };
                let denom_bp = if rc.mapped_bp > 0.0 {
                    rc.mapped_bp
                } else {
                    sum_bp[s]
                };
                let fpkm = if denom_bp > 0.0 {
                    (rate * 1_000_000_000.0) / denom_bp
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
        // Fallback when weights_per_sample is absent and only tpm_per_sample was supplied
        let mut sum_tpm = vec![0.0_f64; n_rna];
        for &idx in &passed_order {
            let c = &transcripts[idx].candidate;
            for (s, slot) in sum_tpm.iter_mut().enumerate() {
                let v = c.tpm_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                if v.is_finite() {
                    *slot += v;
                }
            }
        }
        let n_f = n_rna as f64;
        for &idx in &passed_order {
            let c = &mut transcripts[idx].candidate;
            let mut tpm_vec = vec![0.0_f32; n_rna];
            let mut total = 0.0_f64;
            for s in 0..n_rna {
                let v = c.tpm_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                let norm_v = if v.is_finite() && sum_tpm[s] > 0.0 {
                    (v / sum_tpm[s]) * 1_000_000.0
                } else {
                    0.0
                };
                tpm_vec[s] = norm_v as f32;
                total += norm_v;
            }
            c.tpm_per_sample = tpm_vec;
            c.tpm_mean = (total / n_f) as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn build_nascent_obs_rows(
    graph: &SpliceGraph,
    calib: &CohortCalibration,
    candidates: &[CandidateTranscript],
) -> Vec<NascentObsRow> {
    let n_nasc = calib.num_nascent();
    if graph.nascent_intron_rate_per_edge.len() == graph.edges.len() && !graph.edges.is_empty() {
        // Deduplicate exact (seg_s, seg_e, is_intron) spans deterministically via BTreeMap
        let mut dedup: BTreeMap<(u32, u32, bool), (Vec<f64>, usize)> = BTreeMap::new();
        let mut has_non_pause = false;

        let cand_pause_windows: Vec<(u32, u32)> = candidates
            .iter()
            .map(|c| match c.strand {
                Strand::Minus => (c.end.saturating_sub(150), c.end),
                Strand::Plus | Strand::Unstranded => (c.start, c.start.saturating_add(150)),
            })
            .collect();

        for (eid, e) in graph.edges.iter().enumerate() {
            let row = &graph.nascent_intron_rate_per_edge[eid];
            if row.len() < n_nasc {
                continue;
            }
            let (seg_s, seg_e, is_intron) = match e.kind {
                EdgeKind::Splice | EdgeKind::RetainedIntron => {
                    if e.from < graph.exons.len() && e.to < graph.exons.len() {
                        (graph.exons[e.from].end, graph.exons[e.to].start, true)
                    } else {
                        continue;
                    }
                }
                EdgeKind::Contiguous => {
                    if e.from < graph.exons.len() && e.to < graph.exons.len() {
                        let bpos = graph.exons[e.from].end;
                        (
                            bpos.saturating_sub(50).max(graph.exons[e.from].start),
                            bpos.saturating_add(50).min(graph.exons[e.to].end),
                            false,
                        )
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
            let strictly_in_pause = !is_intron
                && cand_pause_windows
                    .iter()
                    .any(|&(ps, pe)| seg_s >= ps && seg_e <= pe);
            if !strictly_in_pause {
                has_non_pause = true;
            }
            let entry = dedup
                .entry((seg_s, seg_e, is_intron))
                .or_insert_with(|| (vec![0.0_f64; n_nasc], 0));
            for m in 0..n_nasc {
                entry.0[m] += row[m].max(0.0) as f64;
            }
            entry.1 += 1;
        }

        let mut rows = Vec::with_capacity(dedup.len());
        for ((seg_s, seg_e, is_intron), (sum_v, cnt)) in dedup {
            let denom = cnt.max(1) as f64;
            let y_raw: Vec<f32> = sum_v.into_iter().map(|v| (v / denom) as f32).collect();
            let base_w = ((seg_e - seg_s).max(10) as f64 / 100.0).clamp(1.0, 20.0);
            let strictly_in_pause = !is_intron
                && cand_pause_windows
                    .iter()
                    .any(|&(ps, pe)| seg_s >= ps && seg_e <= pe);
            let omega = if has_non_pause && strictly_in_pause {
                0.25 * base_w
            } else {
                base_w
            };
            rows.push(NascentObsRow {
                seg_s,
                seg_e,
                omega,
                y_raw,
            });
        }
        if !rows.is_empty() {
            return rows;
        }
    }

    // Fallback when edge-level nascent signals are absent: single locus-level row
    if graph.end > graph.start && graph.nascent_rate_locus > 0.0 {
        let y_raw: Vec<f32> = (0..n_nasc)
            .map(|m| {
                let norm_m = calib
                    .nascent
                    .get(m)
                    .map(|nc| nc.active_uq_norm.max(1e-3))
                    .unwrap_or(1.0);
                graph.nascent_rate_locus * norm_m
            })
            .collect();
        return vec![NascentObsRow {
            seg_s: graph.start,
            seg_e: graph.end,
            omega: 10.0,
            y_raw,
        }];
    }

    Vec::new()
}

/// Groups columns of `a_mat` (`n_rows x k_len`) that are identical (within `1e-9`) into
/// deterministic equivalence classes.
fn build_collinear_classes(a_mat: &[f64], n_rows: usize, k_len: usize) -> Vec<Vec<usize>> {
    let mut classes: Vec<Vec<usize>> = Vec::new();
    for k in 0..k_len {
        let mut matched_class = None;
        for (ci, members) in classes.iter().enumerate() {
            let rep = members[0];
            let mut same = true;
            for r in 0..n_rows {
                if (a_mat[r * k_len + k] - a_mat[r * k_len + rep]).abs() > 1e-9 {
                    same = false;
                    break;
                }
            }
            if same {
                matched_class = Some(ci);
                break;
            }
        }
        if let Some(ci) = matched_class {
            classes[ci].push(k);
        } else {
            classes.push(vec![k]);
        }
    }
    classes
}

/// Solves weighted non-negative least squares with tiny Tikhonov regularization:
/// `min_{s >= 0} 0.5 * sum_r omega_r * (y_r - sum_k A[r,k] s_k)^2 + 0.5 * lambda * sum_k s_k^2`
/// using exact collinear-class reduction followed by deterministic symmetric projected
/// Gauss-Seidel coordinate descent.
fn solve_nnls_class_reduced(
    a_mat: &[f64],
    rows: &[NascentObsRow],
    y_norm: &[f64],
    classes: &[Vec<usize>],
    k_len: usize,
) -> Vec<f64> {
    let c_len = classes.len();
    let n_rows = rows.len();
    if c_len == 0 || k_len == 0 {
        return Vec::new();
    }

    let mut gram = vec![0.0_f64; c_len * c_len];
    let mut rhs = vec![0.0_f64; c_len];
    let mut diag_sum = 0.0_f64;

    for ci in 0..c_len {
        let rep_i = classes[ci][0];
        let mut bi = 0.0_f64;
        for r in 0..n_rows {
            let a_ri = a_mat[r * k_len + rep_i];
            if a_ri != 0.0 {
                bi += rows[r].omega * a_ri * y_norm[r];
            }
        }
        rhs[ci] = bi;
        for cj in ci..c_len {
            let rep_j = classes[cj][0];
            let mut g_ij = 0.0_f64;
            for r in 0..n_rows {
                let a_ri = a_mat[r * k_len + rep_i];
                let a_rj = a_mat[r * k_len + rep_j];
                if a_ri != 0.0 && a_rj != 0.0 {
                    g_ij += rows[r].omega * a_ri * a_rj;
                }
            }
            gram[ci * c_len + cj] = g_ij;
            gram[cj * c_len + ci] = g_ij;
            if ci == cj {
                diag_sum += g_ij;
            }
        }
    }

    let mean_diag = diag_sum / (c_len as f64);
    let lambda = (1e-5 * mean_diag).max(1e-9);
    for (ci, members) in classes.iter().enumerate() {
        // Exact reduced-problem L2 regularizer for sum S_C = sum_{k in C} s_k with s_k = S_C / |C|
        gram[ci * c_len + ci] += lambda / (members.len().max(1) as f64);
    }

    // Symmetric non-negative initializer
    let mut s_class = vec![0.0_f64; c_len];
    for ci in 0..c_len {
        let row_sum: f64 = (0..c_len).map(|cj| gram[ci * c_len + cj]).sum();
        if row_sum > 1e-12 && rhs[ci] > 0.0 {
            s_class[ci] = rhs[ci] / row_sum;
        }
    }

    // Deterministic forward+backward projected Gauss-Seidel coordinate descent
    for _ in 0..MAX_NNLS_CD_ITERS {
        let mut max_delta = 0.0_f64;
        let mut max_s = 0.0_f64;

        for ci in 0..c_len {
            let diag = gram[ci * c_len + ci];
            if diag <= 1e-15 {
                s_class[ci] = 0.0;
                continue;
            }
            let mut resid = rhs[ci];
            for cj in 0..c_len {
                if cj != ci {
                    resid -= gram[ci * c_len + cj] * s_class[cj];
                }
            }
            let new_val = (resid / diag).max(0.0);
            let d = (new_val - s_class[ci]).abs();
            s_class[ci] = new_val;
            if d > max_delta {
                max_delta = d;
            }
            if new_val > max_s {
                max_s = new_val;
            }
        }

        for ci in (0..c_len).rev() {
            let diag = gram[ci * c_len + ci];
            if diag <= 1e-15 {
                s_class[ci] = 0.0;
                continue;
            }
            let mut resid = rhs[ci];
            for cj in 0..c_len {
                if cj != ci {
                    resid -= gram[ci * c_len + cj] * s_class[cj];
                }
            }
            let new_val = (resid / diag).max(0.0);
            let d = (new_val - s_class[ci]).abs();
            s_class[ci] = new_val;
            if d > max_delta {
                max_delta = d;
            }
            if new_val > max_s {
                max_s = new_val;
            }
        }

        if max_delta <= NNLS_CONVERGENCE_TOL * (1.0 + max_s) {
            break;
        }
    }

    // Unpack equal share across collinear class members
    let mut out = vec![0.0_f64; k_len];
    for (ci, members) in classes.iter().enumerate() {
        let share = s_class[ci] / (members.len().max(1) as f64);
        for &k in members {
            out[k] = share;
        }
    }
    out
}

fn select_active_rna_samples(cand: &CandidateTranscript, n_rna: usize) -> Vec<usize> {
    let mut active: Vec<usize> = (0..n_rna)
        .filter(|&s| cand.present_prob_per_sample.get(s).copied().unwrap_or(0.0) >= 0.5)
        .collect();
    if active.is_empty() {
        active = (0..n_rna)
            .filter(|&s| cand.weights_per_sample.get(s).copied().unwrap_or(0.0) > 0.0)
            .collect();
    }
    active
}

fn compute_half_lives_for_candidate(
    weights_per_sample: &[f32],
    present_prob_per_sample: &[f32],
    per_sample_synthesis: &[f32],
    calib: &CohortCalibration,
) -> (Vec<f32>, f32) {
    let n_rna = calib.num_rna();
    let n_nasc = calib.num_nascent();
    if n_rna == 0 || n_nasc == 0 {
        return (vec![0.0_f32; n_rna], 0.0);
    }

    let has_affinity_info = !calib.affinity.matched.is_empty();
    let mut per_sample_hl = vec![0.0_f32; n_rna];
    let mut active_hl_sum = 0.0_f64;
    let mut active_hl_cnt = 0usize;
    let mut pos_hl_sum = 0.0_f64;
    let mut pos_hl_cnt = 0usize;

    for (s, hl_slot) in per_sample_hl.iter_mut().enumerate().take(n_rna) {
        let matched_m: Vec<usize> = if has_affinity_info {
            calib.affinity.matched_tracks(s)
        } else {
            (0..n_nasc).collect()
        };
        if matched_m.is_empty() {
            continue;
        }
        let w_raw = weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
        if !w_raw.is_finite() || w_raw <= 0.0 {
            continue;
        }
        let norm_s = calib
            .rna
            .get(s)
            .map(|rc| rc.norm_factor.max(1.0))
            .unwrap_or(1.0) as f64;
        let w_norm = w_raw / norm_s;

        let mut synth_sum = 0.0_f64;
        let mut nf_norm_sum = 0.0_f64;
        for &m in &matched_m {
            synth_sum += per_sample_synthesis.get(m).copied().unwrap_or(0.0).max(0.0) as f64;
            let (nf, uq) = calib
                .nascent
                .get(m)
                .map(|nc| (nc.noise_floor.max(0.0), nc.active_uq_norm.max(1e-3)))
                .unwrap_or((0.01, 1.0));
            nf_norm_sum += (nf as f64) / (uq as f64);
        }
        let m_cnt = matched_m.len() as f64;
        let s_ks = synth_sum / m_cnt;
        let eps = (nf_norm_sum / m_cnt).clamp(1e-3, 0.05);
        let h_ks = w_norm / (s_ks + eps);
        if h_ks.is_finite() && h_ks > 0.0 {
            *hl_slot = h_ks as f32;
            pos_hl_sum += h_ks;
            pos_hl_cnt += 1;
            let p_s = present_prob_per_sample.get(s).copied().unwrap_or(0.0);
            if p_s >= 0.5 {
                active_hl_sum += h_ks;
                active_hl_cnt += 1;
            }
        }
    }

    let rel_hl = if active_hl_cnt > 0 {
        (active_hl_sum / (active_hl_cnt as f64)) as f32
    } else if pos_hl_cnt > 0 {
        (pos_hl_sum / (pos_hl_cnt as f64)) as f32
    } else {
        0.0
    };

    (per_sample_hl, rel_hl)
}

#[allow(clippy::too_many_arguments)]
fn compute_cotx_splicing_eff(
    graph: &SpliceGraph,
    cand: &CandidateTranscript,
    per_sample_synthesis: &[f32],
    active_samples: &[usize],
    splice_edge_by_intron: &HashMap<(u32, u32), usize>,
    ri_edge_by_intron: &HashMap<(u32, u32), usize>,
    calib: &CohortCalibration,
) -> f32 {
    if cand.introns.is_empty() {
        return 1.0;
    }
    let n_rna = calib.num_rna();
    let n_nasc = calib.num_nascent();
    if n_rna == 0 {
        return 1.0;
    }

    let samples: Vec<usize> = if active_samples.is_empty() {
        (0..n_rna).collect()
    } else {
        active_samples.to_vec()
    };
    let has_affinity_info = !calib.affinity.matched.is_empty();
    let default_rc = RnaCalibration::default();

    let mut eff_sum = 0.0_f64;
    let mut eff_cnt = 0usize;

    for &(donor, acceptor) in &cand.introns {
        let sp_eid = splice_edge_by_intron.get(&(donor, acceptor)).copied();
        let ri_eid = ri_edge_by_intron.get(&(donor, acceptor)).copied();

        for &s in &samples {
            let matched_m: Vec<usize> = if has_affinity_info {
                calib.affinity.matched_tracks(s)
            } else {
                (0..n_nasc).collect()
            };
            if matched_m.is_empty() {
                continue;
            }
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            let w_s = cand
                .weights_per_sample
                .get(s)
                .copied()
                .unwrap_or(0.0)
                .max(0.0);

            let c_spliced = match sp_eid {
                Some(eid) => graph.edges[eid]
                    .cov_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    .max(w_s)
                    .max(0.0),
                None => w_s,
            };

            let c_intron_raw = if let Some(reid) = ri_eid {
                graph.edges[reid]
                    .cov_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0)
            } else if let Some(seid) = sp_eid {
                let u = graph.edges[seid].from;
                let v = graph.edges[seid].to;
                let adj_u = graph
                    .exons
                    .get(u)
                    .and_then(|ex| ex.adj_intron_cov_per_sample.get(s).copied())
                    .unwrap_or(0.0)
                    .max(0.0);
                let adj_v = graph
                    .exons
                    .get(v)
                    .and_then(|ex| ex.adj_intron_cov_per_sample.get(s).copied())
                    .unwrap_or(0.0)
                    .max(0.0);
                0.5 * (adj_u + adj_v)
            } else {
                0.0
            };
            let c_intron = (c_intron_raw - rc.mu_bg.max(0.0)).max(0.0);

            // Predicted co-transcriptional unspliced pre-RNA load: mean_m(beta_nasc[s][m] * s_raw[k][m])
            let mut pred_sum = 0.0_f64;
            for &m in &matched_m {
                let beta = calib
                    .affinity
                    .beta_nasc
                    .get(s)
                    .and_then(|row| row.get(m))
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0) as f64;
                let uq = calib
                    .nascent
                    .get(m)
                    .map(|nc| nc.active_uq_norm.max(1e-3))
                    .unwrap_or(1.0) as f64;
                let s_raw =
                    (per_sample_synthesis.get(m).copied().unwrap_or(0.0).max(0.0) as f64) * uq;
                let n_obs = if s_raw > 0.0 {
                    s_raw
                } else if let Some(seid) = sp_eid {
                    graph
                        .nascent_intron_rate_per_edge
                        .get(seid)
                        .and_then(|row| row.get(m).copied())
                        .unwrap_or(0.0)
                        .max(0.0) as f64
                } else {
                    0.0
                };
                pred_sum += beta * n_obs;
            }
            let pred_pre = pred_sum / (matched_m.len() as f64);

            let c_sp_f = c_spliced as f64;
            let c_in_f = c_intron as f64;
            let excess = (c_in_f - pred_pre).max(0.0);
            let num = c_sp_f + pred_pre;
            let den = num + 2.0 * excess + c_in_f;
            if den > 1e-6 {
                eff_sum += (num / den).clamp(0.0, 1.0);
                eff_cnt += 1;
            }
        }
    }

    if eff_cnt > 0 {
        (eff_sum / (eff_cnt as f64)).clamp(0.0, 1.0) as f32
    } else {
        1.0
    }
}

fn resolve_promoter_pause(
    graph: &SpliceGraph,
    cand: &CandidateTranscript,
    synthesis_rate: f32,
) -> f32 {
    if graph.nascent_tss_pause_per_node.len() == graph.exons.len() && !graph.exons.is_empty() {
        let tss_idx = match cand.strand {
            Strand::Minus => {
                let tss = cand.end;
                graph.exons.iter().position(|n| n.end == tss).or_else(|| {
                    let p = tss.saturating_sub(1);
                    graph.exons.iter().position(|n| n.start <= p && p < n.end)
                })
            }
            Strand::Plus | Strand::Unstranded => {
                let tss = cand.start;
                graph.exons.iter().position(|n| n.start == tss).or_else(|| {
                    graph
                        .exons
                        .iter()
                        .position(|n| n.start <= tss && tss < n.end)
                })
            }
        };
        if let Some(ti) = tss_idx {
            return graph.nascent_tss_pause_per_node[ti].max(0.0);
        }
    }
    let fallback_rate = if synthesis_rate > 0.0 {
        synthesis_rate
    } else {
        graph.nascent_rate_locus.max(0.0)
    };
    (graph.pause_index_locus.max(0.0) * fallback_rate).max(0.0)
}

fn partition_scored_loci(transcripts: &[ScoredTranscript]) -> Vec<Vec<usize>> {
    let mut by_cs: BTreeMap<(usize, Strand), Vec<usize>> = BTreeMap::new();
    for (idx, st) in transcripts.iter().enumerate() {
        by_cs
            .entry((st.candidate.chrom_id, st.candidate.strand))
            .or_default()
            .push(idx);
    }

    let mut groups: Vec<Vec<usize>> = Vec::new();
    for ((_chrom_id, _strand), mut idxs) in by_cs {
        idxs.sort_by(|&a, &b| {
            let ca = &transcripts[a].candidate;
            let cb = &transcripts[b].candidate;
            ca.start
                .cmp(&cb.start)
                .then_with(|| ca.end.cmp(&cb.end))
                .then_with(|| ca.exons.cmp(&cb.exons))
                .then_with(|| a.cmp(&b))
        });

        let mut cur: Vec<usize> = Vec::new();
        let mut cur_end: u32 = 0;
        for i in idxs {
            let cs = transcripts[i].candidate.start;
            let ce = transcripts[i].candidate.end.max(cs.saturating_add(1));
            if cur.is_empty() {
                cur.push(i);
                cur_end = ce;
            } else if cs < cur_end {
                cur.push(i);
                if ce > cur_end {
                    cur_end = ce;
                }
            } else {
                groups.push(cur);
                cur = vec![i];
                cur_end = ce;
            }
        }
        if !cur.is_empty() {
            groups.push(cur);
        }
    }
    groups
}

/// Re-solves exon-segment coverage flow strictly over surviving `passed_cutoff == true`
/// transcripts in a connected locus so rejected decoys never steal coverage mass.
fn refit_locus_group_em(transcripts: &mut [ScoredTranscript], grp: &[usize], n_rna: usize) {
    let mut surviving: Vec<usize> = Vec::new();
    let mut has_rejected_mass = false;

    for &idx in grp {
        if transcripts[idx].passed_cutoff {
            surviving.push(idx);
        } else if transcripts[idx]
            .candidate
            .weights_per_sample
            .iter()
            .any(|&w| w.is_finite() && w > 0.0)
        {
            has_rejected_mass = true;
        }
    }

    if surviving.is_empty() || !has_rejected_mass {
        return;
    }

    // Collect elementary non-overlapping exon segments across all transcripts in the locus
    let mut coords: Vec<u32> = Vec::with_capacity(grp.len() * 4);
    for &idx in grp {
        let c = &transcripts[idx].candidate;
        if c.exons.is_empty() {
            if c.end > c.start {
                coords.push(c.start);
                coords.push(c.end);
            }
        } else {
            for &(es, ee) in &c.exons {
                if ee > es {
                    coords.push(es);
                    coords.push(ee);
                }
            }
        }
    }
    coords.sort_unstable();
    coords.dedup();
    if coords.len() < 2 {
        return;
    }

    let k_surv = surviving.len();
    let mut seg_lens: Vec<f64> = Vec::new();
    let mut seg_surv_members: Vec<Vec<usize>> = Vec::new();
    let mut seg_y_per_sample: Vec<Vec<f64>> = vec![Vec::new(); n_rna];
    let mut tx_len_surv = vec![0.0_f64; k_surv];

    let covers_interval = |c: &CandidateTranscript, a: u32, b: u32| -> bool {
        if c.exons.is_empty() {
            c.start <= a && b <= c.end
        } else {
            c.exons.iter().any(|&(es, ee)| es <= a && b <= ee)
        }
    };

    for win in coords.windows(2) {
        let a = win[0];
        let b = win[1];
        if b <= a {
            continue;
        }
        let mut members = Vec::new();
        for (local_k, &global_idx) in surviving.iter().enumerate() {
            if covers_interval(&transcripts[global_idx].candidate, a, b) {
                members.push(local_k);
            }
        }
        // Ignore decoy-only segments not covered by any surviving transcript
        if members.is_empty() {
            continue;
        }
        let seg_len = (b - a) as f64;
        for &lk in &members {
            tx_len_surv[lk] += seg_len;
        }
        seg_lens.push(seg_len);
        seg_surv_members.push(members);

        for (s, y_vec) in seg_y_per_sample.iter_mut().enumerate().take(n_rna) {
            let mut y_rs = 0.0_f64;
            for &global_idx in grp {
                let c = &transcripts[global_idx].candidate;
                if covers_interval(c, a, b) {
                    let w = c.weights_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                    if w.is_finite() {
                        y_rs += w;
                    }
                }
            }
            y_vec.push(y_rs);
        }
    }

    let n_segs = seg_lens.len();
    if n_segs == 0 {
        return;
    }

    // Multiplicative EM per sample s (strictly non-negative, mass-conserving, deterministic)
    let mut updated_w = vec![vec![0.0_f32; n_rna]; k_surv];
    for s in 0..n_rna {
        let mut w_cur: Vec<f64> = surviving
            .iter()
            .map(|&gi| {
                let w = transcripts[gi]
                    .candidate
                    .weights_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0) as f64;
                if w.is_finite() {
                    w
                } else {
                    0.0
                }
            })
            .collect();

        if w_cur.iter().all(|&v| v <= 0.0) {
            continue;
        }

        let y_s = &seg_y_per_sample[s];
        let mut num = vec![0.0_f64; k_surv];
        for _iter in 0..MAX_REFIT_EM_ITERS {
            num.fill(0.0);
            for r in 0..n_segs {
                let y_r = y_s[r];
                if y_r <= 0.0 {
                    continue;
                }
                let mut pred_r = 0.0_f64;
                for &lk in &seg_surv_members[r] {
                    pred_r += w_cur[lk];
                }
                if pred_r <= 1e-12 {
                    continue;
                }
                let scale = (seg_lens[r] * y_r) / pred_r;
                for &lk in &seg_surv_members[r] {
                    num[lk] += scale * w_cur[lk];
                }
            }

            let mut max_rel = 0.0_f64;
            for lk in 0..k_surv {
                if tx_len_surv[lk] <= 0.0 || w_cur[lk] <= 0.0 {
                    continue;
                }
                let new_w = (num[lk] / tx_len_surv[lk]).max(0.0);
                let rel = (new_w - w_cur[lk]).abs() / w_cur[lk].max(1e-9);
                w_cur[lk] = new_w;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            if max_rel <= REFIT_EM_TOL {
                break;
            }
        }

        for lk in 0..k_surv {
            updated_w[lk][s] = w_cur[lk] as f32;
        }
    }

    for (lk, &gi) in surviving.iter().enumerate() {
        let c = &mut transcripts[gi].candidate;
        if c.weights_per_sample.len() < n_rna {
            c.weights_per_sample.resize(n_rna, 0.0);
        }
        for s in 0..n_rna {
            c.weights_per_sample[s] = updated_w[lk][s];
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ExonNode, GraphEdge, NascentCalibration, SampleAffinityMatrix};

    fn make_calib_1x1(norm_rna: f32, uq_nasc: f32, beta: f32) -> CohortCalibration {
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "rna0".into(),
            norm_factor: norm_rna,
            mu_bg: 0.05,
            insert_median: 200.0,
            is_paired_end: true,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            noise_floor: 0.01 * uq_nasc,
            active_uq_norm: uq_nasc,
            ..Default::default()
        });
        let mut aff = SampleAffinityMatrix::new(1, 1);
        aff.matched[0][0] = true;
        aff.beta_nasc[0][0] = beta;
        calib.affinity = aff;
        calib
    }

    #[test]
    fn coupled_kinetics_recovers_10x_stability_ratio_and_synthesis_on_alt_tss_2_isoform_locus() {
        // Synthetic 2-isoform locus (distinct promoters / transcribed spans):
        //   Exon 0 [1000, 1200) -> Intron (1200, 3000) -> Exon 1 [3000, 3200) -> Intron (3200, 5000) -> Exon 2 [5000, 5500)
        //   Isoform A (stable canonical, [1000..5500)): true synthesis s_A = 2.0, mature w_A = 40.0 => h_A = 20
        //   Isoform B (unstable NMD alt-TSS, [3000..5500)): true synthesis s_B = 3.0, mature w_B = 6.0 => h_B = 2
        //   True stability ratio h_A / h_B = 10.0!
        //   Observed nascent signal:
        //     Intron 0 (1200..3000): covered ONLY by A => y_nasc = s_A = 2.0
        //     Intron 1 (3200..5000): covered by A + B => y_nasc = s_A + s_B = 5.0
        let exons = vec![
            ExonNode {
                id: 0,
                start: 1_000,
                end: 1_200,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.9,
                p_tes: 0.05,
                cov_per_sample: vec![40.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5],
            },
            ExonNode {
                id: 1,
                start: 3_000,
                end: 3_200,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.85,
                p_tes: 0.05,
                cov_per_sample: vec![46.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5],
            },
            ExonNode {
                id: 2,
                start: 5_000,
                end: 5_500,
                is_tss_candidate: false,
                is_tes_candidate: true,
                p_tss: 0.05,
                p_tes: 0.9,
                cov_per_sample: vec![46.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5],
            },
        ];
        let edges = vec![
            GraphEdge {
                id: 0,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![40.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 40.0,
                junc_phasing_ratio: 1.0,
            },
            GraphEdge {
                id: 1,
                from: 1,
                to: 2,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![46.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 46.0,
                junc_phasing_ratio: 1.0,
            },
        ];

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 1_000,
            end: 5_500,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            has_nascent_locus: true,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 3.5,
            pause_index_locus: 5.0,
            // Edge 0 (intron 1200..3000) = 2.0 (only A); Edge 1 (intron 3200..5000) = 5.0 (A + B)
            nascent_intron_rate_per_edge: vec![vec![2.0], vec![5.0]],
            // Promoter A heavily paused (16.0); Promoter B efficiently releasing (3.0)
            nascent_tss_pause_per_node: vec![16.0, 3.0, 2.0],
            nascent_ttz_drop_per_node: vec![0.0, 0.0, 0.9],
            ..Default::default()
        };

        let calib = make_calib_1x1(1.0, 1.0, 0.5);

        let mut cands = vec![
            CandidateTranscript {
                chrom_id: 0,
                start: 1_000,
                end: 5_500,
                strand: Strand::Plus,
                exons: vec![(1_000, 1_200), (3_000, 3_200), (5_000, 5_500)],
                introns: vec![(1_200, 3_000), (3_200, 5_000)],
                weights_per_sample: vec![40.0],
                present_prob_per_sample: vec![0.99],
                samples_active: 1,
                cov_mean: 40.0,
                nascent_matched: true,
                ..Default::default()
            },
            CandidateTranscript {
                chrom_id: 0,
                start: 3_000,
                end: 5_500,
                strand: Strand::Plus,
                exons: vec![(3_000, 3_200), (5_000, 5_500)],
                introns: vec![(3_200, 5_000)],
                weights_per_sample: vec![6.0],
                present_prob_per_sample: vec![0.95],
                samples_active: 1,
                cov_mean: 6.0,
                nascent_matched: true,
                ..Default::default()
            },
        ];

        solve_locus_kinetics(&graph, &calib, &mut cands);

        let kin_a = cands[0].kinetics.as_ref().expect("isoform A kinetics");
        let kin_b = cands[1].kinetics.as_ref().expect("isoform B kinetics");

        assert!(
            (kin_a.synthesis_rate - 2.0).abs() < 0.02,
            "expected deconvolved s_A ~ 2.0, got {}",
            kin_a.synthesis_rate
        );
        assert!(
            (kin_b.synthesis_rate - 3.0).abs() < 0.02,
            "expected deconvolved s_B ~ 3.0, got {}",
            kin_b.synthesis_rate
        );

        let ratio = kin_a.relative_half_life / kin_b.relative_half_life;
        assert!(
            (ratio - 10.0).abs() < 0.25,
            "expected 10.0x stability ratio h_A/h_B, got {ratio} (h_A={}, h_B={})",
            kin_a.relative_half_life,
            kin_b.relative_half_life
        );

        // Promoter A (pause=16, body=2 -> release ~ 0.125) vs Promoter B (pause=3, body=3 -> release ~ 0.98)
        assert!(
            kin_b.pause_release_ratio > 5.0 * kin_a.pause_release_ratio,
            "expected Promoter B pause_release_ratio ({}) >> Promoter A ({})",
            kin_b.pause_release_ratio,
            kin_a.pause_release_ratio
        );

        // Verify cohort median normalization sets median == 1.0 while preserving exact 10x ratio
        let mut scored: Vec<ScoredTranscript> = cands
            .into_iter()
            .enumerate()
            .map(|(i, c)| ScoredTranscript {
                candidate: c,
                raw_logit: 2.0,
                adj_logit: 2.0,
                conf: 0.9,
                passed_cutoff: true,
                gene_id: "CONF.G1".into(),
                transcript_id: format!("CONF.G1.{}", i + 1),
            })
            .collect();

        // Add a third moderate-stability isoform so median is cleanly defined
        let mut mid_c = scored[1].clone();
        mid_c.transcript_id = "CONF.G1.3".into();
        mid_c
            .candidate
            .kinetics
            .as_mut()
            .unwrap()
            .relative_half_life = 6.0;
        mid_c
            .candidate
            .kinetics
            .as_mut()
            .unwrap()
            .per_sample_half_life = vec![6.0];
        scored.push(mid_c);

        normalize_cohort_half_lives(&mut scored);

        let mut hls: Vec<f32> = scored
            .iter()
            .map(|s| s.candidate.kinetics.as_ref().unwrap().relative_half_life)
            .collect();
        let med = median_f32(&mut hls);
        assert!(
            (med - 1.0).abs() < 1e-5,
            "expected normalized cohort median == 1.0, got {med}"
        );
        let norm_ratio = scored[0]
            .candidate
            .kinetics
            .as_ref()
            .unwrap()
            .relative_half_life
            / scored[1]
                .candidate
                .kinetics
                .as_ref()
                .unwrap()
                .relative_half_life;
        assert!(
            (norm_ratio - 10.0).abs() < 0.25,
            "normalization must preserve 10x stability ratio, got {norm_ratio}"
        );
    }

    #[test]
    fn shared_span_collinear_nmd_isoform_preserves_10x_ratio_and_order_invariance() {
        // Two isoforms sharing exact same [TSS, TES] = [1000, 4000) (e.g. constitutive vs NMD poison exon):
        // Stable isoform w=100, NMD unstable isoform w=10 -> collinear class splits s equally => h_stable/h_nmd = 10x!
        let exons = vec![
            ExonNode {
                id: 0,
                start: 1_000,
                end: 1_300,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.9,
                p_tes: 0.05,
                cov_per_sample: vec![110.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5],
            },
            ExonNode {
                id: 1,
                start: 2_200,
                end: 2_400,
                is_tss_candidate: false,
                is_tes_candidate: false,
                p_tss: 0.05,
                p_tes: 0.05,
                cov_per_sample: vec![10.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5],
            },
            ExonNode {
                id: 2,
                start: 3_600,
                end: 4_000,
                is_tss_candidate: false,
                is_tes_candidate: true,
                p_tss: 0.05,
                p_tes: 0.9,
                cov_per_sample: vec![110.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5],
            },
        ];
        let edges = vec![
            GraphEdge {
                id: 0,
                from: 0,
                to: 2,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![100.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 100.0,
                junc_phasing_ratio: 1.0,
            },
            GraphEdge {
                id: 1,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![10.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 10.0,
                junc_phasing_ratio: 1.0,
            },
            GraphEdge {
                id: 2,
                from: 1,
                to: 2,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![10.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 10.0,
                junc_phasing_ratio: 1.0,
            },
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 1_000,
            end: 4_000,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            has_nascent_locus: true,
            nascent_rate_locus: 4.0,
            nascent_intron_rate_per_edge: vec![vec![4.0], vec![4.0], vec![4.0]],
            nascent_tss_pause_per_node: vec![8.0, 4.0, 4.0],
            nascent_ttz_drop_per_node: vec![0.0, 0.0, 0.9],
            ..Default::default()
        };
        let calib = make_calib_1x1(1.0, 1.0, 0.5);

        let stable = CandidateTranscript {
            chrom_id: 0,
            start: 1_000,
            end: 4_000,
            strand: Strand::Plus,
            exons: vec![(1_000, 1_300), (3_600, 4_000)],
            introns: vec![(1_300, 3_600)],
            weights_per_sample: vec![100.0],
            present_prob_per_sample: vec![0.99],
            samples_active: 1,
            cov_mean: 100.0,
            nascent_matched: true,
            ..Default::default()
        };
        let nmd = CandidateTranscript {
            chrom_id: 0,
            start: 1_000,
            end: 4_000,
            strand: Strand::Plus,
            exons: vec![(1_000, 1_300), (2_200, 2_400), (3_600, 4_000)],
            introns: vec![(1_300, 2_200), (2_400, 3_600)],
            weights_per_sample: vec![10.0],
            present_prob_per_sample: vec![0.95],
            samples_active: 1,
            cov_mean: 10.0,
            nascent_matched: true,
            ..Default::default()
        };

        let mut fwd = vec![stable.clone(), nmd.clone()];
        let mut rev = vec![nmd, stable];
        solve_locus_kinetics(&graph, &calib, &mut fwd);
        solve_locus_kinetics(&graph, &calib, &mut rev);

        // Exact order invariance!
        assert_eq!(fwd[0].kinetics, rev[1].kinetics);
        assert_eq!(fwd[1].kinetics, rev[0].kinetics);

        let ks = fwd[0].kinetics.as_ref().unwrap();
        let kn = fwd[1].kinetics.as_ref().unwrap();
        assert!((ks.synthesis_rate - kn.synthesis_rate).abs() < 1e-6);
        let ratio = ks.relative_half_life / kn.relative_half_life;
        assert!(
            (ratio - 10.0).abs() < 1e-4,
            "expected exact 10.0x ratio for shared-span stable vs NMD, got {ratio}"
        );
    }

    #[test]
    fn cotx_splicing_eff_distinguishes_rapid_splicing_from_intron_retention() {
        let exons = vec![
            ExonNode {
                id: 0,
                start: 1_000,
                end: 1_200,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.9,
                p_tes: 0.05,
                cov_per_sample: vec![50.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5], // clean fast splicing on intron 0
            },
            ExonNode {
                id: 1,
                start: 2_000,
                end: 2_200,
                is_tss_candidate: false,
                is_tes_candidate: false,
                p_tss: 0.05,
                p_tes: 0.05,
                cov_per_sample: vec![50.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.5],
            },
            ExonNode {
                id: 2,
                start: 3_000,
                end: 3_200,
                is_tss_candidate: false,
                is_tes_candidate: true,
                p_tss: 0.05,
                p_tes: 0.9,
                cov_per_sample: vec![50.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![30.0], // heavy retention on intron 1
            },
        ];
        let edges = vec![
            GraphEdge {
                id: 0,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![50.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 50.0,
                junc_phasing_ratio: 1.0,
            },
            GraphEdge {
                id: 1,
                from: 1,
                to: 2,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![15.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 15.0,
                junc_phasing_ratio: 1.0,
            },
            GraphEdge {
                id: 2,
                from: 1,
                to: 2,
                kind: EdgeKind::RetainedIntron,
                cov_per_sample: vec![35.0],
                eff_len: 800.0,
                overhang_entropy: 0.0,
                junc_canonical_logodds: 0.0,
                junc_active_sample_frac: 0.0,
                junc_support: 0.0,
                junc_phasing_ratio: 0.0,
            },
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 1_000,
            end: 3_200,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            has_nascent_locus: true,
            nascent_intron_rate_per_edge: vec![vec![2.0], vec![2.0], vec![2.0]],
            nascent_tss_pause_per_node: vec![6.0, 2.0, 2.0],
            nascent_ttz_drop_per_node: vec![0.0, 0.0, 0.9],
            ..Default::default()
        };
        let calib = make_calib_1x1(1.0, 1.0, 1.0);

        let mut fast_tx = vec![CandidateTranscript {
            chrom_id: 0,
            start: 1_000,
            end: 2_200,
            strand: Strand::Plus,
            exons: vec![(1_000, 1_200), (2_000, 2_200)],
            introns: vec![(1_200, 2_000)],
            weights_per_sample: vec![50.0],
            present_prob_per_sample: vec![0.99],
            samples_active: 1,
            nascent_matched: true,
            ..Default::default()
        }];
        let mut slow_tx = vec![CandidateTranscript {
            chrom_id: 0,
            start: 2_000,
            end: 3_200,
            strand: Strand::Plus,
            exons: vec![(2_000, 2_200), (3_000, 3_200)],
            introns: vec![(2_200, 3_000)],
            weights_per_sample: vec![15.0],
            present_prob_per_sample: vec![0.95],
            samples_active: 1,
            nascent_matched: true,
            ..Default::default()
        }];

        solve_locus_kinetics(&graph, &calib, &mut fast_tx);
        solve_locus_kinetics(&graph, &calib, &mut slow_tx);

        let eff_fast = fast_tx[0].kinetics.as_ref().unwrap().cotx_splicing_eff;
        let eff_slow = slow_tx[0].kinetics.as_ref().unwrap().cotx_splicing_eff;
        assert!(
            (0.0..=1.0).contains(&eff_fast) && (0.0..=1.0).contains(&eff_slow),
            "cotx_splicing_eff must lie in [0, 1]: fast={eff_fast}, slow={eff_slow}"
        );
        assert!(
            eff_fast > 0.85 && eff_slow < 0.30,
            "expected rapid co-tx splicing ({eff_fast}) >> retained intron ({eff_slow})"
        );
    }

    #[test]
    fn post_cutoff_refit_reclaims_decoy_mass_applies_leff_and_sums_tpm_to_1e6() {
        let mut calib = CohortCalibration::default();
        for s in 0..2 {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{s}"),
                insert_median: 200.0,
                is_paired_end: true,
                mapped_bp: 1_000_000.0,
                ..Default::default()
            });
        }

        // Locus 1 (chr0, +):
        //   Surviving tx1 (len=1000 -> L_eff=801): orig weight [20, 10]
        //   Rejected decoy (exact same exons): stole weight [10, 5] -> refit must restore [30, 15]!
        // Locus 2 (chr1, +):
        //   Surviving short tx2 (len=400 -> L_eff=201): weight [30, 0]
        //   Notice tx1 and tx2 have equal refitted coverage (30x) in sample 0,
        //   so L/L_eff ratio makes tx2's effective rate = 30 * (400/201) = 59.70 vs tx1 = 30 * (1000/801) = 37.45!
        let mut scored = vec![
            ScoredTranscript {
                candidate: CandidateTranscript {
                    chrom_id: 0,
                    start: 1_000,
                    end: 2_500,
                    strand: Strand::Plus,
                    exons: vec![(1_000, 1_500), (2_000, 2_500)],
                    introns: vec![(1_500, 2_000)],
                    weights_per_sample: vec![20.0, 10.0],
                    present_prob_per_sample: vec![0.99, 0.99],
                    samples_active: 2,
                    ..Default::default()
                },
                raw_logit: 3.0,
                adj_logit: 3.0,
                conf: 0.95,
                passed_cutoff: true,
                gene_id: "CONF.G1".into(),
                transcript_id: "CONF.G1.1".into(),
            },
            ScoredTranscript {
                candidate: CandidateTranscript {
                    chrom_id: 0,
                    start: 1_000,
                    end: 2_500,
                    strand: Strand::Plus,
                    exons: vec![(1_000, 1_500), (2_000, 2_500)],
                    introns: vec![(1_500, 2_000)],
                    weights_per_sample: vec![10.0, 5.0],
                    present_prob_per_sample: vec![0.2, 0.2],
                    samples_active: 0,
                    ..Default::default()
                },
                raw_logit: -2.0,
                adj_logit: -2.0,
                conf: 0.12,
                passed_cutoff: false,
                gene_id: "CONF.G3".into(),
                transcript_id: "CONF.G3.1".into(),
            },
            ScoredTranscript {
                candidate: CandidateTranscript {
                    chrom_id: 1,
                    start: 5_000,
                    end: 5_400,
                    strand: Strand::Plus,
                    exons: vec![(5_000, 5_400)],
                    introns: vec![],
                    weights_per_sample: vec![30.0, 0.0],
                    present_prob_per_sample: vec![0.99, 0.0],
                    samples_active: 1,
                    ..Default::default()
                },
                raw_logit: 2.5,
                adj_logit: 2.5,
                conf: 0.92,
                passed_cutoff: true,
                gene_id: "CONF.G2".into(),
                transcript_id: "CONF.G2.1".into(),
            },
        ];

        refit_post_cutoff_quantification(&mut scored, &calib);

        // Decoy stolen coverage [10, 5] must be completely reclaimed onto surviving tx1 -> [30, 15]!
        assert!(
            (scored[0].candidate.weights_per_sample[0] - 30.0).abs() < 1e-3,
            "expected reclaimed w0=30.0, got {}",
            scored[0].candidate.weights_per_sample[0]
        );
        assert!(
            (scored[0].candidate.weights_per_sample[1] - 15.0).abs() < 1e-3,
            "expected reclaimed w1=15.0, got {}",
            scored[0].candidate.weights_per_sample[1]
        );

        // Rejected decoy TPM must be zeroed
        assert_eq!(scored[1].candidate.tpm_per_sample, vec![0.0, 0.0]);
        assert_eq!(scored[1].candidate.tpm_mean, 0.0);

        // Effective length check: shorter tx2 (400 bp, L_eff=201) gets higher TPM than tx1 (1000 bp, L_eff=801)
        // at identical 30x base coverage in sample 0!
        assert!(
            scored[2].candidate.tpm_per_sample[0] > scored[0].candidate.tpm_per_sample[0],
            "expected shorter L_eff tx2 TPM ({}) > longer tx1 TPM ({}) at equal coverage",
            scored[2].candidate.tpm_per_sample[0],
            scored[0].candidate.tpm_per_sample[0]
        );

        // Exact TPM sum == 1_000_000.0 per active sample across passed_cutoff transcripts!
        for s in 0..2 {
            let sum_s: f64 = scored
                .iter()
                .filter(|st| st.passed_cutoff)
                .map(|st| st.candidate.tpm_per_sample[s] as f64)
                .sum();
            assert!(
                (sum_s - 1_000_000.0).abs() < 1.0,
                "sample {s} TPM sum must equal 1e6, got {sum_s}"
            );
        }
    }

    #[test]
    fn property_effective_length_monotonic_and_refit_permutation_invariant() {
        for insert_med in [50.0_f32, 150.0, 200.0, 350.0, 500.0] {
            let mut prev = 0.0_f64;
            for len in 1..=2000u32 {
                let le = effective_transcript_length(len, insert_med);
                assert!(le.is_finite() && le >= 1.0);
                assert!(
                    le + 1e-12 >= prev,
                    "effective_transcript_length must be monotonically non-decreasing: len={len}, F={insert_med}, prev={prev}, cur={le}"
                );
                if (len as f64) >= (insert_med as f64) / 0.9 + 5.0 {
                    let exact = (len as f64) - (insert_med as f64) + 1.0;
                    assert!(
                        (le - exact).abs() < 1e-9,
                        "expected exact L-F+1={exact}, got {le}"
                    );
                }
                prev = le;
            }
        }

        // Permutation invariance & exact TPM sum = 1e6 on multi-locus multi-sample cohort
        let mut calib = CohortCalibration::default();
        for s in 0..3 {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{s}"),
                insert_median: 180.0 + (s as f32) * 40.0,
                is_paired_end: true,
                norm_factor: 10.0 * ((s + 1) as f32),
                ..Default::default()
            });
        }

        let make_tx =
            |id: &str, chrom_id: usize, start: u32, end: u32, w: [f32; 3], passed: bool| {
                ScoredTranscript {
                    candidate: CandidateTranscript {
                        chrom_id,
                        start,
                        end,
                        strand: Strand::Plus,
                        exons: vec![(start, start + 300), (end - 400, end)],
                        introns: vec![(start + 300, end - 400)],
                        weights_per_sample: w.to_vec(),
                        present_prob_per_sample: w
                            .iter()
                            .map(|&v| if v > 0.0 { 0.95 } else { 0.0 })
                            .collect(),
                        samples_active: w.iter().filter(|&&v| v > 0.0).count(),
                        ..Default::default()
                    },
                    raw_logit: if passed { 2.0 } else { -2.0 },
                    adj_logit: if passed { 2.0 } else { -2.0 },
                    conf: if passed { 0.9 } else { 0.1 },
                    passed_cutoff: passed,
                    gene_id: format!("G_{id}"),
                    transcript_id: id.into(),
                }
            };

        let base = vec![
            make_tx("A", 0, 1000, 2500, [15.0, 0.0, 25.0], true),
            make_tx("A_decoy", 0, 1000, 2500, [5.0, 0.0, 10.0], false),
            make_tx("B", 0, 1200, 2800, [8.0, 40.0, 5.0], true),
            make_tx("C", 1, 5000, 6200, [30.0, 20.0, 0.0], true),
        ];

        let mut fwd = base.clone();
        let mut rev: Vec<ScoredTranscript> = base.into_iter().rev().collect();
        refit_post_cutoff_quantification(&mut fwd, &calib);
        refit_post_cutoff_quantification(&mut rev, &calib);

        for a in &fwd {
            let b = rev
                .iter()
                .find(|x| x.transcript_id == a.transcript_id)
                .unwrap();
            assert_eq!(
                a.candidate.weights_per_sample,
                b.candidate.weights_per_sample
            );
            assert_eq!(a.candidate.tpm_per_sample, b.candidate.tpm_per_sample);
            assert_eq!(a.candidate.tpm_mean, b.candidate.tpm_mean);
        }
        for s in 0..3 {
            let sum_s: f64 = fwd
                .iter()
                .filter(|st| st.passed_cutoff)
                .map(|st| st.candidate.tpm_per_sample[s] as f64)
                .sum();
            assert!(
                (sum_s - 1_000_000.0).abs() < 1.0,
                "sample {s} TPM sum must equal 1e6, got {sum_s}"
            );
        }
    }

    #[test]
    fn end_to_end_minus_strand_kinetics_refit_normalization_and_tsv_determinism() {
        use crate::output::write_kinetics_tsv;
        use crate::score::populate_locus_path_features;
        use crate::types::ChromRegistry;
        use tempfile::TempDir;

        // Minus-strand 2-isoform locus (alt downstream TSS on Minus = higher coordinate):
        //   Exon 0 [1000, 1400) (shared TES=1000, TTZ drop=0.95)
        //   Intron 0 (1400, 3000)
        //   Exon 1 [3000, 3400) (alt internal TSS=3400 for Isoform B, pause=4.0)
        //   Intron 1 (3400, 5000)
        //   Exon 2 [5000, 5400) (canonical distal TSS=5400 for Isoform A, pause=12.0)
        let exons = vec![
            ExonNode {
                id: 0,
                start: 1_000,
                end: 1_400,
                is_tss_candidate: false,
                is_tes_candidate: true,
                p_tss: 0.05,
                p_tes: 0.9,
                cov_per_sample: vec![55.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.4],
            },
            ExonNode {
                id: 1,
                start: 3_000,
                end: 3_400,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.85,
                p_tes: 0.05,
                cov_per_sample: vec![55.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.4],
            },
            ExonNode {
                id: 2,
                start: 5_000,
                end: 5_400,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.95,
                p_tes: 0.05,
                cov_per_sample: vec![50.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.4],
            },
        ];
        let edges = vec![
            GraphEdge {
                id: 0,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![55.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 55.0,
                junc_phasing_ratio: 1.0,
            },
            GraphEdge {
                id: 1,
                from: 1,
                to: 2,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![50.0],
                eff_len: 1.0,
                overhang_entropy: 0.9,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 50.0,
                junc_phasing_ratio: 1.0,
            },
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 1_000,
            end: 5_400,
            strand: Strand::Minus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            has_nascent_locus: true,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 3.0,
            pause_index_locus: 4.0,
            ttz_end_locus: Some(700),
            tss_pause_dist_locus: 35.0,
            // Intron 0 (1400..3000) covered by A + B = 4.0; Intron 1 (3400..5000) covered by A only = 2.0
            nascent_intron_rate_per_edge: vec![vec![4.0], vec![2.0]],
            nascent_tss_pause_per_node: vec![2.0, 4.0, 12.0],
            nascent_ttz_drop_per_node: vec![0.95, 0.05, 0.05],
            ..Default::default()
        };
        let calib = make_calib_1x1(1.0, 1.0, 0.5);

        let mut cands = vec![
            CandidateTranscript {
                chrom_id: 0,
                start: 1_000,
                end: 5_400,
                strand: Strand::Minus,
                exons: vec![(1_000, 1_400), (3_000, 3_400), (5_000, 5_400)],
                introns: vec![(1_400, 3_000), (3_400, 5_000)],
                weights_per_sample: vec![50.0],
                present_prob_per_sample: vec![0.99],
                samples_active: 1,
                cov_mean: 50.0,
                nascent_matched: true,
                ..Default::default()
            },
            CandidateTranscript {
                chrom_id: 0,
                start: 1_000,
                end: 3_400,
                strand: Strand::Minus,
                exons: vec![(1_000, 1_400), (3_000, 3_400)],
                introns: vec![(1_400, 3_000)],
                weights_per_sample: vec![5.0],
                present_prob_per_sample: vec![0.95],
                samples_active: 1,
                cov_mean: 5.0,
                nascent_matched: true,
                ..Default::default()
            },
        ];

        solve_locus_kinetics(&graph, &calib, &mut cands);
        populate_locus_path_features(&graph, &mut cands, &calib, None);

        let mut scored: Vec<ScoredTranscript> = cands
            .into_iter()
            .enumerate()
            .map(|(i, c)| ScoredTranscript {
                candidate: c,
                raw_logit: 2.0,
                adj_logit: 2.0,
                conf: 0.9,
                passed_cutoff: true,
                gene_id: "CONF.G1".into(),
                transcript_id: format!("CONF.G1.{}", i + 1),
            })
            .collect();

        refit_post_cutoff_quantification(&mut scored, &calib);
        normalize_cohort_half_lives(&mut scored);

        // Check Minus-strand stability ratio = 10x (A: w=50, s=2; B: w=5, s=2)
        let hl_a = scored[0]
            .candidate
            .kinetics
            .as_ref()
            .unwrap()
            .relative_half_life;
        let hl_b = scored[1]
            .candidate
            .kinetics
            .as_ref()
            .unwrap()
            .relative_half_life;
        assert!(
            ((hl_a / hl_b) - 10.0).abs() < 0.2,
            "expected Minus-strand 10x half-life ratio, got {}",
            hl_a / hl_b
        );

        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", 50_000);
        let dir = TempDir::new().unwrap();
        let out1 = dir.path().join("run1.kinetics.tsv");
        let out2 = dir.path().join("run2.kinetics.tsv");
        write_kinetics_tsv(&out1, &scored, &reg, &["rna0".into()], &["pro0".into()]).unwrap();
        scored.reverse();
        write_kinetics_tsv(&out2, &scored, &reg, &["rna0".into()], &["pro0".into()]).unwrap();
        assert_eq!(std::fs::read(&out1).unwrap(), std::fs::read(&out2).unwrap());
    }

    #[test]
    fn refit_post_cutoff_pure_long_read_uses_molecule_proportional_tpm_and_preserves_sr() {
        use crate::types::LongReadCalibration;

        let mk_scored = |short_len: u32, long_len: u32| -> Vec<ScoredTranscript> {
            vec![
                ScoredTranscript {
                    candidate: CandidateTranscript {
                        chrom_id: 0,
                        start: 1_000,
                        end: 1_000 + short_len,
                        strand: Strand::Plus,
                        exons: vec![(1_000, 1_000 + short_len)],
                        weights_per_sample: vec![10.0],
                        present_prob_per_sample: vec![0.99],
                        samples_active: 1,
                        cov_mean: 10.0,
                        ..Default::default()
                    },
                    raw_logit: 3.0,
                    adj_logit: 3.0,
                    conf: 0.95,
                    passed_cutoff: true,
                    gene_id: "CONF.G1".into(),
                    transcript_id: "CONF.G1.1".into(),
                },
                ScoredTranscript {
                    candidate: CandidateTranscript {
                        chrom_id: 0,
                        start: 50_000,
                        end: 50_000 + long_len,
                        strand: Strand::Plus,
                        exons: vec![(50_000, 50_000 + long_len)],
                        weights_per_sample: vec![10.0],
                        present_prob_per_sample: vec![0.99],
                        samples_active: 1,
                        cov_mean: 10.0,
                        ..Default::default()
                    },
                    raw_logit: 3.0,
                    adj_logit: 3.0,
                    conf: 0.95,
                    passed_cutoff: true,
                    gene_id: "CONF.G2".into(),
                    transcript_id: "CONF.G2.1".into(),
                },
            ]
        };

        // Pure long-read CLI mode (`is_pure_long_read = true`, synthetic `rna[0]` with `insert_median = 200`):
        // Equal molecule counts (10 vs 10 reads) on 300 bp vs 3000 bp transcripts MUST yield equal 500k TPM!
        let calib_lr = CohortCalibration {
            rna: vec![RnaCalibration {
                sample_name: "lr0".into(),
                insert_median: 200.0,
                mapped_bp: 1e7,
                ..Default::default()
            }],
            long_reads: vec![LongReadCalibration {
                sample_name: "lr0".into(),
                read_count: 10_000,
                ..Default::default()
            }],
            is_pure_long_read: true,
            ..Default::default()
        };
        let mut lr_scored = mk_scored(300, 3_000);
        refit_post_cutoff_quantification(&mut lr_scored, &calib_lr);
        assert!(
            (lr_scored[0].candidate.tpm_mean - 500_000.0).abs() < 1.0
                && (lr_scored[1].candidate.tpm_mean - 500_000.0).abs() < 1.0,
            "pure --long refit must be molecule-proportional (500k/500k), got ({}, {})",
            lr_scored[0].candidate.tpm_mean,
            lr_scored[1].candidate.tpm_mean
        );

        // Also works when `calib.rna` is completely empty in pure long-read API calls
        let calib_lr_empty_rna = CohortCalibration {
            rna: Vec::new(),
            long_reads: vec![LongReadCalibration {
                sample_name: "lr0".into(),
                read_count: 10_000,
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut lr_api = mk_scored(300, 3_000);
        refit_post_cutoff_quantification(&mut lr_api, &calib_lr_empty_rna);
        assert!(
            (lr_api[0].candidate.tpm_mean - 500_000.0).abs() < 1.0
                && (lr_api[1].candidate.tpm_mean - 500_000.0).abs() < 1.0
        );

        // Short-read mode (`is_pure_long_read == false`): retains exact effective-length normalization
        // (`rate = w * L / L_eff`), so 300 bp transcript with `insert_median=200` has L_eff=101 -> higher TPM!
        let mut calib_sr = calib_lr.clone();
        calib_sr.is_pure_long_read = false;
        calib_sr.long_reads.clear();
        let mut sr_scored = mk_scored(300, 3_000);
        refit_post_cutoff_quantification(&mut sr_scored, &calib_sr);
        assert!(
            sr_scored[0].candidate.tpm_mean > 700_000.0
                && sr_scored[1].candidate.tpm_mean < 300_000.0,
            "short-read refit must preserve effective-length normalization; got ({}, {})",
            sr_scored[0].candidate.tpm_mean,
            sr_scored[1].candidate.tpm_mean
        );
    }

    #[test]
    fn pure_lr_post_refit_prunes_zero_cov_promoted_sibling_preserving_tpm_sum() {
        use crate::types::LongReadCalibration;

        let mk_tx = |start: u32,
                     end: u32,
                     introns: Vec<(u32, u32)>,
                     w: f32,
                     guide_seeded: bool,
                     rid: Option<&str>| {
            let exons = if introns.is_empty() {
                vec![(start, end)]
            } else {
                vec![(start, introns[0].0), (introns[0].1, end)]
            };
            ScoredTranscript {
                candidate: CandidateTranscript {
                    chrom_id: 0,
                    start,
                    end,
                    strand: Strand::Plus,
                    exons,
                    introns,
                    weights_per_sample: vec![w],
                    present_prob_per_sample: vec![0.99],
                    samples_active: 1,
                    cov_mean: w,
                    is_guide_seeded: guide_seeded,
                    reference_id: rid.map(String::from),
                    ref_gene_name: Some("GENE1".into()),
                    ..Default::default()
                },
                raw_logit: 4.0,
                adj_logit: 4.0,
                conf: 0.99,
                passed_cutoff: true,
                gene_id: "G1".into(),
                transcript_id: format!("T_{start}_{end}"),
            }
        };

        let calib_lr = CohortCalibration {
            long_reads: vec![LongReadCalibration {
                sample_name: "lr0".into(),
                read_count: 10_000,
                ..Default::default()
            }],
            is_pure_long_read: true,
            ..Default::default()
        };

        // Anchor (70), Primary APA guide (30), Dead promoted sibling (0.01 < 0.05) on same IC,
        // plus an annotated guide with low cov (0.01, reference_id = Some) which must NOT be dropped.
        let mut lr_scored = vec![
            mk_tx(5000, 5800, vec![(5200, 5400)], 70.0, true, Some("G_ANCHOR")),
            mk_tx(100, 1800, vec![(200, 400)], 30.0, true, Some("G_MAIN")),
            mk_tx(100, 1100, vec![(200, 400)], 0.01, true, None),
            mk_tx(100, 1400, vec![(200, 400)], 0.01, true, Some("G_ANNOT_LOW")),
        ];
        refit_post_cutoff_quantification(&mut lr_scored, &calib_lr);
        assert!(lr_scored[0].passed_cutoff);
        assert!(lr_scored[1].passed_cutoff);
        assert!(
            !lr_scored[2].passed_cutoff
                && lr_scored[2].candidate.cov_mean == 0.0
                && lr_scored[2].candidate.tpm_mean == 0.0,
            "dead (<0.05 cov) promoted ref_id=None sibling must be pruned before TPM norm"
        );
        assert!(
            lr_scored[3].passed_cutoff,
            "annotated reference_id=Some guide must never be dropped by promoted-sibling prune"
        );
        let sum_tpm: f32 = lr_scored
            .iter()
            .filter(|st| st.passed_cutoff)
            .map(|st| st.candidate.tpm_mean)
            .sum();
        assert!(
            (sum_tpm - 1_000_000.0).abs() < 1.0,
            "surviving TPM must sum cleanly to 1e6 after dead-sibling prune, got {sum_tpm}"
        );

        // Short-read / hybrid (`is_pure_long_read == false`) stays 100% invariant!
        let mut calib_sr = CohortCalibration::default();
        calib_sr.rna.push(RnaCalibration::default());
        let mut sr_scored = vec![
            mk_tx(100, 1800, vec![(200, 400)], 30.0, true, Some("G_MAIN")),
            mk_tx(100, 1100, vec![(200, 400)], 0.01, true, None),
        ];
        refit_post_cutoff_quantification(&mut sr_scored, &calib_sr);
        assert!(
            sr_scored[1].passed_cutoff,
            "short-read/hybrid must remain 100% invariant"
        );
    }
}
