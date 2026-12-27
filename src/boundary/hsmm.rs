//! Nascent Viterbi / duration-aware Semi-Markov (HSMM) TU decoder and TU classifier.

use crate::boundary::features::sum_10bp_bins_in_range;
use crate::boundary::split::{partition_and_split_loci, PartitionedLocus};
use crate::nn::sigmoid;
use crate::types::{
    BoundaryOutput, BoundaryStrandPreds, CohortCalibration, NascentResolution, NascentState,
    NascentTu, Strand, TileGroup, TuClass, COARSE_BIN_SIZE,
};
use std::collections::HashMap;

pub(crate) const MIN_TU_BINS: usize = 25; // 250 bp default minimum
pub(crate) const MIN_STRONG_TU_BINS: usize = 15; // 150 bp if strong signal
pub(crate) const MIN_PRE_COALESCE_CONF: f32 = 0.50; // pre-coalescing floor so weak body chunks can still stitch
pub(crate) const MIN_EMIT_TU_CONF: f32 = 0.815; // post-coalescing emission confidence gate
pub(crate) const MAX_GAP_MERGE_BINS: usize = 20; // 200 bp gap merge
pub(crate) const SOFT_GAP_MERGE_BINS: usize = 15; // 150 bp gap merge unless p_ttz >= 0.40
pub(crate) const ALWAYS_GAP_MERGE_BINS: usize = 5; // 50 bp always merge
pub(crate) const PAUSE_DUR_SOFT_MAX_BINS: usize = 25; // 250 bp pause peak soft limit
const DIVERGENT_DIST_BP: u32 = 1000;
const DIVERGENT_PROMPT_DIST_BP: u32 = 2000;
const DIVERGENT_OVERLAP_TOL_BP: u32 = 200;
const LONG_GENE_BODY_MIN_BP: u32 = 3000;

/// Mature gene reference used to classify nascent TUs (`DivergentPrompt`, `AntisenseTu`, etc.)
/// and populate `paired_gene_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatureGeneRef {
    pub gene_id: Option<String>,
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
    /// 0-based TSS boundary (`start` on `Plus`, `end` on `Minus`).
    pub tss: u32,
}

/// Decodes 4-class `state_probs_coarse` + `p_tss` / `p_ttz` into strand-specific `NascentTu`
/// intervals, inferring mature gene references from RNA loci in `tg` when `N >= 1`.
pub fn decode_nascent_tus(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
) -> Vec<NascentTu> {
    if calib.num_nascent() == 0 {
        return Vec::new();
    }
    if calib.num_rna() == 0 {
        return decode_nascent_tus_with_mature(tg, calib, boundary, &[]);
    }
    let loci = partition_and_split_loci(tg, calib, boundary);
    decode_nascent_tus_with_loci(tg, calib, boundary, &loci)
}

/// Decodes nascent TUs reusing pre-partitioned `loci` from `partition_and_split_loci_mut`
/// so locus partitioning is never duplicated.
pub fn decode_nascent_tus_with_loci(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
    loci: &[PartitionedLocus],
) -> Vec<NascentTu> {
    if calib.num_nascent() == 0 {
        return Vec::new();
    }
    let mature_refs = derive_mature_refs_from_loci(loci, calib.num_rna() > 0, boundary);
    decode_nascent_tus_with_mature(tg, calib, boundary, &mature_refs)
}

/// Decodes nascent TUs via the coupled two-strand 5-state NDR-aware HSMM and classifies
/// them against an explicit list of mature genes / TSSs.
pub fn decode_nascent_tus_with_mature(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
    mature_genes: &[MatureGeneRef],
) -> Vec<NascentTu> {
    crate::boundary::hsmm_joint::decode_joint_two_strand_hsmm(tg, calib, boundary, mature_genes)
}

/// Independent single-strand 4-state HSMM decoder (with B8a gap-coalescing & ±50 bp TSS pooling),
/// retained for direct comparison tests against `decode_joint_two_strand_hsmm`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn decode_single_strand_nascent_tus(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
    mature_genes: &[MatureGeneRef],
) -> Vec<NascentTu> {
    if calib.num_nascent() == 0 {
        return Vec::new();
    }

    let mut tus: Vec<NascentTu> = Vec::new();
    let mut is_unstable_flags: Vec<bool> = Vec::new();

    if let Some(ref preds) = boundary.plus {
        let decoded = decode_strand_tus(tg, preds, boundary.minus.as_ref(), calib, mature_genes);
        for (tu, is_unstable) in decoded {
            tus.push(tu);
            is_unstable_flags.push(is_unstable);
        }
    }
    if let Some(ref preds) = boundary.minus {
        let decoded = decode_strand_tus(tg, preds, boundary.plus.as_ref(), calib, mature_genes);
        for (tu, is_unstable) in decoded {
            tus.push(tu);
            is_unstable_flags.push(is_unstable);
        }
    }

    if tus.is_empty() {
        return tus;
    }

    classify_tus(
        &mut tus,
        &is_unstable_flags,
        mature_genes,
        calib.num_rna() > 0,
    );

    // Deterministic sort
    let mut order: Vec<usize> = (0..tus.len()).collect();
    order.sort_by(|&a, &b| {
        tus[a]
            .chrom_id
            .cmp(&tus[b].chrom_id)
            .then_with(|| tus[a].start.cmp(&tus[b].start))
            .then_with(|| tus[a].end.cmp(&tus[b].end))
            .then_with(|| tus[a].strand.cmp(&tus[b].strand))
    });
    order.into_iter().map(|i| tus[i].clone()).collect()
}

fn derive_mature_refs_from_loci(
    loci: &[PartitionedLocus],
    has_rna: bool,
    boundary: &BoundaryOutput,
) -> Vec<MatureGeneRef> {
    if !has_rna {
        return Vec::new();
    }
    let mut refs = Vec::with_capacity(loci.len());
    for loc in loci {
        if loc.strand != Strand::Plus && loc.strand != Strand::Minus {
            continue;
        }
        let preds = match loc.strand {
            Strand::Plus => boundary.plus.as_ref(),
            Strand::Minus => boundary.minus.as_ref(),
            Strand::Unstranded => None,
        };
        let tss = infer_locus_tss(loc.start, loc.end, loc.strand, preds);
        let placeholder_id = format!(
            "MATURE_{}_{}_{}",
            loc.chrom_id,
            tss,
            loc.strand.to_gtf_char()
        );
        refs.push(MatureGeneRef {
            gene_id: Some(placeholder_id),
            chrom_id: loc.chrom_id,
            start: loc.start,
            end: loc.end,
            strand: loc.strand,
            tss,
        });
    }
    refs
}

fn infer_locus_tss(
    loc_start: u32,
    loc_end: u32,
    strand: Strand,
    preds_opt: Option<&BoundaryStrandPreds>,
) -> u32 {
    let default_tss = match strand {
        Strand::Minus => loc_end,
        Strand::Plus | Strand::Unstranded => loc_start,
    };
    let Some(preds) = preds_opt else {
        return default_tss;
    };
    // Prefer refined_tss >= 0.5 near the 5' edge of the locus, else default 5' boundary
    match strand {
        Strand::Plus => {
            let search_end = loc_start.saturating_add(500).min(loc_end);
            preds
                .refined_tss
                .iter()
                .filter(|&&(p, pr)| pr >= 0.5 && p >= loc_start && p <= search_end)
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|&(p, _)| p)
                .unwrap_or(default_tss)
        }
        Strand::Minus => {
            let search_start = loc_end.saturating_sub(500).max(loc_start);
            preds
                .refined_tss
                .iter()
                .filter(|&&(p, pr)| pr >= 0.5 && p >= search_start && p <= loc_end)
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
                .map(|&(p, _)| p.saturating_add(1).min(loc_end))
                .unwrap_or(default_tss)
        }
        Strand::Unstranded => default_tss,
    }
}

pub(crate) struct StrandNormSignals {
    pub(crate) mean: Vec<f32>,
    pub(crate) per_track: Vec<Vec<f32>>,
}

/// Builds per-track and cohort-normalized 10-bp nascent signal arrays for `preds`,
/// respecting `SampleAffinityMatrix` matched tracks when present without dropping
/// nascent-only cohorts or inflating single-track noise.
pub(crate) fn build_strand_norm_signals(
    preds: &BoundaryStrandPreds,
    nasc_tracks_10bp: &[Vec<(u32, f32)>],
    calib: &CohortCalibration,
) -> StrandNormSignals {
    let n_bins = preds.state_probs_coarse.len();
    let m_nasc = calib.num_nascent();
    let bin_size = preds.bin_size.max(1);
    let mut per_track = vec![vec![0.0_f32; n_bins]; m_nasc];
    let mut mean_all = vec![0.0_f32; n_bins];
    let mut valid_tracks = 0usize;

    let any_affinity_matched = calib.num_rna() > 0
        && calib
            .affinity
            .matched
            .iter()
            .any(|row| row.iter().any(|&ok| ok));
    let mut matched_track_flags = vec![false; m_nasc];
    let mut n_matched_tracks = 0usize;
    if any_affinity_matched {
        for (m, slot) in matched_track_flags.iter_mut().enumerate().take(m_nasc) {
            if (0..calib.num_rna()).any(|s| calib.affinity.is_matched(s, m)) {
                *slot = true;
                n_matched_tracks += 1;
            }
        }
    }
    let mut mean_matched = if n_matched_tracks > 0 {
        vec![0.0_f32; n_bins]
    } else {
        Vec::new()
    };

    for m in 0..m_nasc {
        let raw_norm = calib.nascent[m].active_uq_norm;
        if !raw_norm.is_finite() || raw_norm <= 0.0 {
            continue;
        }
        valid_tracks += 1;
        let norm_m = raw_norm.max(1e-3);
        let bins = &nasc_tracks_10bp[m];
        let idx = bins.partition_point(|&(b, _)| b < preds.start);
        for &(b, v) in &bins[idx..] {
            if b >= preds.end {
                break;
            }
            if !v.is_finite() || v <= 0.0 {
                continue;
            }
            let bi = ((b - preds.start) / bin_size) as usize;
            if bi < n_bins {
                let nv = v / norm_m;
                per_track[m][bi] += nv;
                mean_all[bi] += nv;
                if matched_track_flags[m] {
                    mean_matched[bi] += nv;
                }
            }
        }
    }

    let denom_all = (valid_tracks.max(1)) as f32;
    for slot in &mut mean_all {
        *slot /= denom_all;
    }
    if n_matched_tracks > 0 {
        let denom_m = n_matched_tracks as f32;
        for (a, &mm) in mean_all.iter_mut().zip(mean_matched.iter()) {
            *a = (*a).max(mm / denom_m);
        }
    }

    StrandNormSignals {
        mean: mean_all,
        per_track,
    }
}

/// Peak `p_tss_coarse` within 100 bp inside the 5' end of segment `[bs, be)`.
#[inline]
pub(crate) fn seg_tss_peak_window(preds: &BoundaryStrandPreds, bs: usize, be: usize) -> f32 {
    let bin_size = preds.bin_size.max(1);
    let tss_win_bins = (100 / bin_size).max(1) as usize;
    let tss_slice = match preds.strand {
        Strand::Minus => &preds.p_tss_coarse[be.saturating_sub(tss_win_bins).max(bs)..be],
        Strand::Plus | Strand::Unstranded => &preds.p_tss_coarse[bs..(bs + tss_win_bins).min(be)],
    };
    tss_slice.iter().copied().fold(0.0_f32, f32::max)
}

/// Window-pooled `p_tss_coarse` within `±50 bp` centered on the 5' boundary of `[bs, be)`
/// so a 10–50 bp PRO-seq TSS offset never pushes valid TUs below `MIN_EMIT_TU_CONF` (B8a).
#[inline]
pub(crate) fn seg_tss_peak_pm50(preds: &BoundaryStrandPreds, bs: usize, be: usize) -> f32 {
    let n = preds.p_tss_coarse.len();
    if n == 0 || be <= bs {
        return 0.0;
    }
    let bin_size = preds.bin_size.max(1);
    let half_win = (50 / bin_size).max(1) as usize;
    let anchor = match preds.strand {
        Strand::Minus => be.saturating_sub(1).min(n - 1),
        Strand::Plus | Strand::Unstranded => bs.min(n - 1),
    };
    let lo = anchor.saturating_sub(half_win);
    let hi = (anchor + half_win + 1).min(n);
    preds.p_tss_coarse[lo..hi]
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
}

fn has_opp_tss_peak(
    opp_preds: &BoundaryStrandPreds,
    span_start: u32,
    span_end: u32,
    thresh: f32,
) -> bool {
    if span_end <= opp_preds.start || span_start >= opp_preds.end {
        return false;
    }
    let bin_size = opp_preds.bin_size.max(1);
    let n = opp_preds.p_tss_coarse.len();
    let lo = (span_start.saturating_sub(opp_preds.start) / bin_size) as usize;
    let hi = ((span_end.saturating_sub(opp_preds.start)).div_ceil(bin_size) as usize).min(n);
    lo < hi && opp_preds.p_tss_coarse[lo..hi].iter().any(|&p| p >= thresh)
}

fn decode_strand_tus(
    tg: &TileGroup,
    preds: &BoundaryStrandPreds,
    opp_preds: Option<&BoundaryStrandPreds>,
    calib: &CohortCalibration,
    mature_genes: &[MatureGeneRef],
) -> Vec<(NascentTu, bool)> {
    let n_bins = preds.state_probs_coarse.len();
    let m_nasc = calib.num_nascent();
    if n_bins == 0 || m_nasc == 0 {
        return Vec::new();
    }

    let bin_size = preds.bin_size.max(1);
    let mut nasc_tracks_10bp = Vec::with_capacity(m_nasc);
    for m in 0..m_nasc {
        nasc_tracks_10bp.push(tg.nascent_active_10bp(m, preds.strand, calib));
    }

    let norm_sigs = build_strand_norm_signals(preds, &nasc_tracks_10bp, calib);
    let mean_norm_sig = &norm_sigs.mean;

    // Viterbi / duration-aware Semi-Markov decoding in 5' -> 3' transcript order
    let states_genomic = viterbi_hsmm_decode(preds, mean_norm_sig);

    // Extract contiguous non-Background segments. Only split across a contiguous
    // UnstableDivergentTu <-> Pause/Elongating switch when a distinct TSS peak marks
    // a new transcription start site; otherwise keep PROMPT/eRNA pause+body intact.
    let mut segs: Vec<(usize, usize, bool)> = Vec::new(); // (bin_start, bin_end_excl, is_unstable)
    let tss_switch_half = (30 / bin_size).max(1) as usize;
    let has_tss_at_switch = |pos: usize| -> bool {
        let lo = pos.saturating_sub(tss_switch_half);
        let hi = (pos + tss_switch_half + 1).min(n_bins);
        preds.p_tss_coarse[lo..hi].iter().any(|&p| p >= 0.45)
    };
    let mut i = 0usize;
    while i < n_bins {
        if states_genomic[i] == NascentState::Background as u8 {
            i += 1;
            continue;
        }
        let s = i;
        let mut n_unstable = 0usize;
        let mut n_stable = 0usize;
        let mut prev_is_u = states_genomic[i] == NascentState::UnstableDivergentTu as u8;
        while i < n_bins && states_genomic[i] != NascentState::Background as u8 {
            let cur_is_u = states_genomic[i] == NascentState::UnstableDivergentTu as u8;
            if i > s && cur_is_u != prev_is_u && has_tss_at_switch(i) {
                break;
            }
            if cur_is_u {
                n_unstable += 1;
            } else {
                n_stable += 1;
            }
            prev_is_u = cur_is_u;
            i += 1;
        }
        let is_unstable = n_unstable > n_stable;

        if let Some(last) = segs.last_mut() {
            let gap = s - last.1;
            if gap <= MAX_GAP_MERGE_BINS && last.2 == is_unstable {
                let has_gap_sig = (last.1..s).any(|g| mean_norm_sig[g] > 0.0);
                let has_ttz_in_gap = (last.1..s).any(|g| preds.p_ttz_coarse[g] >= 0.40);
                if gap <= ALWAYS_GAP_MERGE_BINS
                    || has_gap_sig
                    || (gap <= SOFT_GAP_MERGE_BINS && !has_ttz_in_gap)
                {
                    last.1 = i;
                    continue;
                }
            }
        }
        segs.push((s, i, is_unstable));
    }

    struct EmittedTu {
        tu: NascentTu,
        is_unstable: bool,
        has_active_fragment_body: bool,
        tss_peak_p: f32,
        max_sig: f32,
        bs: usize,
        be: usize,
        active_len: f64,
    }

    let mut emitted: Vec<EmittedTu> = Vec::new();
    for (bs, be, is_unstable) in segs {
        let len_bins = be - bs;
        if len_bins < MIN_STRONG_TU_BINS {
            continue;
        }
        let max_sig = mean_norm_sig[bs..be]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        if len_bins < MIN_TU_BINS && !(len_bins >= MIN_STRONG_TU_BINS && max_sig >= 1.5) {
            continue;
        }

        let tu_start = preds.start + (bs as u32) * bin_size;
        let tu_end = (preds.start + (be as u32) * bin_size).min(preds.end);
        if tu_end <= tu_start {
            continue;
        }

        let tu_bins_f = ((tu_end - tu_start) as f64 / (COARSE_BIN_SIZE as f64)).max(1.0);
        let pause_index = compute_tu_pause_index(&mean_norm_sig[bs..be], preds.strand, bin_size);
        let mean_non_bg_p = preds.state_probs_coarse[bs..be]
            .iter()
            .map(|p| (1.0 - p[0]).clamp(0.0, 1.0))
            .sum::<f32>()
            / (len_bins as f32);
        let tss_peak_win = seg_tss_peak_window(preds, bs, be);
        let tss_peak_pm50 = seg_tss_peak_pm50(preds, bs, be);
        let tss_peak_p = tss_peak_win.max(tss_peak_pm50);

        let frag_high_conf = mean_non_bg_p >= 0.75 || (mean_non_bg_p >= 0.60 && tss_peak_p >= 0.25);

        let mut per_sample_rate = Vec::with_capacity(m_nasc);
        let mut per_sample_prob = Vec::with_capacity(m_nasc);
        let mut samples_active = 0usize;
        let mut has_active_fragment_body = false;
        let mut is_body_continuation_candidate = false;

        for m in 0..m_nasc {
            let nc = &calib.nascent[m];
            let norm_m = nc.active_uq_norm.max(1e-3);
            let nf_m = nc.noise_floor.max(1e-4) as f64;
            let track_max_sig = norm_sigs.per_track[m][bs..be]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max)
                .max(max_sig);
            let track_pause_idx =
                compute_tu_pause_index(&norm_sigs.per_track[m][bs..be], preds.strand, bin_size)
                    .max(pause_index);
            let has_strong_initiation = mean_non_bg_p >= 0.70
                && tss_peak_p >= 0.30
                && track_max_sig >= 1.5
                && track_pause_idx >= 1.5;

            let eff_nf_m = match nc.resolution {
                NascentResolution::SingleNt3Prime => {
                    if has_strong_initiation {
                        nf_m.max(0.12 * (norm_m as f64))
                    } else {
                        nf_m.max(0.28 * (norm_m as f64)).max(0.05)
                    }
                }
                NascentResolution::FragmentBody => {
                    if frag_high_conf {
                        (1.5 * nf_m).max(0.21 * (norm_m as f64))
                    } else {
                        (2.0 * nf_m).max(0.26 * (norm_m as f64))
                    }
                }
            };
            let raw_sum = sum_10bp_bins_in_range(&nasc_tracks_10bp[m], tu_start, tu_end);
            let mean_raw = raw_sum / tu_bins_f;
            let rate = (mean_raw as f32) / norm_m;
            let prob = nascent_presence_prob(mean_raw, eff_nf_m, tu_bins_f);
            if prob >= 0.5 {
                samples_active += 1;
                if nc.resolution == NascentResolution::FragmentBody {
                    has_active_fragment_body = true;
                }
            } else if nc.resolution == NascentResolution::SingleNt3Prime
                && !is_unstable
                && mean_non_bg_p >= 0.75
                && mean_raw >= 3.0 * nf_m
                && mean_raw >= 0.18 * (norm_m as f64)
            {
                is_body_continuation_candidate = true;
            }
            per_sample_rate.push(rate);
            per_sample_prob.push(prob);
        }

        if samples_active == 0 && !is_body_continuation_candidate {
            continue;
        }
        if has_active_fragment_body && max_sig < 1.5 && len_bins < 35 {
            continue;
        }

        let active_rates: Vec<f32> = per_sample_rate
            .iter()
            .zip(per_sample_prob.iter())
            .filter_map(|(&r, &p)| if p >= 0.5 { Some(r) } else { None })
            .collect();
        let nascent_rate = if active_rates.is_empty() {
            per_sample_rate.iter().sum::<f32>() / (m_nasc as f32)
        } else {
            active_rates.iter().sum::<f32>() / (active_rates.len() as f32)
        };
        if nascent_rate <= 0.0 {
            continue;
        }

        let ttz_end = find_tu_ttz_end(preds, bs, be, tu_start, tu_end);

        // Combined confidence from HSMM non-background probability, pooled TSS evidence, and sample prob.
        let max_sample_prob = per_sample_prob.iter().copied().fold(0.0_f32, f32::max);
        let tss_p = if has_active_fragment_body {
            tss_peak_win
        } else {
            tss_peak_pm50
        };
        let conf = (0.5 * max_sample_prob + 0.35 * mean_non_bg_p + 0.15 * tss_p).clamp(0.0, 1.0);
        if samples_active > 0 && conf < MIN_PRE_COALESCE_CONF {
            continue;
        }

        emitted.push(EmittedTu {
            tu: NascentTu {
                chrom_id: tg.chrom_id,
                start: tu_start,
                end: tu_end,
                strand: preds.strand,
                tu_class: TuClass::NascentTu,
                nascent_rate,
                pause_index,
                ttz_end,
                conf,
                paired_gene_id: None,
                per_sample_rate,
                per_sample_prob,
                samples_active,
                ..Default::default()
            },
            is_unstable,
            has_active_fragment_body,
            tss_peak_p,
            max_sig,
            bs,
            be,
            active_len: (tu_end - tu_start) as f64,
        });
    }

    if emitted.len() >= 2 {
        let mut coalesced: Vec<EmittedTu> = Vec::with_capacity(emitted.len());
        for curr in emitted {
            let should_merge = if let Some(prev) = coalesced.last() {
                let both_frag = prev.has_active_fragment_body && curr.has_active_fragment_body;
                let max_gap_bp: u32 = if both_frag { 3_000 } else { 1_500 };
                let tandem_thresh: f32 = if both_frag { 0.65 } else { 0.55 };
                let gap_bp = curr.tu.start.saturating_sub(prev.tu.end);
                let active_direction_ok = match preds.strand {
                    Strand::Minus => curr.tu.samples_active > 0,
                    Strand::Plus | Strand::Unstranded => prev.tu.samples_active > 0,
                };
                let ttz_lo = if both_frag {
                    prev.be
                } else {
                    prev.be.saturating_sub(2)
                };
                let ttz_hi = if both_frag {
                    curr.bs
                } else {
                    (curr.bs + 2).min(n_bins)
                };
                let has_ttz_in_gap =
                    (ttz_lo..ttz_hi).any(|g| preds.p_ttz_coarse[g] >= tandem_thresh);
                let (down_tss_peak_p, down_pause_idx, down_max_sig) = match preds.strand {
                    Strand::Minus => (prev.tss_peak_p, prev.tu.pause_index, prev.max_sig),
                    Strand::Plus | Strand::Unstranded => {
                        (curr.tss_peak_p, curr.tu.pause_index, curr.max_sig)
                    }
                };
                let split_for_tandem = if both_frag {
                    has_ttz_in_gap && down_tss_peak_p >= tandem_thresh
                } else {
                    down_tss_peak_p >= 0.35
                        || (down_pause_idx >= 2.5 && down_max_sig >= 1.5)
                        || has_ttz_in_gap
                };
                let crosses_opp_mature_tss = mature_genes.iter().any(|g| {
                    g.chrom_id == tg.chrom_id
                        && g.strand == preds.strand.flip()
                        && g.tss >= prev.tu.end.saturating_sub(200)
                        && g.tss <= curr.tu.start.saturating_add(200)
                });
                let opp_tss_thresh = if both_frag { 0.55 } else { 0.45 };
                let crosses_opp_pred_tss = opp_preds.is_some_and(|op| {
                    has_opp_tss_peak(
                        op,
                        prev.tu.end.saturating_sub(200),
                        curr.tu.start.saturating_add(200),
                        opp_tss_thresh,
                    )
                });
                active_direction_ok
                    && prev.is_unstable == curr.is_unstable
                    && gap_bp <= max_gap_bp
                    && !split_for_tandem
                    && !crosses_opp_mature_tss
                    && !crosses_opp_pred_tss
            } else {
                false
            };

            if should_merge {
                let prev = coalesced.last_mut().unwrap();
                let len1 = prev.active_len.max(1.0);
                let len2 = curr.active_len.max(1.0);
                let tot_len = len1 + len2;
                prev.tu.nascent_rate = (((prev.tu.nascent_rate as f64) * len1
                    + (curr.tu.nascent_rate as f64) * len2)
                    / tot_len) as f32;
                for (pr, &cr) in prev
                    .tu
                    .per_sample_rate
                    .iter_mut()
                    .zip(curr.tu.per_sample_rate.iter())
                {
                    *pr = (((*pr as f64) * len1 + (cr as f64) * len2) / tot_len) as f32;
                }
                for (pp, &cp) in prev
                    .tu
                    .per_sample_prob
                    .iter_mut()
                    .zip(curr.tu.per_sample_prob.iter())
                {
                    *pp = pp.max(cp);
                }
                prev.tu.samples_active = prev
                    .tu
                    .per_sample_prob
                    .iter()
                    .filter(|&&p| p >= 0.5)
                    .count();
                prev.tu.conf = prev.tu.conf.max(curr.tu.conf);
                prev.tu.ttz_end = match preds.strand {
                    Strand::Minus => prev.tu.ttz_end,
                    Strand::Plus | Strand::Unstranded => curr.tu.ttz_end,
                };
                if preds.strand == Strand::Minus {
                    prev.tss_peak_p = curr.tss_peak_p;
                }
                prev.be = curr.be;
                prev.tu.end = curr.tu.end;
                prev.active_len = tot_len;
                prev.max_sig = prev.max_sig.max(curr.max_sig);
                prev.has_active_fragment_body |= curr.has_active_fragment_body;
                prev.tu.pause_index = compute_tu_pause_index(
                    &mean_norm_sig[prev.bs..prev.be],
                    preds.strand,
                    bin_size,
                );
                if prev.tu.end - prev.tu.start >= 1_000 {
                    prev.is_unstable = false;
                }
            } else {
                coalesced.push(curr);
            }
        }
        emitted = coalesced;
    }

    emitted.retain(|e| e.tu.samples_active > 0 && e.tu.conf >= MIN_EMIT_TU_CONF);

    emitted.into_iter().map(|e| (e.tu, e.is_unstable)).collect()
}

fn viterbi_hsmm_decode(preds: &BoundaryStrandPreds, mean_norm_sig: &[f32]) -> Vec<u8> {
    let n = preds.state_probs_coarse.len();
    if n == 0 {
        return Vec::new();
    }
    let is_minus = preds.strand == Strand::Minus;

    // Transition log-probs: [prev_state][curr_state]
    // 0: Background, 1: PauseInitiation, 2: ElongatingBody, 3: UnstableDivergentTu
    const BASE_TRANS: [[f32; 4]; 4] = [
        [-0.02, -2.6, -4.5, -2.6],
        [-2.0, -0.15, -0.6, -3.5],
        [-2.0, -3.5, -0.03, -4.0],
        [-1.8, -4.0, -3.0, -0.08],
    ];

    let map_idx = |t: usize| -> usize {
        if is_minus {
            n - 1 - t
        } else {
            t
        }
    };

    let emission = |b: usize, s: usize| -> f32 {
        let probs = preds.state_probs_coarse[b];
        let p_tss = preds.p_tss_coarse[b];
        let sig = mean_norm_sig[b];
        let left_sig = if b > 0 { mean_norm_sig[b - 1] } else { 0.0 };
        let right_sig = if b + 1 < n { mean_norm_sig[b + 1] } else { 0.0 };
        let has_local_sig = sig > 0.0 || left_sig > 0.0 || right_sig > 0.0;

        let mut e = probs[s].clamp(1e-4, 1.0).ln();
        if s != 0 {
            if !has_local_sig && (s == 3 || probs[0] >= 0.15) {
                e -= 3.0;
            } else if sig > 0.05 && probs[0] < 0.85 {
                e += 0.3 * sig.ln_1p().min(3.0);
            }
            if s == 1 || s == 3 {
                e += 0.8 * (p_tss - 0.5).max(0.0);
            }
        }
        e
    };

    let mut dp = vec![[f32::NEG_INFINITY; 4]; n];
    let mut back = vec![[0_u8; 4]; n];
    let mut pause_run_len = [0usize; 4];

    let b0 = map_idx(0);
    for (s, slot) in dp[0].iter_mut().enumerate() {
        let init_prior = if s == 0 { 0.0 } else { -2.0 };
        *slot = init_prior + emission(b0, s);
    }
    pause_run_len[1] = 1;

    for t in 1..n {
        let b = map_idx(t);
        let p_tss = preds.p_tss_coarse[b];
        let p_ttz = preds.p_ttz_coarse[b];
        let mut next_pause_len = [0usize; 4];

        for curr in 0..4 {
            let em = emission(b, curr);
            let mut best_score = f32::NEG_INFINITY;
            let mut best_prev = 0usize;

            for prev in 0..4 {
                let mut tr = BASE_TRANS[prev][curr];
                if prev == 0 && (curr == 1 || curr == 3) {
                    tr += 1.5 * p_tss;
                }
                if (prev == 1 || prev == 2 || prev == 3) && curr == 0 {
                    tr += 1.5 * p_ttz;
                }
                // Semi-Markov duration penalty if PauseInitiation exceeds 250 bp
                if prev == 1 && curr == 1 && pause_run_len[1] >= PAUSE_DUR_SOFT_MAX_BINS {
                    let over = (pause_run_len[1] - PAUSE_DUR_SOFT_MAX_BINS + 1) as f32;
                    tr -= 0.4 * over;
                }

                let cand = dp[t - 1][prev] + tr + em;
                if cand > best_score {
                    best_score = cand;
                    best_prev = prev;
                }
            }
            dp[t][curr] = best_score;
            back[t][curr] = best_prev as u8;
            if curr == 1 {
                next_pause_len[1] = if best_prev == 1 {
                    pause_run_len[1] + 1
                } else {
                    1
                };
            }
        }
        pause_run_len = next_pause_len;
    }

    let mut path_5to3 = vec![0_u8; n];
    let mut cur_s = 0usize;
    let mut best_final = dp[n - 1][0];
    for (s, &score) in dp[n - 1].iter().enumerate().skip(1) {
        if score > best_final {
            best_final = score;
            cur_s = s;
        }
    }
    path_5to3[n - 1] = cur_s as u8;
    for t in (1..n).rev() {
        cur_s = back[t][cur_s] as usize;
        path_5to3[t - 1] = cur_s as u8;
    }

    if is_minus {
        path_5to3.reverse();
    }
    path_5to3
}

#[inline]
pub(crate) fn nascent_presence_prob(mean_raw: f64, noise_floor: f64, n_bins: f64) -> f32 {
    if mean_raw <= 0.0 || !mean_raw.is_finite() {
        return 0.0;
    }
    let nf = noise_floor.max(1e-4);
    let r = (mean_raw / nf).max(1.0);
    let n_eff = n_bins.clamp(1.0, 12.0);
    // Scale-invariant Poisson LLR at effective baseline rate 0.25/bin
    let llr = n_eff * 0.25 * (r * r.ln() - (r - 1.0));
    sigmoid((llr as f32) - 1.5)
}

pub(crate) fn compute_tu_pause_index(slice: &[f32], strand: Strand, bin_size: u32) -> f32 {
    if slice.len() < 4 {
        return 1.0;
    }
    let ratio_for_window = |pause_bins: usize| -> f32 {
        if pause_bins == 0 || pause_bins >= slice.len() {
            return 1.0;
        }
        let (pause_slice, body_slice) = match strand {
            Strand::Minus => {
                let split = slice.len() - pause_bins;
                (&slice[split..], &slice[..split])
            }
            Strand::Plus | Strand::Unstranded => (&slice[..pause_bins], &slice[pause_bins..]),
        };
        let pause_mean = pause_slice.iter().sum::<f32>() / (pause_slice.len() as f32);
        let body_mean = body_slice.iter().sum::<f32>() / (body_slice.len() as f32);
        (pause_mean + 1e-3) / (body_mean + 1e-3)
    };

    let half = slice.len() / 2;
    let p200 = ((200 / bin_size.max(1)).max(1) as usize).min(half);
    let r200 = ratio_for_window(p200);
    if (slice.len() as u32) * bin_size.max(1) <= 600 {
        let p100 = ((100 / bin_size.max(1)).max(1) as usize).min(half);
        r200.max(ratio_for_window(p100))
    } else {
        r200
    }
}

pub(crate) fn find_tu_ttz_end(
    preds: &BoundaryStrandPreds,
    bs: usize,
    be: usize,
    tu_start: u32,
    tu_end: u32,
) -> Option<u32> {
    let n = preds.p_ttz_coarse.len();
    if n == 0 {
        return None;
    }
    let bin_size = preds.bin_size.max(1);
    let look_back = (200 / bin_size) as usize;
    let look_fwd = (500 / bin_size) as usize;

    match preds.strand {
        Strand::Plus | Strand::Unstranded => {
            let lo = be.saturating_sub(look_back);
            let hi = (be + look_fwd).min(n);
            let best = (lo..hi)
                .filter(|&i| preds.p_ttz_coarse[i] >= 0.25)
                .max_by(|&a, &b| preds.p_ttz_coarse[a].total_cmp(&preds.p_ttz_coarse[b]));
            if let Some(bi) = best {
                Some(preds.start + ((bi + 1) as u32) * bin_size)
            } else {
                Some(tu_end)
            }
        }
        Strand::Minus => {
            let lo = bs.saturating_sub(look_fwd);
            let hi = (bs + look_back + 1).min(n);
            let best = (lo..hi)
                .filter(|&i| preds.p_ttz_coarse[i] >= 0.25)
                .max_by(|&a, &b| preds.p_ttz_coarse[a].total_cmp(&preds.p_ttz_coarse[b]));
            if let Some(bi) = best {
                Some(preds.start + (bi as u32) * bin_size)
            } else {
                Some(tu_start)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct MatureIntervalEntry {
    start: u32,
    end: u32,
    prefix_max_end: u32,
    orig_idx: usize,
}

#[derive(Clone, Copy)]
struct MatureTssEntry {
    tss: u32,
    orig_idx: usize,
}

struct MatureSpatialIndex<'a> {
    genes: &'a [MatureGeneRef],
    intervals_by_key: HashMap<(usize, Strand), Vec<MatureIntervalEntry>>,
    tss_by_key: HashMap<(usize, Strand), Vec<MatureTssEntry>>,
}

impl<'a> MatureSpatialIndex<'a> {
    fn new(genes: &'a [MatureGeneRef]) -> Self {
        let mut intervals_by_key: HashMap<(usize, Strand), Vec<MatureIntervalEntry>> =
            HashMap::new();
        let mut tss_by_key: HashMap<(usize, Strand), Vec<MatureTssEntry>> = HashMap::new();

        for (orig_idx, g) in genes.iter().enumerate() {
            let key = (g.chrom_id, g.strand);
            intervals_by_key
                .entry(key)
                .or_default()
                .push(MatureIntervalEntry {
                    start: g.start,
                    end: g.end,
                    prefix_max_end: g.end,
                    orig_idx,
                });
            tss_by_key.entry(key).or_default().push(MatureTssEntry {
                tss: g.tss,
                orig_idx,
            });
        }

        for list in intervals_by_key.values_mut() {
            list.sort_unstable_by(|a, b| {
                a.start
                    .cmp(&b.start)
                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
            });
            let mut cur_max = 0_u32;
            for entry in list.iter_mut() {
                cur_max = cur_max.max(entry.end);
                entry.prefix_max_end = cur_max;
            }
        }
        for list in tss_by_key.values_mut() {
            list.sort_unstable_by(|a, b| {
                a.tss.cmp(&b.tss).then_with(|| a.orig_idx.cmp(&b.orig_idx))
            });
        }

        Self {
            genes,
            intervals_by_key,
            tss_by_key,
        }
    }

    fn find_overlapping(
        &self,
        chrom_id: usize,
        strand: Strand,
        qs: u32,
        qe: u32,
    ) -> Option<&'a MatureGeneRef> {
        let list = self.intervals_by_key.get(&(chrom_id, strand))?;
        if list.is_empty() || qs >= qe {
            return None;
        }
        let hi = list.partition_point(|e| e.start < qe);
        let mut i = hi;
        let mut best_idx: Option<usize> = None;
        while i > 0 {
            if list[i - 1].prefix_max_end <= qs {
                break;
            }
            i -= 1;
            let e = list[i];
            if e.end > qs {
                best_idx = Some(match best_idx {
                    None => e.orig_idx,
                    Some(prev) => prev.min(e.orig_idx),
                });
            }
        }
        best_idx.map(|idx| &self.genes[idx])
    }

    fn find_divergent_prompt(
        &self,
        chrom_id: usize,
        opp_strand: Strand,
        tu_tss: u32,
    ) -> Option<&'a MatureGeneRef> {
        if opp_strand != Strand::Plus && opp_strand != Strand::Minus {
            return None;
        }
        let list = self.tss_by_key.get(&(chrom_id, opp_strand))?;
        if list.is_empty() {
            return None;
        }
        let (lo_tss, hi_tss) = match opp_strand {
            // Mature Plus gene has TSS at g.tss; upstream is [g.tss - 2000, g.tss + 200]
            Strand::Plus => (
                tu_tss.saturating_sub(DIVERGENT_OVERLAP_TOL_BP),
                tu_tss.saturating_add(DIVERGENT_PROMPT_DIST_BP),
            ),
            // Mature Minus gene has TSS at g.tss; upstream is [g.tss - 200, g.tss + 2000]
            Strand::Minus => (
                tu_tss.saturating_sub(DIVERGENT_PROMPT_DIST_BP),
                tu_tss.saturating_add(DIVERGENT_OVERLAP_TOL_BP),
            ),
            Strand::Unstranded => return None,
        };

        let lo_idx = list.partition_point(|e| e.tss < lo_tss);
        let mut best: Option<(usize, u32)> = None; // (orig_idx, dist)
        for e in &list[lo_idx..] {
            if e.tss > hi_tss {
                break;
            }
            let dist = tu_tss.abs_diff(e.tss);
            let better = match best {
                None => true,
                Some((b_idx, b_dist)) => dist < b_dist || (dist == b_dist && e.orig_idx < b_idx),
            };
            if better {
                best = Some((e.orig_idx, dist));
            }
        }
        best.map(|(idx, _)| &self.genes[idx])
    }
}

pub(crate) fn classify_tus(
    tus: &mut [NascentTu],
    is_unstable: &[bool],
    mature_genes: &[MatureGeneRef],
    has_rna: bool,
) {
    let n_tu = tus.len();

    // Detect opposite-strand divergent head-to-head TU pairs within 1 kb in O(n_tu log n_tu)
    let mut divergent_partners: Vec<Vec<usize>> = vec![Vec::new(); n_tu];
    let mut minus_by_tss: Vec<(usize, u32, usize)> = tus
        .iter()
        .enumerate()
        .filter(|(_, tu)| tu.strand == Strand::Minus)
        .map(|(idx, tu)| (tu.chrom_id, tu.end, idx))
        .collect();
    minus_by_tss.sort_unstable();

    for (i, tu) in tus.iter().enumerate() {
        if tu.strand != Strand::Plus {
            continue;
        }
        let plus_tss = tu.start;
        let lo = plus_tss.saturating_sub(DIVERGENT_DIST_BP);
        let hi = plus_tss.saturating_add(DIVERGENT_OVERLAP_TOL_BP);
        let start_idx = minus_by_tss.partition_point(|&(c, mt, _)| (c, mt) < (tu.chrom_id, lo));
        for &(c, mt, j) in &minus_by_tss[start_idx..] {
            if c != tu.chrom_id || mt > hi {
                break;
            }
            if tus[j].start < tu.start {
                divergent_partners[i].push(j);
                divergent_partners[j].push(i);
            }
        }
    }

    let is_long_productive: Vec<bool> = tus
        .iter()
        .enumerate()
        .map(|(i, tu)| {
            let len = tu.end.saturating_sub(tu.start);
            let paused_only = tu.ndr_meta.as_ref().is_some_and(|m| m.is_paused_only);
            !is_unstable[i] && !paused_only && len >= LONG_GENE_BODY_MIN_BP && tu.nascent_rate > 0.0
        })
        .collect();

    let mature_index = if has_rna && !mature_genes.is_empty() {
        Some(MatureSpatialIndex::new(mature_genes))
    } else {
        None
    };

    for i in 0..n_tu {
        let tu_tss = match tus[i].strand {
            Strand::Minus => tus[i].end,
            Strand::Plus | Strand::Unstranded => tus[i].start,
        };
        let has_partner = !divergent_partners[i].is_empty();
        let has_long_partner = divergent_partners[i].iter().any(|&p| is_long_productive[p]);
        let tu = &mut tus[i];

        if let Some(ref idx) = mature_index {
            // 1. Check same-strand overlap with a mature gene
            if let Some(g) = idx.find_overlapping(tu.chrom_id, tu.strand, tu.start, tu.end) {
                tu.tu_class = TuClass::NascentTu;
                tu.paired_gene_id = g.gene_id.clone();
                continue;
            }

            // 2. Check DivergentPrompt: opposite-strand within 2 kb upstream of a mature TSS
            let opp_strand = tu.strand.flip();
            if let Some(g) = idx.find_divergent_prompt(tu.chrom_id, opp_strand, tu_tss) {
                tu.tu_class = TuClass::DivergentPrompt;
                tu.paired_gene_id = g.gene_id.clone().or_else(|| {
                    Some(format!(
                        "MATURE_{}_{}_{}",
                        g.chrom_id,
                        g.tss,
                        g.strand.to_gtf_char()
                    ))
                });
                continue;
            }

            // 3. Check AntisenseTu: overlaps mature gene on opposite strand
            if let Some(g) = idx.find_overlapping(tu.chrom_id, opp_strand, tu.start, tu.end) {
                tu.tu_class = TuClass::AntisenseTu;
                tu.paired_gene_id = g.gene_id.clone();
                continue;
            }

            // 4. Non-genic TU: preserve long productive TUs, else BidirectionalErna / UnidirectionalErna / IntergenicTu
            if is_long_productive[i] {
                tu.tu_class = TuClass::IntergenicTu;
            } else if has_partner {
                if has_long_partner {
                    tu.tu_class = TuClass::DivergentPrompt;
                } else {
                    tu.tu_class = TuClass::BidirectionalErna;
                }
            } else if is_unstable[i]
                || (tu.end.saturating_sub(tu.start) < LONG_GENE_BODY_MIN_BP
                    && tu.pause_index >= 1.2)
            {
                tu.tu_class = TuClass::UnidirectionalErna;
            } else {
                tu.tu_class = TuClass::IntergenicTu;
            }
        } else {
            // Nascent-only mode (N == 0) or no mature genes:
            // Preserve TuClass::NascentTu for long productive elongating TUs (>= 3 kb),
            // classify short divergent partners of long genes as DivergentPrompt,
            // short symmetric divergent pairs as BidirectionalErna, and short isolated TUs as UnidirectionalErna.
            if is_long_productive[i] {
                tu.tu_class = TuClass::NascentTu;
            } else if has_partner {
                if has_long_partner {
                    tu.tu_class = TuClass::DivergentPrompt;
                } else {
                    tu.tu_class = TuClass::BidirectionalErna;
                }
            } else {
                tu.tu_class = TuClass::UnidirectionalErna;
            }
        }
    }
}
