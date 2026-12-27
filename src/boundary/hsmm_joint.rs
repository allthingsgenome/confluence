//! Coupled Two-Strand 5-State NDR-Aware Semi-Markov (HSMM) Nascent TU Decoder.
//!
//! Decodes Plus and Minus nascent tracks simultaneously over a unified 10-bp genomic
//! grid across 5 biological Pol II states per strand (`Background`, `PausedOnly`,
//! `ElongatingBody`, `TtzDeceleration`, `DivergentRegulatory`) coupled by a directional
//! central Nucleosome-Depleted Region (NDR) divergent-initiation potential.

use crate::boundary::features::sum_10bp_bins_in_range;
use crate::boundary::hsmm::{
    build_strand_norm_signals, classify_tus, compute_tu_pause_index, find_tu_ttz_end,
    nascent_presence_prob, seg_tss_peak_pm50, seg_tss_peak_window, MatureGeneRef,
    ALWAYS_GAP_MERGE_BINS, MAX_GAP_MERGE_BINS, MIN_EMIT_TU_CONF, MIN_PRE_COALESCE_CONF,
    MIN_STRONG_TU_BINS, MIN_TU_BINS, PAUSE_DUR_SOFT_MAX_BINS, SOFT_GAP_MERGE_BINS,
};
use crate::types::{
    BoundaryOutput, BoundaryStrandPreds, CohortCalibration, NascentResolution, NascentTu,
    NdrTuMeta, Strand, TileGroup, TuClass, COARSE_BIN_SIZE,
};

const NUM_JOINT_STATES: usize = 5;
const NUM_PAIR_STATES: usize = NUM_JOINT_STATES * NUM_JOINT_STATES; // 25
const PAUSE_DUR_HARD_MAX_BINS: usize = 50; // 500 bp abortive pause ceiling
const NDR_MAX_GAP_BINS: usize = 50; // 500 bp max TSS-to-TSS separation (±250 bp from NDR center)
const NDR_MAX_OVERLAP_BINS: usize = 15; // 150 bp slight divergent head-to-head overlap tolerance
const NDR_PAIR_MAX_DIST_BP: u32 = 1000;
const NDR_PAIR_OVERLAP_TOL_BP: u32 = 200;
const ACTIVE_WIN_PAD_BINS: usize = 200; // ±2 kb context around active spans
const ACTIVE_WIN_MERGE_BINS: usize = 400; // merge windows within 4 kb

/// Five biological Pol II transcriptional states modeled per strand in the coupled
/// two-strand NDR-aware HSMM.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum JointNascentState {
    Background = 0,
    PausedOnly = 1,
    ElongatingBody = 2,
    TtzDeceleration = 3,
    DivergentRegulatory = 4,
}

impl JointNascentState {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PausedOnly,
            2 => Self::ElongatingBody,
            3 => Self::TtzDeceleration,
            4 => Self::DivergentRegulatory,
            _ => Self::Background,
        }
    }

    #[inline]
    pub fn is_active(self) -> bool {
        self != Self::Background
    }

    #[inline]
    pub fn is_regulatory(self) -> bool {
        self == Self::DivergentRegulatory
    }
}

/// Decodes Plus and Minus nascent transcription units simultaneously using a coupled
/// 5-state two-strand NDR-aware Semi-Markov model, populates `NascentTu::ndr_meta`,
/// and classifies all decoded TUs against optional `mature_genes`.
pub fn decode_joint_two_strand_hsmm(
    tg: &TileGroup,
    calib: &CohortCalibration,
    boundary: &BoundaryOutput,
    mature_genes: &[MatureGeneRef],
) -> Vec<NascentTu> {
    let m_nasc = calib.num_nascent();
    if m_nasc == 0 {
        return Vec::new();
    }
    if boundary.plus.is_none() && boundary.minus.is_none() {
        return Vec::new();
    }

    let bin_size = boundary
        .plus
        .as_ref()
        .map(|p| p.bin_size)
        .or_else(|| boundary.minus.as_ref().map(|m| m.bin_size))
        .unwrap_or(COARSE_BIN_SIZE)
        .max(1);

    // Pre-fetch per-track 10-bp signals for both strands once.
    let mut plus_tracks_10bp = Vec::with_capacity(m_nasc);
    let mut minus_tracks_10bp = Vec::with_capacity(m_nasc);
    for m in 0..m_nasc {
        plus_tracks_10bp.push(tg.nascent_active_10bp(m, Strand::Plus, calib));
        minus_tracks_10bp.push(tg.nascent_active_10bp(m, Strand::Minus, calib));
    }

    let plus_norm = boundary
        .plus
        .as_ref()
        .map(|p| build_strand_norm_signals(p, &plus_tracks_10bp, calib));
    let minus_norm = boundary
        .minus
        .as_ref()
        .map(|m| build_strand_norm_signals(m, &minus_tracks_10bp, calib));

    // Unified coordinate bounds across whichever strands have predictions.
    let (grid_start, grid_end) = match (&boundary.plus, &boundary.minus) {
        (Some(p), Some(m)) => (p.start.min(m.start), p.end.max(m.end)),
        (Some(p), None) => (p.start, p.end),
        (None, Some(m)) => (m.start, m.end),
        (None, None) => return Vec::new(),
    };
    if grid_end <= grid_start {
        return Vec::new();
    }

    let n_grid = ((grid_end - grid_start) / bin_size) as usize;
    if n_grid == 0 {
        return Vec::new();
    }

    // Partition into active sub-windows so mega-tiles with distant Plus/Minus predictions
    // never waste memory or time on empty multi-megabase deserts.
    let active_windows = find_joint_active_windows(
        grid_start,
        n_grid,
        bin_size,
        boundary.plus.as_ref(),
        boundary.minus.as_ref(),
        plus_norm.as_ref().map(|s| s.mean.as_slice()),
        minus_norm.as_ref().map(|s| s.mean.as_slice()),
    );

    let mut plus_states_full = boundary
        .plus
        .as_ref()
        .map(|p| vec![JointNascentState::Background as u8; p.state_probs_coarse.len()]);
    let mut minus_states_full = boundary
        .minus
        .as_ref()
        .map(|m| vec![JointNascentState::Background as u8; m.state_probs_coarse.len()]);
    let mut plus_ndr_boost_full = boundary
        .plus
        .as_ref()
        .map(|p| vec![0.0_f32; p.state_probs_coarse.len()]);
    let mut minus_ndr_boost_full = boundary
        .minus
        .as_ref()
        .map(|m| vec![0.0_f32; m.state_probs_coarse.len()]);

    for (w_bs, w_be) in active_windows {
        let w_len = w_be - w_bs;
        if w_len == 0 {
            continue;
        }
        let w_start = grid_start + (w_bs as u32) * bin_size;

        let mut p_probs = vec![[1.0_f32, 0.0, 0.0, 0.0]; w_len];
        let mut p_tss = vec![0.0_f32; w_len];
        let mut p_ttz = vec![0.0_f32; w_len];
        let mut p_sig = vec![0.0_f32; w_len];

        let mut m_probs = vec![[1.0_f32, 0.0, 0.0, 0.0]; w_len];
        let mut m_tss = vec![0.0_f32; w_len];
        let mut m_ttz = vec![0.0_f32; w_len];
        let mut m_sig = vec![0.0_f32; w_len];

        if let (Some(preds), Some(norm)) = (boundary.plus.as_ref(), plus_norm.as_ref()) {
            copy_strand_window(
                preds,
                &norm.mean,
                w_start,
                bin_size,
                &mut p_probs,
                &mut p_tss,
                &mut p_ttz,
                &mut p_sig,
            );
        }
        if let (Some(preds), Some(norm)) = (boundary.minus.as_ref(), minus_norm.as_ref()) {
            copy_strand_window(
                preds,
                &norm.mean,
                w_start,
                bin_size,
                &mut m_probs,
                &mut m_tss,
                &mut m_ttz,
                &mut m_sig,
            );
        }

        // Compute directional NDR divergent-initiation coupling potentials across both strands.
        let ndr_field = if boundary.plus.is_some() && boundary.minus.is_some() {
            compute_ndr_coupling_field(
                &p_probs, &p_tss, &p_ttz, &p_sig, &m_probs, &m_tss, &m_ttz, &m_sig,
            )
        } else {
            NdrCouplingField::empty(w_len)
        };

        // Run simultaneous 25-state (5 x 5) coupled semi-Markov Viterbi decoding.
        let joint_mode = !calib.rna.is_empty();
        let (st_plus, st_minus) = viterbi_joint_25state_decode(
            &p_probs, &p_tss, &p_ttz, &p_sig, &m_probs, &m_tss, &m_ttz, &m_sig, &ndr_field,
            joint_mode,
        );

        // Scatter window results back into strand-native coordinate arrays.
        if let (Some(preds), Some(dst_st), Some(dst_boost)) = (
            boundary.plus.as_ref(),
            plus_states_full.as_mut(),
            plus_ndr_boost_full.as_mut(),
        ) {
            scatter_strand_window(
                preds,
                w_start,
                bin_size,
                &st_plus,
                &ndr_field.plus_boost,
                dst_st,
                dst_boost,
            );
        }
        if let (Some(preds), Some(dst_st), Some(dst_boost)) = (
            boundary.minus.as_ref(),
            minus_states_full.as_mut(),
            minus_ndr_boost_full.as_mut(),
        ) {
            scatter_strand_window(
                preds,
                w_start,
                bin_size,
                &st_minus,
                &ndr_field.minus_boost,
                dst_st,
                dst_boost,
            );
        }
    }

    // Extract & coalesce segments on each strand, preserving NDR coupling metadata.
    let mut emitted_all: Vec<JointEmittedTu> = Vec::new();
    if let (Some(preds), Some(norm), Some(states), Some(boost)) = (
        boundary.plus.as_ref(),
        plus_norm.as_ref(),
        plus_states_full.as_ref(),
        plus_ndr_boost_full.as_ref(),
    ) {
        let plus_emitted = extract_strand_joint_tus(
            tg,
            preds,
            boundary.minus.as_ref(),
            calib,
            mature_genes,
            &plus_tracks_10bp,
            &norm.mean,
            &norm.per_track,
            states,
            boost,
        );
        emitted_all.extend(plus_emitted);
    }
    if let (Some(preds), Some(norm), Some(states), Some(boost)) = (
        boundary.minus.as_ref(),
        minus_norm.as_ref(),
        minus_states_full.as_ref(),
        minus_ndr_boost_full.as_ref(),
    ) {
        let minus_emitted = extract_strand_joint_tus(
            tg,
            preds,
            boundary.plus.as_ref(),
            calib,
            mature_genes,
            &minus_tracks_10bp,
            &norm.mean,
            &norm.per_track,
            states,
            boost,
        );
        emitted_all.extend(minus_emitted);
    }

    if emitted_all.is_empty() {
        return Vec::new();
    }

    // Cross-strand NDR pairing & asymmetric enhancer rescue gate.
    apply_ndr_pairing_and_filter(&mut emitted_all);
    if emitted_all.is_empty() {
        return Vec::new();
    }

    let mut tus: Vec<NascentTu> = Vec::with_capacity(emitted_all.len());
    let mut is_unstable_flags: Vec<bool> = Vec::with_capacity(emitted_all.len());
    let mut post_meta: Vec<(bool, f32, f32, u32, f32)> = Vec::with_capacity(emitted_all.len());
    for item in emitted_all {
        post_meta.push((
            item.has_active_fragment_body,
            item.tss_peak_p,
            item.neural_conf,
            item.orig_tss,
            item.snapped_tss_pr,
        ));
        tus.push(item.tu);
        is_unstable_flags.push(item.is_unstable);
    }

    classify_tus(
        &mut tus,
        &is_unstable_flags,
        mature_genes,
        calib.num_rna() > 0,
    );

    let mut orig_tss_info: Vec<(u32, f32)> = post_meta.iter().map(|m| (m.3, m.4)).collect();
    if m_nasc == 1 && calib.rna.is_empty() {
        let mut idx = 0usize;
        let mut kept_info: Vec<(u32, f32)> = Vec::with_capacity(tus.len());
        tus.retain(|tu| {
            let (has_frag, tss_peak_p, neural_conf, orig_tss, snapped_pr) = post_meta[idx];
            let is_unstab = is_unstable_flags[idx];
            idx += 1;
            let len_bp = tu.end.saturating_sub(tu.start);
            let keep = match tu.tu_class {
                TuClass::BidirectionalErna | TuClass::DivergentPrompt => true,
                TuClass::UnidirectionalErna => {
                    if !has_frag {
                        true
                    } else {
                        tu.conf >= 0.86
                            || (!is_unstab
                                && tss_peak_p >= 0.50
                                && neural_conf >= 0.36
                                && (len_bp >= 500 || tss_peak_p >= 0.60)
                                && tu.nascent_rate <= 0.65)
                    }
                }
                _ => {
                    if !has_frag {
                        true
                    } else {
                        tu.conf >= 0.84
                    }
                }
            };
            if keep {
                kept_info.push((orig_tss, snapped_pr));
            }
            keep
        });
        orig_tss_info = kept_info;
    }

    // Post-filter 5' TSS recovery for surviving FragmentBody TUs lacking a local TSS peak
    // (SingleNt3Prime already handles up to 320 bp inside extract_strand_joint_tus).
    if !tus.is_empty() && (calib.rna.is_empty() || m_nasc >= 2) {
        let has_frag_any = calib
            .nascent
            .iter()
            .any(|c| c.resolution == crate::types::NascentResolution::FragmentBody);
        if has_frag_any {
            let refine_strand_post = |preds: &BoundaryStrandPreds,
                                      strand: Strand,
                                      tus: &mut [NascentTu]| {
                let mut sorted_tss = preds.refined_tss.clone();
                sorted_tss.sort_unstable_by_key(|&(p, _)| p);
                let bin_size = preds.bin_size.max(1);
                for (tu_idx, tu) in tus.iter_mut().enumerate() {
                    if tu.strand != strand {
                        continue;
                    }
                    let orig_hsmm = orig_tss_info[tu_idx].0;
                    match strand {
                        Strand::Plus | Strand::Unstranded => {
                            let orig = tu.start;
                            let at_lo = orig.saturating_sub(50);
                            let at_hi = orig.saturating_add(80).min(tu.end);
                            let i_at = sorted_tss.partition_point(|&(p, _)| p < at_lo);
                            let has_tss_at_orig = sorted_tss[i_at..]
                                .iter()
                                .take_while(|&&(p, _)| p <= at_hi)
                                .any(|&(_, pr)| pr >= 0.45);
                            if has_tss_at_orig {
                                continue;
                            }
                            let lo = orig.saturating_sub(240).max(orig_hsmm.saturating_sub(340));
                            let i0 = sorted_tss.partition_point(|&(p, _)| p < lo);
                            let mut best_ext: Option<(u32, f32)> = None;
                            for &(p, pr) in &sorted_tss[i0..] {
                                if p >= orig {
                                    break;
                                }
                                if pr >= 0.32 && best_ext.is_none_or(|b| pr > b.1) {
                                    best_ext = Some((p, pr));
                                }
                            }
                            if let Some((p, _)) = best_ext {
                                tu.start = p.saturating_sub(20).max(preds.start);
                            } else {
                                let b_orig =
                                    ((orig.saturating_sub(preds.start)) / bin_size) as usize;
                                let min_p =
                                    orig.saturating_sub(240).max(orig_hsmm.saturating_sub(340));
                                let b_lo =
                                    ((min_p.saturating_sub(preds.start)) / bin_size) as usize;
                                let mut best_c: Option<(usize, f32)> = None;
                                for (bi, &pr) in preds
                                    .p_tss_coarse
                                    .iter()
                                    .enumerate()
                                    .take(b_orig)
                                    .skip(b_lo)
                                {
                                    if pr >= 0.35 && best_c.is_none_or(|b| pr > b.1) {
                                        best_c = Some((bi, pr));
                                    }
                                }
                                if let Some((bi, _)) = best_c {
                                    let p = preds.start + (bi as u32) * bin_size;
                                    tu.start = p.saturating_sub(20).max(preds.start);
                                }
                            }
                        }
                        Strand::Minus => {
                            let orig = tu.end;
                            let at_lo = orig.saturating_sub(80).max(tu.start);
                            let at_hi = orig.saturating_add(50);
                            let i_at = sorted_tss.partition_point(|&(p, _)| p < at_lo);
                            let has_tss_at_orig = sorted_tss[i_at..]
                                .iter()
                                .take_while(|&&(p, _)| p <= at_hi)
                                .any(|&(_, pr)| pr >= 0.45);
                            if has_tss_at_orig {
                                continue;
                            }
                            let hi = orig.saturating_add(240).min(orig_hsmm.saturating_add(340));
                            let i0 = sorted_tss.partition_point(|&(p, _)| p <= orig);
                            let mut best_ext: Option<(u32, f32)> = None;
                            for &(p, pr) in &sorted_tss[i0..] {
                                if p > hi {
                                    break;
                                }
                                if pr >= 0.32 && best_ext.is_none_or(|b| pr > b.1) {
                                    best_ext = Some((p, pr));
                                }
                            }
                            if let Some((p, _)) = best_ext {
                                tu.end = p.saturating_add(20).min(preds.end);
                            } else {
                                let n_bins = preds.p_tss_coarse.len();
                                let b_orig = ((orig.saturating_sub(preds.start)) / bin_size)
                                    .min(n_bins as u32)
                                    as usize;
                                let max_p =
                                    orig.saturating_add(240).min(orig_hsmm.saturating_add(340));
                                let b_hi =
                                    (((max_p.saturating_sub(preds.start)) / bin_size) as usize + 1)
                                        .min(n_bins);
                                let mut best_c: Option<(usize, f32)> = None;
                                for (bi, &pr) in preds
                                    .p_tss_coarse
                                    .iter()
                                    .enumerate()
                                    .take(b_hi)
                                    .skip(b_orig)
                                {
                                    if pr >= 0.35 && best_c.is_none_or(|b| pr > b.1) {
                                        best_c = Some((bi, pr));
                                    }
                                }
                                if let Some((bi, _)) = best_c {
                                    let p =
                                        (preds.start + (bi as u32 + 1) * bin_size).min(preds.end);
                                    tu.end = p.saturating_add(20).min(preds.end);
                                }
                            }
                        }
                    }
                }
            };
            if let Some(preds) = boundary.plus.as_ref() {
                refine_strand_post(preds, Strand::Plus, &mut tus);
                refine_strand_post(preds, Strand::Unstranded, &mut tus);
            }
            if let Some(preds) = boundary.minus.as_ref() {
                refine_strand_post(preds, Strand::Minus, &mut tus);
            }
        }
    }

    // Deterministic coordinate sort.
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

struct NdrCouplingField {
    plus_boost: Vec<f32>,
    minus_boost: Vec<f32>,
    plus_tss_bonus: Vec<f32>,
    minus_tss_bonus: Vec<f32>,
    convergent_penalty: Vec<f32>,
}

impl NdrCouplingField {
    fn empty(len: usize) -> Self {
        Self {
            plus_boost: vec![0.0; len],
            minus_boost: vec![0.0; len],
            plus_tss_bonus: vec![0.0; len],
            minus_tss_bonus: vec![0.0; len],
            convergent_penalty: vec![0.0; len],
        }
    }
}

/// Computes directional Nucleosome-Depleted Region (NDR) divergent-initiation coupling
/// potentials between Plus and Minus strands across `[-250, +250]` (up to 500 bp TSS gap).
///
/// Key biological invariants:
/// - Only couples true divergent head-to-head initiation edges (Minus extending left with
///   TSS on right; Plus extending right with TSS on left) separated by a local low-signal
///   central valley.
/// - Never boosts a zero-signal or background-only opposite strand.
/// - Never boosts convergent overlapping gene tails (actually applies a mild convergent
///   penalty so 3' tails do not masquerade as divergent enhancers).
#[allow(clippy::too_many_arguments)]
fn compute_ndr_coupling_field(
    p_probs: &[[f32; 4]],
    p_tss: &[f32],
    p_ttz: &[f32],
    p_sig: &[f32],
    m_probs: &[[f32; 4]],
    m_tss: &[f32],
    m_ttz: &[f32],
    m_sig: &[f32],
) -> NdrCouplingField {
    let n = p_sig.len();
    let mut field = NdrCouplingField::empty(n);
    if n < 20 {
        return field;
    }

    // Prefix sums for O(1) window means.
    let mut p_pref = vec![0.0_f64; n + 1];
    let mut m_pref = vec![0.0_f64; n + 1];
    let mut p_nonbg_pref = vec![0.0_f64; n + 1];
    let mut m_nonbg_pref = vec![0.0_f64; n + 1];
    for i in 0..n {
        p_pref[i + 1] = p_pref[i] + (p_sig[i].max(0.0) as f64);
        m_pref[i + 1] = m_pref[i] + (m_sig[i].max(0.0) as f64);
        p_nonbg_pref[i + 1] = p_nonbg_pref[i] + ((1.0 - p_probs[i][0]).clamp(0.0, 1.0) as f64);
        m_nonbg_pref[i + 1] = m_nonbg_pref[i] + ((1.0 - m_probs[i][0]).clamp(0.0, 1.0) as f64);
    }
    let range_mean = |pref: &[f64], l: usize, r: usize| -> f32 {
        if r <= l {
            return 0.0;
        }
        ((pref[r] - pref[l]) / ((r - l) as f64)) as f32
    };

    // Flag convergent tail zones where both strands show termination/incoming bodies without TSSs.
    for b in 0..n {
        let p_in = range_mean(&p_pref, b.saturating_sub(20), b);
        let m_in = range_mean(&m_pref, b + 1, (b + 21).min(n));
        if p_in > 0.30 && m_in > 0.30 && (p_ttz[b] >= 0.30 || m_ttz[b] >= 0.30) {
            field.convergent_penalty[b] = 0.6;
        }
    }

    // 1. Identify candidate strong Plus 5' initiation anchors (onset of rightward signal).
    let mut strong_plus_anchors: Vec<(usize, f32)> = Vec::new();
    let mut b = 0usize;
    while b < n {
        let p_down = range_mean(&p_pref, b, (b + 40).min(n));
        let p_up = range_mean(&p_pref, b.saturating_sub(15), b);
        let p_nonbg = range_mean(&p_nonbg_pref, b, (b + 30).min(n));
        let p_tss_local = p_tss[b.saturating_sub(5)..(b + 6).min(n)]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let p_peak = p_sig[b..(b + 20).min(n)]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);

        let is_onset = p_sig[b] > 0.0 && (b == 0 || p_sig[b - 1] <= 0.15 * p_peak.max(0.1));
        if is_onset
            && p_down >= 0.45
            && p_up <= 0.25 * p_down
            && (p_tss_local >= 0.35 || (p_nonbg >= 0.70 && p_peak >= 1.2))
        {
            let strength = (0.5 * p_nonbg + 0.5 * p_tss_local.max(0.4)).clamp(0.4, 1.0);
            strong_plus_anchors.push((b, strength));
            b += 20; // avoid duplicate anchors within same pause peak
        } else {
            b += 1;
        }
    }

    // 2. Identify candidate strong Minus 5' initiation anchors (right edge of leftward signal).
    let mut strong_minus_anchors: Vec<(usize, f32)> = Vec::new();
    let mut b = n;
    while b > 0 {
        b -= 1;
        let m_down = range_mean(&m_pref, b.saturating_sub(39), b + 1);
        let m_up = range_mean(&m_pref, b + 1, (b + 16).min(n));
        let m_nonbg = range_mean(&m_nonbg_pref, b.saturating_sub(29), b + 1);
        let m_tss_local = m_tss[b.saturating_sub(5)..(b + 6).min(n)]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let m_peak = m_sig[b.saturating_sub(19)..=b]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);

        let is_onset = m_sig[b] > 0.0 && (b + 1 == n || m_sig[b + 1] <= 0.15 * m_peak.max(0.1));
        if is_onset
            && m_down >= 0.45
            && m_up <= 0.25 * m_down
            && (m_tss_local >= 0.35 || (m_nonbg >= 0.70 && m_peak >= 1.2))
        {
            let strength = (0.5 * m_nonbg + 0.5 * m_tss_local.max(0.4)).clamp(0.4, 1.0);
            strong_minus_anchors.push((b, strength));
            b = b.saturating_sub(19);
        }
    }

    // 3. Strong Plus anchor -> check for moderate/strong divergent Minus arm to its left.
    for &(bp, plus_strength) in &strong_plus_anchors {
        let search_lo = bp.saturating_sub(NDR_MAX_GAP_BINS);
        let search_hi = (bp + NDR_MAX_OVERLAP_BINS).min(n.saturating_sub(1));

        // Find rightmost active Minus initiation edge `bm` in [search_lo, search_hi].
        let mut best_bm: Option<(usize, f32)> = None;
        for bm in (search_lo..=search_hi).rev() {
            if m_sig[bm] <= 0.0 {
                continue;
            }
            // Must be the right edge (5' TSS) of an outward-extending Minus arm, NOT the middle
            // of an elongating gene body passing across `bp`.
            let m_right = range_mean(&m_pref, bm + 1, (bm + 15).min(n));
            let m_left = range_mean(&m_pref, bm.saturating_sub(39), bm + 1);
            if m_left < 0.08 || m_right > 0.15 * m_left {
                continue;
            }
            // Require genuine contiguous/clustered Minus signal (>= 10 active bins in 600 bp).
            let arm_lo = bm.saturating_sub(59);
            let active_bins = (arm_lo..=bm).filter(|&k| m_sig[k] > 0.0).count();
            if active_bins < 10 {
                continue;
            }
            // Veto if strong termination signal sits inside the putative NDR gap.
            let gap_l = bm.min(bp);
            let gap_r = bm.max(bp) + 1;
            let has_conv_ttz = (gap_l..gap_r.min(n)).any(|g| p_ttz[g] >= 0.50 || m_ttz[g] >= 0.50);
            if has_conv_ttz {
                continue;
            }

            // Compute central NDR valley score between Minus 5' peak and Plus 5' peak.
            let p_peak = p_sig[bp..(bp + 16).min(n)]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let m_peak = m_sig[bm.saturating_sub(15)..=bm]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let valley_score = if bp > bm + 2 {
                let v_sum: f32 = ((bm + 1)..bp).map(|g| p_sig[g] + m_sig[g]).sum();
                let v_mean = v_sum / ((bp - bm - 1) as f32);
                (1.0 - v_mean / p_peak.max(m_peak).max(0.1)).clamp(0.25, 1.0)
            } else {
                0.75
            };
            let dist_bins = bp.abs_diff(bm) as f32;
            // Canonical human NDR width is ~100..300 bp (10..30 bins); full weight up to 300 bp,
            // smoothly decaying out to 500 bp.
            let dist_w = if dist_bins <= 30.0 {
                1.0
            } else {
                (-(dist_bins - 30.0) / 40.0).exp().clamp(0.55, 1.0)
            };
            let quality = (plus_strength * valley_score * dist_w).clamp(0.25, 1.0);
            best_bm = Some((bm, quality));
            break;
        }

        if let Some((bm, quality)) = best_bm {
            // Walk leftward from `bm` across the Minus arm (bridging tiny <= 5-bin gaps, max 2 kb).
            let mut left = bm;
            let mut zero_run = 0usize;
            let limit = bm.saturating_sub(200);
            while left > limit {
                if m_sig[left - 1] > 0.0 {
                    left -= 1;
                    zero_run = 0;
                } else if zero_run < 5 {
                    left -= 1;
                    zero_run += 1;
                } else {
                    break;
                }
            }
            // Trim trailing zero bins on the left edge.
            while left < bm && m_sig[left] <= 0.0 {
                left += 1;
            }
            for k in left..=bm {
                if m_sig[k] > 0.0 || (k > left && m_sig[k - 1] > 0.0) {
                    field.minus_boost[k] = field.minus_boost[k].max(quality);
                }
            }
            field.minus_tss_bonus[bm] = field.minus_tss_bonus[bm].max(quality);
            // Also record mild reciprocal NDR evidence on the Plus anchor.
            field.plus_tss_bonus[bp] = field.plus_tss_bonus[bp].max(0.5 * quality);
        }
    }

    // 4. Symmetric mirror: Strong Minus anchor -> check for moderate/strong divergent Plus arm to its right.
    for &(bm, minus_strength) in &strong_minus_anchors {
        let search_lo = bm.saturating_sub(NDR_MAX_OVERLAP_BINS);
        let search_hi = (bm + NDR_MAX_GAP_BINS).min(n.saturating_sub(1));

        let mut best_bp: Option<(usize, f32)> = None;
        for bp in search_lo..=search_hi {
            if p_sig[bp] <= 0.0 {
                continue;
            }
            let p_left = range_mean(&p_pref, bp.saturating_sub(15), bp);
            let p_right = range_mean(&p_pref, bp, (bp + 40).min(n));
            if p_right < 0.08 || p_left > 0.15 * p_right {
                continue;
            }
            let arm_hi = (bp + 60).min(n);
            let active_bins = (bp..arm_hi).filter(|&k| p_sig[k] > 0.0).count();
            if active_bins < 10 {
                continue;
            }
            let gap_l = bm.min(bp);
            let gap_r = bm.max(bp) + 1;
            let has_conv_ttz = (gap_l..gap_r.min(n)).any(|g| p_ttz[g] >= 0.50 || m_ttz[g] >= 0.50);
            if has_conv_ttz {
                continue;
            }

            let p_peak = p_sig[bp..(bp + 16).min(n)]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let m_peak = m_sig[bm.saturating_sub(15)..=bm]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let valley_score = if bp > bm + 2 {
                let v_sum: f32 = ((bm + 1)..bp).map(|g| p_sig[g] + m_sig[g]).sum();
                let v_mean = v_sum / ((bp - bm - 1) as f32);
                (1.0 - v_mean / p_peak.max(m_peak).max(0.1)).clamp(0.25, 1.0)
            } else {
                0.75
            };
            let dist_bins = bp.abs_diff(bm) as f32;
            let dist_w = if dist_bins <= 30.0 {
                1.0
            } else {
                (-(dist_bins - 30.0) / 40.0).exp().clamp(0.55, 1.0)
            };
            let quality = (minus_strength * valley_score * dist_w).clamp(0.25, 1.0);
            best_bp = Some((bp, quality));
            break;
        }

        if let Some((bp, quality)) = best_bp {
            let mut right = bp;
            let mut zero_run = 0usize;
            let limit = (bp + 200).min(n.saturating_sub(1));
            while right < limit {
                if p_sig[right + 1] > 0.0 {
                    right += 1;
                    zero_run = 0;
                } else if zero_run < 5 {
                    right += 1;
                    zero_run += 1;
                } else {
                    break;
                }
            }
            while right > bp && p_sig[right] <= 0.0 {
                right -= 1;
            }
            for k in bp..=right {
                if p_sig[k] > 0.0 || (k < right && p_sig[k + 1] > 0.0) {
                    field.plus_boost[k] = field.plus_boost[k].max(quality);
                }
            }
            field.plus_tss_bonus[bp] = field.plus_tss_bonus[bp].max(quality);
            field.minus_tss_bonus[bm] = field.minus_tss_bonus[bm].max(0.5 * quality);
        }
    }

    field
}

/// Simultaneous 25-state (`5 × 5`) factored semi-Markov Viterbi decoder for Plus and Minus strands.
///
/// Exploits the additive decomposition of per-strand transitions + cross-strand NDR/convergent
/// coupling so each genomic bin runs in `O(2 * 5^3)` rather than `O(25^2)` while remaining
/// mathematically exact for the joint 25-state objective.
#[allow(clippy::too_many_arguments)]
fn viterbi_joint_25state_decode(
    p_probs: &[[f32; 4]],
    p_tss: &[f32],
    p_ttz: &[f32],
    p_sig: &[f32],
    m_probs: &[[f32; 4]],
    m_tss: &[f32],
    m_ttz: &[f32],
    m_sig: &[f32],
    ndr: &NdrCouplingField,
    joint_mode: bool,
) -> (Vec<u8>, Vec<u8>) {
    let n = p_probs.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    // 5-state transition matrix in 5' -> 3' transcript order:
    // 0: Background, 1: PausedOnly, 2: ElongatingBody, 3: TtzDeceleration, 4: DivergentRegulatory
    const TRANS_5TO3: [[f32; NUM_JOINT_STATES]; NUM_JOINT_STATES] = [
        [-0.02, -2.6, -4.5, -6.0, -2.6],
        [-2.0, -0.15, -0.6, -5.0, -3.5],
        [-2.0, -3.5, -0.03, -1.2, -4.0],
        [-1.4, -5.5, -3.5, -0.04, -5.5],
        [-1.8, -4.0, -3.0, -5.0, -0.08],
    ];

    let strand_emission = |probs_arr: &[[f32; 4]],
                           tss_arr: &[f32],
                           ttz_arr: &[f32],
                           sig_arr: &[f32],
                           boost_arr: &[f32],
                           b: usize|
     -> [f32; NUM_JOINT_STATES] {
        let probs = probs_arr[b];
        let p_tss_v = tss_arr[b];
        let p_ttz_v = ttz_arr[b];
        let sig = sig_arr[b];
        let left_sig = if b > 0 { sig_arr[b - 1] } else { 0.0 };
        let right_sig = if b + 1 < n { sig_arr[b + 1] } else { 0.0 };
        let has_local_sig = sig > 0.0 || left_sig > 0.0 || right_sig > 0.0;
        let ndr_b = boost_arr[b];

        // Map 4-class BoundaryNet probabilities + p_ttz into 5 biological state likelihoods.
        let p_bg = probs[0].clamp(1e-4, 1.0);
        let p_pause = probs[1].clamp(1e-4, 1.0);
        let p_elong_raw = probs[2].clamp(1e-4, 1.0);
        let ttz_gate = if p_ttz_v >= 0.45 {
            ((p_ttz_v - 0.20) / 0.80).clamp(0.15, 0.85)
        } else {
            0.0
        };
        let p_elong = (p_elong_raw * (1.0 - ttz_gate)).clamp(1e-4, 1.0);
        let p_ttz_st = if ttz_gate > 0.0 {
            (p_elong_raw.max(0.25) * ttz_gate).clamp(1e-4, 1.0)
        } else {
            1e-4
        };
        let p_div = probs[3].clamp(1e-4, 1.0);

        let mut em = [
            p_bg.ln(),
            p_pause.ln(),
            p_elong.ln(),
            p_ttz_st.ln(),
            p_div.ln(),
        ];

        for (s, slot) in em.iter_mut().enumerate().skip(1) {
            if !has_local_sig && (s == 4 || probs[0] >= 0.15 || (joint_mode && probs[0] >= 0.02)) {
                let pen = if probs[0] >= 0.15 || s == 4 { 3.0 } else { 2.0 };
                *slot -= pen;
            } else if sig > 0.05 && probs[0] < 0.85 {
                *slot += 0.3 * sig.ln_1p().min(3.0);
            }
            if s == 1 || s == 4 {
                *slot += 0.8 * (p_tss_v - 0.5).max(0.0);
            }
        }
        // Directional NDR coupling bonus rescues moderate divergent arms with real local signal,
        // without flipping unambiguous ElongatingBody bins into DivergentRegulatory.
        if ndr_b > 0.0 && has_local_sig && probs[2] < 0.55 {
            em[4] += 2.2 * ndr_b;
            em[1] += 0.9 * ndr_b;
        }
        em
    };

    let mut dp = vec![[f32::NEG_INFINITY; NUM_PAIR_STATES]; n];
    let mut back = vec![[0_u8; NUM_PAIR_STATES]; n];
    let mut pause_run_plus = [0usize; NUM_JOINT_STATES];
    let mut pause_run_minus = [0usize; NUM_JOINT_STATES];

    // Initialization at t = 0: Plus starts in 5'->3' order (prior favors Bg),
    // Minus is at its 3' end in genomic left-to-right order (uniform init, final prior favors Bg).
    let em_p0 = strand_emission(p_probs, p_tss, p_ttz, p_sig, &ndr.plus_boost, 0);
    let em_m0 = strand_emission(m_probs, m_tss, m_ttz, m_sig, &ndr.minus_boost, 0);
    for sp in 0..NUM_JOINT_STATES {
        let init_p = if sp == 0 { 0.0 } else { -2.0 };
        for sm in 0..NUM_JOINT_STATES {
            let conv = if sp == 3 && sm == 3 {
                -ndr.convergent_penalty[0]
            } else {
                0.0
            };
            dp[0][sp * NUM_JOINT_STATES + sm] = init_p + em_p0[sp] + em_m0[sm] + conv;
        }
    }
    pause_run_plus[1] = 1;
    pause_run_minus[1] = 1;

    for t in 1..n {
        let em_p = strand_emission(p_probs, p_tss, p_ttz, p_sig, &ndr.plus_boost, t);
        let em_m = strand_emission(m_probs, m_tss, m_ttz, m_sig, &ndr.minus_boost, t);

        // Build per-bin Plus transitions (5' -> 3', left -> right)
        let mut tr_p = TRANS_5TO3;
        let ptss = p_tss[t];
        let pttz = p_ttz[t];
        let p_ndr_tss = ndr.plus_tss_bonus[t];
        tr_p[0][1] += 1.5 * ptss + 1.2 * p_ndr_tss;
        tr_p[0][4] += 1.5 * ptss + 1.6 * p_ndr_tss;
        for row in tr_p.iter_mut().skip(1) {
            row[0] += 1.5 * pttz;
        }
        if pttz >= 0.25 {
            tr_p[2][3] += 1.2 * pttz;
        }
        if pause_run_plus[1] >= PAUSE_DUR_SOFT_MAX_BINS {
            let over = (pause_run_plus[1] - PAUSE_DUR_SOFT_MAX_BINS + 1) as f32;
            tr_p[1][1] -= 0.4 * over;
            if pause_run_plus[1] >= PAUSE_DUR_HARD_MAX_BINS {
                tr_p[1][1] -= 1.0 * ((pause_run_plus[1] - PAUSE_DUR_HARD_MAX_BINS + 1) as f32);
            }
        }

        // Build per-bin Minus transitions (exact time-reversal of TRANS_5TO3: 3' -> 5' left -> right)
        let mut tr_m = [[0.0_f32; NUM_JOINT_STATES]; NUM_JOINT_STATES];
        for prev in 0..NUM_JOINT_STATES {
            for curr in 0..NUM_JOINT_STATES {
                tr_m[prev][curr] = TRANS_5TO3[curr][prev];
            }
        }
        let mtss_prev = m_tss[t - 1];
        let mttz_prev = m_ttz[t - 1];
        let m_ndr_tss = ndr.minus_tss_bonus[t - 1];
        tr_m[1][0] += 1.5 * mtss_prev + 1.2 * m_ndr_tss;
        tr_m[4][0] += 1.5 * mtss_prev + 1.6 * m_ndr_tss;
        for slot in tr_m[0].iter_mut().skip(1) {
            *slot += 1.5 * mttz_prev;
        }
        if mttz_prev >= 0.25 {
            tr_m[3][2] += 1.2 * mttz_prev;
        }
        if pause_run_minus[1] >= PAUSE_DUR_SOFT_MAX_BINS {
            let over = (pause_run_minus[1] - PAUSE_DUR_SOFT_MAX_BINS + 1) as f32;
            tr_m[1][1] -= 0.4 * over;
            if pause_run_minus[1] >= PAUSE_DUR_HARD_MAX_BINS {
                tr_m[1][1] -= 1.0 * ((pause_run_minus[1] - PAUSE_DUR_HARD_MAX_BINS + 1) as f32);
            }
        }

        // Exact factored 2-step max-plus update over 25 joint states:
        // Step 1: maximize over prev_p for each (curr_p, prev_m).
        let mut mid = [[f32::NEG_INFINITY; NUM_JOINT_STATES]; NUM_JOINT_STATES];
        let mut mid_arg_p = [[0_u8; NUM_JOINT_STATES]; NUM_JOINT_STATES];
        for prev_m in 0..NUM_JOINT_STATES {
            for curr_p in 0..NUM_JOINT_STATES {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_pp = 0_u8;
                for prev_p in 0..NUM_JOINT_STATES {
                    let cand = dp[t - 1][prev_p * NUM_JOINT_STATES + prev_m] + tr_p[prev_p][curr_p];
                    if cand > best_v {
                        best_v = cand;
                        best_pp = prev_p as u8;
                    }
                }
                mid[curr_p][prev_m] = best_v;
                mid_arg_p[curr_p][prev_m] = best_pp;
            }
        }

        // Step 2: maximize over prev_m for each (curr_p, curr_m) + add joint emissions.
        let conv_pen = ndr.convergent_penalty[t];
        let mut best_p1_from_p1 = false;
        let mut best_m1_from_m1 = false;
        let mut best_p1_score = f32::NEG_INFINITY;
        let mut best_m1_score = f32::NEG_INFINITY;

        for curr_p in 0..NUM_JOINT_STATES {
            for curr_m in 0..NUM_JOINT_STATES {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_pm = 0_u8;
                for prev_m in 0..NUM_JOINT_STATES {
                    let cand = mid[curr_p][prev_m] + tr_m[prev_m][curr_m];
                    if cand > best_v {
                        best_v = cand;
                        best_pm = prev_m as u8;
                    }
                }
                let best_pp = mid_arg_p[curr_p][best_pm as usize];
                let joint_pen = if curr_p == 3 && curr_m == 3 {
                    -conv_pen
                } else {
                    0.0
                };
                let final_v = best_v + em_p[curr_p] + em_m[curr_m] + joint_pen;
                let pair_idx = curr_p * NUM_JOINT_STATES + curr_m;
                dp[t][pair_idx] = final_v;
                back[t][pair_idx] = best_pp * (NUM_JOINT_STATES as u8) + best_pm;

                if curr_p == 1 && final_v > best_p1_score {
                    best_p1_score = final_v;
                    best_p1_from_p1 = best_pp == 1;
                }
                if curr_m == 1 && final_v > best_m1_score {
                    best_m1_score = final_v;
                    best_m1_from_m1 = best_pm == 1;
                }
            }
        }

        pause_run_plus[1] = if best_p1_from_p1 {
            pause_run_plus[1] + 1
        } else {
            1
        };
        pause_run_minus[1] = if best_m1_from_m1 {
            pause_run_minus[1] + 1
        } else {
            1
        };
    }

    // Terminal prior: Minus strand ends at its 5' start in genomic left-to-right order (prior favors Bg).
    let mut best_pair = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for sp in 0..NUM_JOINT_STATES {
        for sm in 0..NUM_JOINT_STATES {
            let term_m = if sm == 0 { 0.0 } else { -2.0 };
            let idx = sp * NUM_JOINT_STATES + sm;
            let sc = dp[n - 1][idx] + term_m;
            if sc > best_score {
                best_score = sc;
                best_pair = idx;
            }
        }
    }

    let mut st_plus = vec![0_u8; n];
    let mut st_minus = vec![0_u8; n];
    let mut cur = best_pair;
    for t in (0..n).rev() {
        st_plus[t] = (cur / NUM_JOINT_STATES) as u8;
        st_minus[t] = (cur % NUM_JOINT_STATES) as u8;
        if t > 0 {
            cur = back[t][cur] as usize;
        }
    }
    (st_plus, st_minus)
}

struct JointEmittedTu {
    tu: NascentTu,
    is_unstable: bool,
    has_active_fragment_body: bool,
    tss_peak_p: f32,
    neural_conf: f32,
    max_sig: f32,
    bs: usize,
    be: usize,
    active_len: f64,
    ndr_boost_max: f32,
    is_ndr_rescued_candidate: bool,
    orig_tss: u32,
    snapped_tss_pr: f32,
}

#[allow(clippy::too_many_arguments)]
fn extract_strand_joint_tus(
    tg: &TileGroup,
    preds: &BoundaryStrandPreds,
    opp_preds: Option<&BoundaryStrandPreds>,
    calib: &CohortCalibration,
    mature_genes: &[MatureGeneRef],
    nasc_tracks_10bp: &[Vec<(u32, f32)>],
    mean_norm_sig: &[f32],
    per_track_norm_sig: &[Vec<f32>],
    states_genomic: &[u8],
    ndr_boost: &[f32],
) -> Vec<JointEmittedTu> {
    let n_bins = preds.state_probs_coarse.len();
    let m_nasc = calib.num_nascent();
    if n_bins == 0 || m_nasc == 0 {
        return Vec::new();
    }
    let bin_size = preds.bin_size.max(1);

    // Extract contiguous active segments. Only split across a contiguous
    // DivergentRegulatory <-> {PausedOnly, ElongatingBody, TtzDeceleration} switch when a
    // distinct TSS peak marks a new initiation site; otherwise keep PROMPT pause+body intact.
    let mut segs: Vec<(usize, usize, bool)> = Vec::new();
    let tss_switch_half = (30 / bin_size).max(1) as usize;
    let has_tss_at_switch = |pos: usize| -> bool {
        let lo = pos.saturating_sub(tss_switch_half);
        let hi = (pos + tss_switch_half + 1).min(n_bins);
        preds.p_tss_coarse[lo..hi].iter().any(|&p| p >= 0.45)
    };
    let mut i = 0usize;
    while i < n_bins {
        let st = JointNascentState::from_u8(states_genomic[i]);
        if !st.is_active() {
            i += 1;
            continue;
        }
        let s = i;
        let mut n_unstable = 0usize;
        let mut n_stable = 0usize;
        let mut prev_is_u = st.is_regulatory();
        while i < n_bins {
            let cur_st = JointNascentState::from_u8(states_genomic[i]);
            if !cur_st.is_active() {
                break;
            }
            let cur_is_u = cur_st.is_regulatory();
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

    let mut emitted: Vec<JointEmittedTu> = Vec::new();
    for (mut bs, mut be, is_unstable) in segs {
        if !calib.rna.is_empty() && be > bs {
            if let Some(rel_first) = mean_norm_sig[bs..be].iter().position(|&v| v > 0.0) {
                let rel_last = mean_norm_sig[bs..be]
                    .iter()
                    .rposition(|&v| v > 0.0)
                    .unwrap_or(rel_first);
                if m_nasc == 1 {
                    let new_bs = (bs + rel_first).saturating_sub(1).max(bs);
                    let new_be = (bs + rel_last + 2).min(be);
                    if new_be > new_bs {
                        bs = new_bs;
                        be = new_be;
                    }
                } else {
                    match preds.strand {
                        Strand::Plus | Strand::Unstranded => {
                            let new_bs = (bs + rel_first).saturating_sub(1).max(bs);
                            if be > new_bs {
                                bs = new_bs;
                            }
                        }
                        Strand::Minus => {
                            let new_be = (bs + rel_last + 2).min(be);
                            if new_be > bs {
                                be = new_be;
                            }
                        }
                    }
                }
            }
        }
        let len_bins = be - bs;
        if len_bins < MIN_STRONG_TU_BINS {
            continue;
        }
        let max_sig = mean_norm_sig[bs..be]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        // Only evaluate NDR rescue boost near the 5' TSS of the segment (first <= 500 bp),
        // never from an unrelated interior antisense site inside a long gene body.
        let ndr_tss_win = ((500 / bin_size).max(1) as usize).min(len_bins);
        let ndr_boost_max = match preds.strand {
            Strand::Minus => ndr_boost[be.saturating_sub(ndr_tss_win)..be]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max),
            Strand::Plus | Strand::Unstranded => ndr_boost[bs..(bs + ndr_tss_win).min(be)]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max),
        };

        if len_bins < MIN_TU_BINS
            && !(len_bins >= MIN_STRONG_TU_BINS && (max_sig >= 1.5 || ndr_boost_max >= 0.35))
        {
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
        let effective_tss_p = tss_peak_win.max(tss_peak_pm50);

        let frag_high_conf =
            mean_non_bg_p >= 0.75 || (mean_non_bg_p >= 0.60 && effective_tss_p >= 0.25);
        let ndr_rescue_eligible = ndr_boost_max >= 0.25
            && (tu_end - tu_start) <= 3_000
            && (tss_peak_pm50 >= 0.20 || pause_index >= 1.2 || mean_non_bg_p >= 0.40);

        let mut per_sample_rate = Vec::with_capacity(m_nasc);
        let mut per_sample_prob = Vec::with_capacity(m_nasc);
        let mut samples_active = 0usize;
        let mut samples_active_base = 0usize;
        let mut base_active_rate_sum = 0.0_f32;
        let mut max_sample_prob_base = 0.0_f32;
        let mut has_active_fragment_body = false;
        let mut is_body_continuation_candidate = false;

        for m in 0..m_nasc {
            let nc = &calib.nascent[m];
            let norm_m = nc.active_uq_norm.max(1e-3);
            let nf_m = nc.noise_floor.max(1e-4) as f64;

            let track_max_sig = per_track_norm_sig[m][bs..be]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max)
                .max(max_sig);
            let track_pause_idx =
                compute_tu_pause_index(&per_track_norm_sig[m][bs..be], preds.strand, bin_size)
                    .max(pause_index);
            let has_strong_initiation = mean_non_bg_p >= 0.70
                && effective_tss_p >= 0.30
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
            let base_prob = nascent_presence_prob(mean_raw, eff_nf_m, tu_bins_f);
            max_sample_prob_base = max_sample_prob_base.max(base_prob);
            if base_prob >= 0.5 {
                samples_active_base += 1;
                base_active_rate_sum += rate;
            }
            let mut prob = base_prob;

            // NDR-coupled asymmetric enhancer rescue: if coupled across a verified central NDR
            // to a strong opposite-strand arm AND clearly above background noise, evaluate with
            // the NDR-coupled initiation floor.
            if prob < 0.5 && ndr_rescue_eligible && mean_raw > 2.5 * nf_m {
                let ndr_eff_nf = (2.0 * nf_m).max(0.08 * (norm_m as f64));
                let ndr_prob = nascent_presence_prob(mean_raw, ndr_eff_nf, tu_bins_f);
                if ndr_prob >= 0.5 {
                    prob = ndr_prob;
                }
            }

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
                // Eligible ONLY to coalesce downstream of an active upstream SingleNt3Prime TU
                // across a repeat/mappability dropout (dropped if uncoalesced!).
                is_body_continuation_candidate = true;
            }

            per_sample_rate.push(rate);
            per_sample_prob.push(prob);
        }

        if samples_active == 0 && !is_body_continuation_candidate {
            continue;
        }
        let needed_ndr_for_sample = samples_active_base == 0 && samples_active > 0;
        if has_active_fragment_body && !needed_ndr_for_sample && max_sig < 1.5 && len_bins < 35 {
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
        let max_sample_prob = per_sample_prob.iter().copied().fold(0.0_f32, f32::max);
        let tss_p = if m_nasc == 1 && has_active_fragment_body {
            effective_tss_p
        } else if has_active_fragment_body {
            tss_peak_win
        } else {
            // B8a fix: ±50 bp window-pooled TSS probability for SingleNt3Prime.
            tss_peak_pm50
        };
        let base_conf =
            (0.5 * max_sample_prob_base + 0.35 * mean_non_bg_p + 0.15 * tss_p).clamp(0.0, 1.0);
        let mut conf =
            (0.5 * max_sample_prob + 0.35 * mean_non_bg_p + 0.15 * tss_p).clamp(0.0, 1.0);
        if ndr_rescue_eligible && samples_active > 0 {
            conf = (conf + 0.22 * ndr_boost_max).clamp(0.0, 0.99);
        }
        // Only mark `is_ndr_rescued_candidate` if this TU would NOT have passed on its own
        // without NDR coupling — self-sufficient TUs must NEVER be dropped if unpaired!
        let base_nascent_rate = if samples_active_base > 0 {
            base_active_rate_sum / (samples_active_base as f32)
        } else {
            0.0
        };
        let base_passes_joint = !calib.rna.is_empty()
            && m_nasc >= 2
            && samples_active_base >= 2
            && base_conf >= 0.785
            && (effective_tss_p >= 0.25 || base_nascent_rate >= 0.65);
        let is_ndr_rescued_candidate =
            samples_active_base == 0 || (base_conf < MIN_EMIT_TU_CONF && !base_passes_joint);
        if samples_active > 0 && conf < MIN_PRE_COALESCE_CONF {
            continue;
        }

        let is_paused_only = detect_paused_only(
            preds.strand,
            bs,
            be,
            bin_size,
            states_genomic,
            mean_norm_sig,
            pause_index,
            is_unstable,
        );
        let ttz_start = detect_ttz_start(preds, bs, be, states_genomic);

        emitted.push(JointEmittedTu {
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
                ndr_meta: Some(NdrTuMeta {
                    ndr_center: None,
                    ndr_width: 0,
                    is_paused_only,
                    ttz_start,
                    paired_arm_id: None,
                    symmetry_score: 0.0,
                }),
            },
            is_unstable,
            has_active_fragment_body,
            tss_peak_p: effective_tss_p,
            neural_conf: (0.35 * mean_non_bg_p + 0.15 * tss_p),
            max_sig,
            bs,
            be,
            active_len: (tu_end - tu_start) as f64,
            ndr_boost_max,
            is_ndr_rescued_candidate,
            orig_tss: match preds.strand {
                Strand::Plus | Strand::Unstranded => tu_start,
                Strand::Minus => tu_end,
            },
            snapped_tss_pr: 0.0,
        });
    }

    // Post-Viterbi gap coalescing:
    // - FragmentBody: up to 3,000 bp (vetoed by tandem TTZ+TSS >= 0.65 or opposite-strand TSS)
    // - SingleNt3Prime (B8a): up to 1,500 bp across zero-signal repeat/mappability dropouts
    //   (strictly vetoed by downstream TSS peak >= 0.35, crisp downstream pause spike,
    //    strong TTZ >= 0.55, or opposite-strand TSS so adjacent PRO-cap starts are never merged).
    if emitted.len() >= 2 {
        let mut coalesced: Vec<JointEmittedTu> = Vec::with_capacity(emitted.len());
        for curr in emitted {
            let should_merge = if let Some(prev) = coalesced.last() {
                let both_frag = prev.has_active_fragment_body && curr.has_active_fragment_body;
                let max_gap_bp: u32 = if both_frag { 3_000 } else { 1_500 };
                let tandem_thresh: f32 = if both_frag { 0.65 } else { 0.55 };
                let gap_bp = curr.tu.start.saturating_sub(prev.tu.end);

                // Ensure any body-continuation-only (samples_active == 0) chunk can ONLY attach
                // downstream of an active 5' upstream chunk on the same strand.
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
                let (down_tss_peak_p, down_pause_idx, down_max_sig, down_ndr_boost, down_act) =
                    match preds.strand {
                        Strand::Minus => (
                            prev.tss_peak_p,
                            prev.tu.pause_index,
                            prev.max_sig,
                            prev.ndr_boost_max,
                            prev.tu.samples_active,
                        ),
                        Strand::Plus | Strand::Unstranded => (
                            curr.tss_peak_p,
                            curr.tu.pause_index,
                            curr.max_sig,
                            curr.ndr_boost_max,
                            curr.tu.samples_active,
                        ),
                    };
                let split_for_tandem = if both_frag {
                    (has_ttz_in_gap && down_tss_peak_p >= tandem_thresh)
                        || (m_nasc >= 2
                            && down_act > 0
                            && (down_tss_peak_p >= 0.42 || down_ndr_boost >= 0.25))
                } else {
                    // For SingleNt3Prime (PRO-seq), a crisp downstream TSS, divergent NDR initiation
                    // (multi-sample), or promoter pause spike marks a distinct initiation site.
                    down_tss_peak_p >= 0.35
                        || (down_pause_idx >= 2.5 && down_max_sig >= 1.5)
                        || (m_nasc >= 2 && down_act > 0 && down_ndr_boost >= 0.25)
                        || has_ttz_in_gap
                };

                let crosses_same_mature_boundary = !mature_genes.is_empty()
                    && !both_frag
                    && mature_genes.iter().any(|g| {
                        g.chrom_id == tg.chrom_id
                            && g.strand == preds.strand
                            && ((prev.tu.end <= g.start.saturating_add(300)
                                && curr.tu.end > g.start.saturating_add(500))
                                || (prev.tu.start < g.end.saturating_sub(500)
                                    && curr.tu.start.saturating_add(300) >= g.end))
                    });
                let crosses_opp_mature_tss = mature_genes.iter().any(|g| {
                    g.chrom_id == tg.chrom_id
                        && g.strand == preds.strand.flip()
                        && g.tss >= prev.tu.end.saturating_sub(200)
                        && g.tss <= curr.tu.start.saturating_add(200)
                });
                let opp_tss_thresh = if both_frag { 0.55 } else { 0.45 };
                let crosses_opp_pred_tss = opp_preds.is_some_and(|op| {
                    has_opp_tss_peak_in_span(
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
                    && !crosses_same_mature_boundary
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
                prev.neural_conf = prev.neural_conf.max(curr.neural_conf);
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
                prev.ndr_boost_max = prev.ndr_boost_max.max(curr.ndr_boost_max);
                prev.is_ndr_rescued_candidate &= curr.is_ndr_rescued_candidate;
                prev.has_active_fragment_body |= curr.has_active_fragment_body;
                prev.tu.pause_index = compute_tu_pause_index(
                    &mean_norm_sig[prev.bs..prev.be],
                    preds.strand,
                    bin_size,
                );
                if prev.tu.end - prev.tu.start >= 1_000 {
                    prev.is_unstable = false;
                }
                if let Some(ref mut meta) = prev.tu.ndr_meta {
                    meta.is_paused_only = detect_paused_only(
                        preds.strand,
                        prev.bs,
                        prev.be,
                        bin_size,
                        states_genomic,
                        mean_norm_sig,
                        prev.tu.pause_index,
                        prev.is_unstable,
                    );
                    meta.ttz_start = detect_ttz_start(preds, prev.bs, prev.be, states_genomic);
                }
            } else {
                coalesced.push(curr);
            }
        }
        emitted = coalesced;
    }

    // Refine 5' TSS boundaries against 1-bp `preds.refined_tss` peaks (with coarse `p_tss_coarse`
    // fallback for FragmentBody GRO-seq) so slight quantization misses still anchor on the true TSS.
    // Skip for N=1 joint mode (RNA-conditioned refined_tss can pull enhancer TSS into mature exons).
    if !emitted.is_empty() && (calib.rna.is_empty() || m_nasc >= 2) {
        let mut sorted_tss = preds.refined_tss.clone();
        sorted_tss.sort_unstable_by_key(|&(p, _)| p);
        for item in &mut emitted {
            if item.tu.samples_active == 0 {
                continue;
            }
            let ext_thresh = if item.has_active_fragment_body {
                0.32
            } else {
                0.50
            };
            let in_thresh = 0.60;
            let len_bp = item.tu.end.saturating_sub(item.tu.start);
            match preds.strand {
                Strand::Plus | Strand::Unstranded => {
                    let orig = item.tu.start;
                    item.orig_tss = orig;
                    let has_tss_at_orig = if !item.has_active_fragment_body {
                        let at_lo = orig.saturating_sub(50);
                        let at_hi = orig.saturating_add(80).min(item.tu.end);
                        let i_at = sorted_tss.partition_point(|&(p, _)| p < at_lo);
                        sorted_tss[i_at..]
                            .iter()
                            .take_while(|&&(p, _)| p <= at_hi)
                            .any(|&(_, pr)| pr >= 0.45)
                    } else {
                        true
                    };
                    let look_up = if has_tss_at_orig { 120 } else { 320 };
                    let lo = orig.saturating_sub(look_up);
                    let hi = orig.saturating_add(80).min(item.tu.end);
                    let i0 = sorted_tss.partition_point(|&(p, _)| p < lo);
                    let mut best_ext: Option<(u32, f32)> = None;
                    for &(p, pr) in &sorted_tss[i0..] {
                        if p > hi {
                            break;
                        }
                        if pr >= ext_thresh && p < orig && best_ext.is_none_or(|b| pr > b.1) {
                            best_ext = Some((p, pr));
                        }
                    }
                    if let Some((p, pr)) = best_ext {
                        item.tu.start = p.saturating_sub(20).max(preds.start);
                        item.snapped_tss_pr = pr;
                    } else if item.has_active_fragment_body || !has_tss_at_orig {
                        let b_orig = ((orig.saturating_sub(preds.start)) / bin_size) as usize;
                        let coarse_up = if has_tss_at_orig { 80 } else { 320 };
                        let b_lo = b_orig.saturating_sub((coarse_up / bin_size) as usize);
                        let c_thresh = if item.has_active_fragment_body {
                            0.35
                        } else {
                            0.40
                        };
                        let mut best_c: Option<(usize, f32)> = None;
                        for (bi, &pr) in preds
                            .p_tss_coarse
                            .iter()
                            .enumerate()
                            .take(b_orig)
                            .skip(b_lo)
                        {
                            if pr >= c_thresh && best_c.is_none_or(|b| pr > b.1) {
                                best_c = Some((bi, pr));
                            }
                        }
                        if let Some((bi, pr)) = best_c {
                            let p = preds.start + (bi as u32) * bin_size;
                            item.tu.start = p.saturating_sub(20).max(preds.start);
                            item.snapped_tss_pr = pr;
                        }
                    }
                    if item.tu.start == orig && len_bp >= 450 {
                        let in_lo = orig.saturating_add(120);
                        let in_hi = orig
                            .saturating_add(650)
                            .min(item.tu.end.saturating_sub(180));
                        if in_lo < in_hi {
                            let i1 = sorted_tss.partition_point(|&(p, _)| p < in_lo);
                            let mut best_in: Option<(u32, f32)> = None;
                            for &(p, pr) in &sorted_tss[i1..] {
                                if p > in_hi {
                                    break;
                                }
                                if pr >= in_thresh && best_in.is_none_or(|b| pr > b.1) {
                                    best_in = Some((p, pr));
                                }
                            }
                            if let Some((p, _)) = best_in {
                                let b_orig =
                                    ((orig.saturating_sub(preds.start)) / bin_size) as usize;
                                let b_p = ((p.saturating_sub(preds.start)) / bin_size) as usize;
                                if b_p > b_orig + 2 && b_p < n_bins {
                                    let pre_max = mean_norm_sig[b_orig..b_p]
                                        .iter()
                                        .copied()
                                        .fold(0.0_f32, f32::max);
                                    let at_hi = (b_p + 10).min(n_bins);
                                    let at_max = mean_norm_sig[b_p..at_hi]
                                        .iter()
                                        .copied()
                                        .fold(0.0_f32, f32::max);
                                    if pre_max <= 0.25 * at_max {
                                        item.tu.start = p.saturating_sub(20).max(orig);
                                        item.snapped_tss_pr = 1.0;
                                    }
                                }
                            }
                        }
                    }
                }
                Strand::Minus => {
                    let orig = item.tu.end;
                    item.orig_tss = orig;
                    let has_tss_at_orig = if !item.has_active_fragment_body {
                        let at_lo = orig.saturating_sub(80).max(item.tu.start);
                        let at_hi = orig.saturating_add(50);
                        let i_at = sorted_tss.partition_point(|&(p, _)| p < at_lo);
                        sorted_tss[i_at..]
                            .iter()
                            .take_while(|&&(p, _)| p <= at_hi)
                            .any(|&(_, pr)| pr >= 0.45)
                    } else {
                        true
                    };
                    let look_up = if has_tss_at_orig { 120 } else { 320 };
                    let lo = orig.saturating_sub(80).max(item.tu.start);
                    let hi = orig.saturating_add(look_up);
                    let i0 = sorted_tss.partition_point(|&(p, _)| p < lo);
                    let mut best_ext: Option<(u32, f32)> = None;
                    for &(p, pr) in &sorted_tss[i0..] {
                        if p > hi {
                            break;
                        }
                        if pr >= ext_thresh && p > orig && best_ext.is_none_or(|b| pr > b.1) {
                            best_ext = Some((p, pr));
                        }
                    }
                    if let Some((p, pr)) = best_ext {
                        item.tu.end = p.saturating_add(20).min(preds.end);
                        item.snapped_tss_pr = pr;
                    } else if item.has_active_fragment_body || !has_tss_at_orig {
                        let b_orig = ((orig.saturating_sub(preds.start)) / bin_size)
                            .min(n_bins as u32) as usize;
                        let coarse_up = if has_tss_at_orig { 80 } else { 320 };
                        let b_hi = (b_orig + (coarse_up / bin_size) as usize + 1).min(n_bins);
                        let c_thresh = if item.has_active_fragment_body {
                            0.35
                        } else {
                            0.40
                        };
                        let mut best_c: Option<(usize, f32)> = None;
                        for (bi, &pr) in preds
                            .p_tss_coarse
                            .iter()
                            .enumerate()
                            .take(b_hi)
                            .skip(b_orig)
                        {
                            if pr >= c_thresh && best_c.is_none_or(|b| pr > b.1) {
                                best_c = Some((bi, pr));
                            }
                        }
                        if let Some((bi, pr)) = best_c {
                            let p = (preds.start + (bi as u32 + 1) * bin_size).min(preds.end);
                            item.tu.end = p.saturating_add(20).min(preds.end);
                            item.snapped_tss_pr = pr;
                        }
                    }
                    if item.tu.end == orig && len_bp >= 450 {
                        let in_lo = item
                            .tu
                            .start
                            .saturating_add(180)
                            .max(orig.saturating_sub(650));
                        let in_hi = orig.saturating_sub(120);
                        if in_lo < in_hi {
                            let i1 = sorted_tss.partition_point(|&(p, _)| p < in_lo);
                            let mut best_in: Option<(u32, f32)> = None;
                            for &(p, pr) in &sorted_tss[i1..] {
                                if p > in_hi {
                                    break;
                                }
                                if pr >= in_thresh && best_in.is_none_or(|b| pr > b.1) {
                                    best_in = Some((p, pr));
                                }
                            }
                            if let Some((p, _)) = best_in {
                                let b_orig = ((orig.saturating_sub(preds.start)) / bin_size)
                                    .min(n_bins as u32)
                                    as usize;
                                let b_p = ((p.saturating_sub(preds.start)) / bin_size)
                                    .min(n_bins as u32)
                                    as usize;
                                if b_orig > b_p + 2 && b_p >= 10 {
                                    let pre_max = mean_norm_sig[b_p..b_orig]
                                        .iter()
                                        .copied()
                                        .fold(0.0_f32, f32::max);
                                    let at_lo = b_p.saturating_sub(10);
                                    let at_max = mean_norm_sig[at_lo..b_p]
                                        .iter()
                                        .copied()
                                        .fold(0.0_f32, f32::max);
                                    if pre_max <= 0.25 * at_max {
                                        item.tu.end = p.saturating_add(20).min(orig);
                                        item.snapped_tss_pr = 1.0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let overlaps_same_mature = |tu: &NascentTu| -> bool {
        let tu_len = tu.end.saturating_sub(tu.start).max(1);
        !mature_genes.is_empty()
            && mature_genes.iter().any(|g| {
                if g.chrom_id == tu.chrom_id && g.strand == tu.strand {
                    let ov = g.end.min(tu.end).saturating_sub(g.start.max(tu.start));
                    ov * 4 >= tu_len
                } else {
                    false
                }
            })
    };

    if m_nasc == 1 {
        emitted.retain(|e| {
            if e.tu.samples_active == 0 {
                return false;
            }
            if calib.rna.is_empty() {
                if e.tu.conf < MIN_EMIT_TU_CONF {
                    return false;
                }
                if !e.is_unstable && !e.is_ndr_rescued_candidate && e.tu.nascent_rate < 0.35 {
                    return false;
                }
                if e.has_active_fragment_body && !e.is_unstable {
                    let is_paused = e.tu.ndr_meta.as_ref().is_some_and(|m| m.is_paused_only);
                    if !is_paused && e.tu.end.saturating_sub(e.tu.start) < 350 {
                        return false;
                    }
                }
                true
            } else {
                e.tu.conf >= 0.835
                    || (e.tu.conf >= MIN_EMIT_TU_CONF
                        && e.tss_peak_p >= 0.35
                        && !e.is_ndr_rescued_candidate)
            }
        });
    } else if calib.rna.is_empty() {
        emitted.retain(|e| e.tu.samples_active > 0 && e.tu.conf >= MIN_EMIT_TU_CONF);
    } else {
        emitted.retain(|e| {
            e.tu.samples_active > 0
                && if overlaps_same_mature(&e.tu) {
                    e.tu.conf >= 0.835
                        || (e.tu.conf >= MIN_EMIT_TU_CONF
                            && e.tss_peak_p >= 0.35
                            && !e.is_ndr_rescued_candidate)
                } else {
                    e.tu.conf >= MIN_EMIT_TU_CONF
                        || (e.tu.conf >= 0.785
                            && e.tu.samples_active >= 2
                            && (e.tss_peak_p >= 0.25 || e.tu.nascent_rate >= 0.65))
                }
        });
    }
    emitted
}

/// Pairs opposite-strand divergent TUs across shared central NDRs, populates `ndr_center`,
/// `ndr_width`, `paired_arm_id`, and `symmetry_score`, and verifies that any NDR-rescued
/// moderate arm actually has a surviving high-confidence opposite-strand NDR partner.
fn apply_ndr_pairing_and_filter(items: &mut Vec<JointEmittedTu>) {
    let n = items.len();
    if n == 0 {
        return;
    }

    // Build sorted Minus TSS index for O(T log T) divergent partner lookup.
    let mut minus_by_tss: Vec<(usize, u32, usize)> = items
        .iter()
        .enumerate()
        .filter(|(_, e)| e.tu.strand == Strand::Minus)
        .map(|(idx, e)| (e.tu.chrom_id, e.tu.end, idx))
        .collect();
    minus_by_tss.sort_unstable();

    #[derive(Clone, Copy)]
    struct NdrPartnerMatch {
        partner_idx: usize,
        dist: u32,
        ndr_center: u32,
        ndr_width: u32,
        sym: f32,
    }
    let mut best_partner: Vec<Option<NdrPartnerMatch>> = vec![None; n];

    for (i, plus_item) in items.iter().enumerate() {
        if plus_item.tu.strand != Strand::Plus {
            continue;
        }
        let plus_tss = plus_item.tu.start;
        let lo = plus_tss.saturating_sub(NDR_PAIR_MAX_DIST_BP);
        let hi = plus_tss.saturating_add(NDR_PAIR_OVERLAP_TOL_BP);
        let start_idx =
            minus_by_tss.partition_point(|&(c, mt, _)| (c, mt) < (plus_item.tu.chrom_id, lo));

        for &(c, minus_tss, j) in &minus_by_tss[start_idx..] {
            if c != plus_item.tu.chrom_id || minus_tss > hi {
                break;
            }
            let minus_item = &items[j];
            // Verify head-to-head orientation (not convergent overlapping tails!).
            if minus_item.tu.start >= plus_item.tu.start {
                continue;
            }
            let dist = plus_tss.abs_diff(minus_tss);
            let ndr_center = (((minus_tss as u64) + (plus_tss as u64)) / 2) as u32;
            let ndr_width = plus_tss.saturating_sub(minus_tss);
            let r_p = plus_item.tu.nascent_rate.max(0.0);
            let r_m = minus_item.tu.nascent_rate.max(0.0);
            let sym = if r_p.max(r_m) > 0.0 {
                (r_p.min(r_m) / r_p.max(r_m)).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let update_i = best_partner[i].is_none_or(|m| dist < m.dist);
            if update_i {
                best_partner[i] = Some(NdrPartnerMatch {
                    partner_idx: j,
                    dist,
                    ndr_center,
                    ndr_width,
                    sym,
                });
            }
            let update_j = best_partner[j].is_none_or(|m| dist < m.dist);
            if update_j {
                best_partner[j] = Some(NdrPartnerMatch {
                    partner_idx: i,
                    dist,
                    ndr_center,
                    ndr_width,
                    sym,
                });
            }
        }
    }

    // Populate NdrTuMeta fields for all paired arms.
    let arm_keys: Vec<String> = items
        .iter()
        .map(|e| {
            format!(
                "ARM_{}_{}_{}_{}",
                e.tu.chrom_id,
                e.tu.start,
                e.tu.end,
                e.tu.strand.to_gtf_char()
            )
        })
        .collect();

    let mut keep = vec![true; n];
    for i in 0..n {
        if let Some(m) = best_partner[i] {
            if let Some(ref mut meta) = items[i].tu.ndr_meta {
                meta.ndr_center = Some(m.ndr_center);
                meta.ndr_width = m.ndr_width;
                meta.paired_arm_id = Some(arm_keys[m.partner_idx].clone());
                meta.symmetry_score = m.sym;
            }
        } else if items[i].is_ndr_rescued_candidate {
            // An arm that ONLY survived due to NDR coupling MUST have a surviving opposite partner!
            keep[i] = false;
        }
    }

    let mut idx = 0usize;
    items.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

#[allow(clippy::too_many_arguments)]
fn detect_paused_only(
    strand: Strand,
    bs: usize,
    be: usize,
    bin_size: u32,
    states_genomic: &[u8],
    mean_norm_sig: &[f32],
    pause_index: f32,
    is_unstable: bool,
) -> bool {
    if is_unstable || be <= bs {
        return false;
    }
    let tu_len_bp = ((be - bs) as u32) * bin_size;
    if tu_len_bp > 600 {
        return false;
    }

    let mut n_paused = 0usize;
    let mut n_elong = 0usize;
    for &st in &states_genomic[bs..be] {
        match JointNascentState::from_u8(st) {
            JointNascentState::PausedOnly => n_paused += 1,
            JointNascentState::ElongatingBody => n_elong += 1,
            _ => {}
        }
    }
    let total_active = (n_paused + n_elong).max(1);
    let paused_frac = (n_paused as f32) / (total_active as f32);

    // Check downstream elongation signal past +500 bp from TSS ([+500, +1500 bp]).
    let n = mean_norm_sig.len();
    let off_500 = (500 / bin_size).max(1) as usize;
    let off_1500 = (1500 / bin_size).max(1) as usize;
    let peak_bins = ((250 / bin_size).max(1) as usize).min(be - bs);

    let (peak_mean, down_mean) = match strand {
        Strand::Minus => {
            let pk_s = be.saturating_sub(peak_bins);
            let pk = slice_mean(&mean_norm_sig[pk_s..be]);
            let d_hi = be.saturating_sub(off_500);
            let d_lo = be.saturating_sub(off_1500);
            let dn = if d_hi > d_lo {
                slice_mean(&mean_norm_sig[d_lo..d_hi])
            } else {
                0.0
            };
            (pk, dn)
        }
        Strand::Plus | Strand::Unstranded => {
            let pk_e = (bs + peak_bins).min(be);
            let pk = slice_mean(&mean_norm_sig[bs..pk_e]);
            let d_lo = (bs + off_500).min(n);
            let d_hi = (bs + off_1500).min(n);
            let dn = if d_hi > d_lo {
                slice_mean(&mean_norm_sig[d_lo..d_hi])
            } else {
                0.0
            };
            (pk, dn)
        }
    };

    let near_zero_downstream = peak_mean > 0.0 && down_mean <= 0.12 * peak_mean;
    near_zero_downstream && (paused_frac >= 0.55 || (tu_len_bp <= 500 && pause_index >= 2.5))
}

fn detect_ttz_start(
    preds: &BoundaryStrandPreds,
    bs: usize,
    be: usize,
    states_genomic: &[u8],
) -> Option<u32> {
    if be <= bs {
        return None;
    }
    let bin_size = preds.bin_size.max(1);
    let n = preds.p_ttz_coarse.len();

    match preds.strand {
        Strand::Plus | Strand::Unstranded => {
            // 1. Prefer explicit 5-state TtzDeceleration onset at the 3' tail.
            if let Some(rel) = states_genomic[bs..be]
                .iter()
                .position(|&s| s == JointNascentState::TtzDeceleration as u8)
            {
                return Some(preds.start + ((bs + rel) as u32) * bin_size);
            }
            // 2. Fallback: onset of p_ttz >= 0.25 near the 3' end of the TU.
            let look_back = (300 / bin_size) as usize;
            let look_fwd = (300 / bin_size) as usize;
            let lo = be.saturating_sub(look_back).max(bs);
            let hi = (be + look_fwd).min(n);
            (lo..hi)
                .find(|&bi| preds.p_ttz_coarse[bi] >= 0.25)
                .map(|bi| preds.start + (bi as u32) * bin_size)
        }
        Strand::Minus => {
            // On Minus strand (3' end is on the left), ttz_start is the 5'-most (rightmost) edge of TTZ.
            if let Some(rel) = states_genomic[bs..be]
                .iter()
                .rposition(|&s| s == JointNascentState::TtzDeceleration as u8)
            {
                return Some(preds.start + ((bs + rel + 1) as u32) * bin_size);
            }
            let look_back = (300 / bin_size) as usize;
            let look_fwd = (300 / bin_size) as usize;
            let lo = bs.saturating_sub(look_fwd);
            let hi = (bs + look_back).min(be).min(n);
            (lo..hi)
                .rev()
                .find(|&bi| preds.p_ttz_coarse[bi] >= 0.25)
                .map(|bi| preds.start + ((bi + 1) as u32) * bin_size)
        }
    }
}

#[inline]
fn slice_mean(s: &[f32]) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    s.iter().sum::<f32>() / (s.len() as f32)
}

fn has_opp_tss_peak_in_span(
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

#[allow(clippy::too_many_arguments)]
fn find_joint_active_windows(
    grid_start: u32,
    n_grid: usize,
    bin_size: u32,
    plus: Option<&BoundaryStrandPreds>,
    minus: Option<&BoundaryStrandPreds>,
    plus_sig: Option<&[f32]>,
    minus_sig: Option<&[f32]>,
) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = Vec::new();

    let mut collect_strand = |preds: &BoundaryStrandPreds, sig: &[f32]| {
        let mut i = 0usize;
        let len = preds.state_probs_coarse.len();
        while i < len {
            let active = preds.state_probs_coarse[i][0] < 0.90
                || preds.p_tss_coarse[i] >= 0.15
                || preds.p_ttz_coarse[i] >= 0.15
                || sig[i] > 0.0;
            if !active {
                i += 1;
                continue;
            }
            let s = i;
            while i < len
                && (preds.state_probs_coarse[i][0] < 0.90
                    || preds.p_tss_coarse[i] >= 0.15
                    || preds.p_ttz_coarse[i] >= 0.15
                    || sig[i] > 0.0)
            {
                i += 1;
            }
            let gs = ((preds.start + (s as u32) * bin_size).saturating_sub(grid_start) / bin_size)
                as usize;
            let ge = ((preds.start + (i as u32) * bin_size).saturating_sub(grid_start) / bin_size)
                as usize;
            let ps = gs.saturating_sub(ACTIVE_WIN_PAD_BINS);
            let pe = (ge + ACTIVE_WIN_PAD_BINS).min(n_grid);
            if ps < pe {
                intervals.push((ps, pe));
            }
        }
    };

    if let (Some(p), Some(ps)) = (plus, plus_sig) {
        collect_strand(p, ps);
    }
    if let (Some(m), Some(ms)) = (minus, minus_sig) {
        collect_strand(m, ms);
    }

    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + ACTIVE_WIN_MERGE_BINS {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

#[allow(clippy::too_many_arguments)]
fn copy_strand_window(
    preds: &BoundaryStrandPreds,
    sig: &[f32],
    w_start: u32,
    bin_size: u32,
    dst_probs: &mut [[f32; 4]],
    dst_tss: &mut [f32],
    dst_ttz: &mut [f32],
    dst_sig: &mut [f32],
) {
    let w_len = dst_probs.len();
    let p_len = preds.state_probs_coarse.len();
    for k in 0..w_len {
        let pos = w_start + (k as u32) * bin_size;
        if pos >= preds.start && pos < preds.end {
            let bi = ((pos - preds.start) / bin_size) as usize;
            if bi < p_len {
                dst_probs[k] = preds.state_probs_coarse[bi];
                dst_tss[k] = preds.p_tss_coarse[bi];
                dst_ttz[k] = preds.p_ttz_coarse[bi];
                dst_sig[k] = sig[bi];
            }
        }
    }
}

fn scatter_strand_window(
    preds: &BoundaryStrandPreds,
    w_start: u32,
    bin_size: u32,
    src_st: &[u8],
    src_boost: &[f32],
    dst_st: &mut [u8],
    dst_boost: &mut [f32],
) {
    let p_len = dst_st.len();
    for (k, (&st, &bo)) in src_st.iter().zip(src_boost.iter()).enumerate() {
        let pos = w_start + (k as u32) * bin_size;
        if pos >= preds.start && pos < preds.end {
            let bi = ((pos - preds.start) / bin_size) as usize;
            if bi < p_len {
                dst_st[bi] = st;
                dst_boost[bi] = dst_boost[bi].max(bo);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::hsmm::decode_single_strand_nascent_tus;
    use crate::sketch::{NascentTileBuilder, SketchStore};
    use crate::types::{ChromRegistry, NascentCalibration, NascentPolarity};

    type JointSegSpec = (u32, u32, [f32; 4], Option<(u32, f32)>, Option<(u32, f32)>);

    fn make_preds(
        strand: Strand,
        start: u32,
        end: u32,
        segs: &[JointSegSpec],
    ) -> BoundaryStrandPreds {
        let n_bins = ((end - start) / 10) as usize;
        let mut states = vec![[0.95, 0.02, 0.02, 0.01]; n_bins];
        let mut p_tss = vec![0.02; n_bins];
        let mut p_ttz = vec![0.0; n_bins];
        for &(s, e, st, tss_opt, ttz_opt) in segs {
            let bs = ((s.saturating_sub(start)) / 10) as usize;
            let be = (((e.saturating_sub(start)) / 10) as usize).min(n_bins);
            for slot in &mut states[bs..be] {
                *slot = st;
            }
            if let Some((tp, pr)) = tss_opt {
                let tb = ((tp.saturating_sub(start)) / 10) as usize;
                if tb < n_bins {
                    p_tss[tb] = pr;
                }
            }
            if let Some((zp, pr)) = ttz_opt {
                let zb = ((zp.saturating_sub(start)) / 10) as usize;
                if zb < n_bins {
                    p_ttz[zb] = pr;
                }
            }
        }
        BoundaryStrandPreds {
            strand,
            start,
            end,
            bin_size: 10,
            p_tss_coarse: p_tss,
            p_tes_coarse: vec![0.0; n_bins],
            p_ttz_coarse: p_ttz,
            p_split_coarse: vec![0.0; n_bins],
            state_probs_coarse: states,
            refined_tss: Vec::new(),
            refined_tes: Vec::new(),
            refined_split: Vec::new(),
        }
    }

    #[test]
    fn joint_two_strand_ndr_rescues_asymmetric_bidirectional_enhancer_missed_by_single_strand() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 40_000);
        let mut store = SketchStore::new(0, 1).unwrap();
        store.register_chrom_lengths(&reg);

        let mut nasc = NascentTileBuilder::new(0);
        // Strong Plus arm at [20_600, 21_400): strong pause peak + body
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 20_600, 20_750, 5.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 20_750, 21_400, 2.0);
        // Central NDR valley [20_400, 20_600) has zero signal (200 bp NDR)
        // Moderate asymmetric Minus arm at [19_800, 20_400): rate 0.34 (below uncoupled 0.28*uq prob gate
        // and uncertain state_probs p_bg=0.52 > p_div=0.35 -> independent single-strand decoding misses it!)
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 19_800, 20_400, 0.34);

        // Negative control: true unidirectional Plus enhancer at [5_000, 5_800) with ZERO Minus signal
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_000, 5_150, 4.5);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_150, 5_800, 1.8);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            noise_floor: 0.02,
            active_uq_norm: 1.0,
            total_signal: 5000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let boundary = BoundaryOutput {
            plus: Some(make_preds(
                Strand::Plus,
                0,
                25_000,
                &[
                    (
                        5_000,
                        5_800,
                        [0.04, 0.20, 0.10, 0.66],
                        Some((5_010, 0.85)),
                        None,
                    ),
                    (
                        20_600,
                        21_400,
                        [0.04, 0.20, 0.10, 0.66],
                        Some((20_610, 0.85)),
                        None,
                    ),
                ],
            )),
            minus: Some(make_preds(
                Strand::Minus,
                0,
                25_000,
                &[(
                    19_800,
                    20_400,
                    [0.52, 0.08, 0.05, 0.35],
                    Some((20_380, 0.32)),
                    None,
                )],
            )),
            ..Default::default()
        };

        // 1. Independent single-strand decoding misses the moderate asymmetric Minus arm!
        let single = decode_single_strand_nascent_tus(&tg, &calib, &boundary, &[]);
        assert!(
            !single
                .iter()
                .any(|t| t.strand == Strand::Minus && t.start >= 19_700 && t.end <= 20_500),
            "single-strand decoding should miss the weak asymmetric arm; got {single:?}"
        );

        // 2. Joint two-strand NDR-aware HSMM rescues the asymmetric Minus arm!
        let joint = decode_joint_two_strand_hsmm(&tg, &calib, &boundary, &[]);
        let rescued_minus = joint
            .iter()
            .find(|t| t.strand == Strand::Minus && t.start >= 19_750 && t.end <= 20_450)
            .expect("joint NDR HSMM must rescue the moderate asymmetric Minus enhancer arm");
        let strong_plus = joint
            .iter()
            .find(|t| t.strand == Strand::Plus && t.start >= 20_550 && t.end <= 21_450)
            .expect("strong Plus enhancer arm must be present");

        assert_eq!(rescued_minus.tu_class, TuClass::BidirectionalErna);
        assert_eq!(strong_plus.tu_class, TuClass::BidirectionalErna);

        let m_meta = rescued_minus.ndr_meta.as_ref().expect("minus ndr_meta");
        let p_meta = strong_plus.ndr_meta.as_ref().expect("plus ndr_meta");
        assert!(
            m_meta
                .ndr_center
                .is_some_and(|c| (20_450..=20_550).contains(&c)),
            "expected ndr_center ~20500, got {:?}",
            m_meta.ndr_center
        );
        assert_eq!(m_meta.ndr_center, p_meta.ndr_center);
        assert!(
            (150..=250).contains(&m_meta.ndr_width),
            "expected ndr_width ~200, got {}",
            m_meta.ndr_width
        );
        assert!(m_meta.paired_arm_id.is_some());
        assert!(p_meta.paired_arm_id.is_some());
        assert!(
            m_meta.symmetry_score > 0.0 && m_meta.symmetry_score < 0.5,
            "expected asymmetric symmetry_score in (0, 0.5), got {}",
            m_meta.symmetry_score
        );

        // Unidirectional enhancer at [5000, 5800) must NOT fabricate a phantom Minus arm!
        assert!(
            !joint
                .iter()
                .any(|t| t.strand == Strand::Minus && t.start < 6_000),
            "must not hallucinate opposite arm on zero-signal unidirectional enhancer; got {joint:?}"
        );
        let uni = joint
            .iter()
            .find(|t| t.strand == Strand::Plus && t.start == 5_000)
            .unwrap();
        assert_eq!(uni.tu_class, TuClass::UnidirectionalErna);
    }

    #[test]
    fn joint_hsmm_detects_paused_only_promoter_ttz_deceleration_and_rejects_convergent_tails() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(0, 1).unwrap();
        store.register_chrom_lengths(&reg);

        let mut nasc = NascentTileBuilder::new(0);
        // 1. Paused-only abortive promoter on Plus [2_000, 2_250): sharp initiation peak, ZERO signal past +500 bp
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 2_000, 2_250, 5.5);

        // 2. Productively elongating gene body on Plus [10_000, 15_000) with 3' TTZ deceleration [14_200, 15_000)
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 10_000, 10_180, 6.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 10_180, 14_200, 2.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 14_200, 15_000, 1.0);

        // 3. Convergent overlapping gene tail on Minus [14_800, 19_500) (TSS at 19_500, 3' tail at 14_800)
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 19_320, 19_500, 6.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 15_600, 19_320, 2.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 14_800, 15_600, 1.0);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            noise_floor: 0.02,
            active_uq_norm: 1.0,
            total_signal: 5000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let mut plus_preds = make_preds(
            Strand::Plus,
            0,
            25_000,
            &[
                (
                    2_000,
                    2_250,
                    [0.03, 0.90, 0.05, 0.02],
                    Some((2_020, 0.90)),
                    None,
                ),
                (
                    10_000,
                    10_180,
                    [0.02, 0.88, 0.08, 0.02],
                    Some((10_010, 0.92)),
                    None,
                ),
                (10_180, 15_000, [0.02, 0.04, 0.92, 0.02], None, None),
            ],
        );
        plus_preds.p_ttz_coarse[1420..1500].fill(0.75);

        let mut minus_preds = make_preds(
            Strand::Minus,
            0,
            25_000,
            &[
                (
                    19_320,
                    19_500,
                    [0.02, 0.88, 0.08, 0.02],
                    Some((19_480, 0.92)),
                    None,
                ),
                (14_800, 19_320, [0.02, 0.04, 0.92, 0.02], None, None),
            ],
        );
        minus_preds.p_ttz_coarse[1480..1560].fill(0.75);

        let boundary = BoundaryOutput {
            plus: Some(plus_preds),
            minus: Some(minus_preds),
            ..Default::default()
        };

        let tus = decode_joint_two_strand_hsmm(&tg, &calib, &boundary, &[]);
        assert_eq!(tus.len(), 3, "expected 3 TUs, got {tus:?}");

        let paused = tus.iter().find(|t| t.start == 2_000).unwrap();
        let paused_meta = paused.ndr_meta.as_ref().expect("paused ndr_meta");
        assert!(
            paused_meta.is_paused_only,
            "abortive sharp promoter [2000, 2250) must be marked is_paused_only=true; meta={paused_meta:?}"
        );
        assert_eq!(paused.tu_class, TuClass::UnidirectionalErna);

        let elong_plus = tus.iter().find(|t| t.start == 10_000).unwrap();
        let elong_plus_meta = elong_plus.ndr_meta.as_ref().expect("elong plus ndr_meta");
        assert!(
            !elong_plus_meta.is_paused_only,
            "productively elongating 5kb gene must have is_paused_only=false"
        );
        assert_eq!(elong_plus.tu_class, TuClass::NascentTu);
        assert!(
            elong_plus_meta
                .ttz_start
                .is_some_and(|s| (14_150..=14_250).contains(&s)),
            "expected Plus ttz_start near 14200, got {:?}",
            elong_plus_meta.ttz_start
        );
        assert_eq!(
            elong_plus_meta.ndr_center, None,
            "convergent gene tails must NOT be paired as an NDR"
        );

        let elong_minus = tus.iter().find(|t| t.strand == Strand::Minus).unwrap();
        let elong_minus_meta = elong_minus.ndr_meta.as_ref().expect("elong minus ndr_meta");
        assert!(!elong_minus_meta.is_paused_only);
        assert_eq!(elong_minus.tu_class, TuClass::NascentTu);
        assert!(
            elong_minus_meta
                .ttz_start
                .is_some_and(|s| (15_550..=15_650).contains(&s)),
            "expected Minus ttz_start near 15600, got {:?}",
            elong_minus_meta.ttz_start
        );
        assert_eq!(elong_minus_meta.ndr_center, None);
    }

    #[test]
    fn joint_hsmm_is_bit_deterministic_across_repeated_runs() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 30_000);
        let mut store = SketchStore::new(0, 1).unwrap();
        store.register_chrom_lengths(&reg);
        let mut nasc = NascentTileBuilder::new(0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 9_400, 9_900, 0.36);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 10_100, 10_900, 3.0);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            noise_floor: 0.02,
            active_uq_norm: 1.0,
            total_signal: 5000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let boundary = BoundaryOutput {
            plus: Some(make_preds(
                Strand::Plus,
                0,
                15_000,
                &[(
                    10_100,
                    10_900,
                    [0.04, 0.25, 0.11, 0.60],
                    Some((10_110, 0.85)),
                    None,
                )],
            )),
            minus: Some(make_preds(
                Strand::Minus,
                0,
                15_000,
                &[(
                    9_400,
                    9_900,
                    [0.50, 0.10, 0.05, 0.35],
                    Some((9_890, 0.35)),
                    None,
                )],
            )),
            ..Default::default()
        };

        let a = decode_joint_two_strand_hsmm(&tg, &calib, &boundary, &[]);
        let b = decode_joint_two_strand_hsmm(&tg, &calib, &boundary, &[]);
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
    }

    #[test]
    fn self_sufficient_multi_sample_gene_with_interior_antisense_tss_survives_and_procap_starts_stay_split(
    ) {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 40_000);
        let mut store = SketchStore::new(0, 2).unwrap();
        store.register_chrom_lengths(&reg);

        let mut n0 = NascentTileBuilder::new(0);
        let mut n1 = NascentTileBuilder::new(1);

        // 1. Self-sufficient 10 kb Minus gene [5_000, 15_000): strong in sample 0 (2.0), low-depth in sample 1 (0.35),
        //    with an interior opposite-strand Plus TU starting at 10_000 -> MUST survive intact (never poisoned by
        //    is_ndr_rescued_candidate or shattered into DivergentRegulatory!).
        n0.ingest_nascent_track_interval(chr1, Strand::Minus, 14_820, 15_000, 6.0);
        n0.ingest_nascent_track_interval(chr1, Strand::Minus, 5_000, 14_820, 2.0);
        n1.ingest_nascent_track_interval(chr1, Strand::Minus, 14_820, 15_000, 0.9);
        n1.ingest_nascent_track_interval(chr1, Strand::Minus, 5_000, 14_820, 0.30);

        n0.ingest_nascent_track_interval(chr1, Strand::Plus, 10_000, 10_150, 5.0);
        n0.ingest_nascent_track_interval(chr1, Strand::Plus, 10_150, 12_000, 1.5);
        n1.ingest_nascent_track_interval(chr1, Strand::Plus, 10_000, 10_150, 4.0);
        n1.ingest_nascent_track_interval(chr1, Strand::Plus, 10_150, 12_000, 1.2);

        // 2. Two closely spaced Plus PRO-seq TUs separated by 700 bp ([22_000, 23_000) and [23_700, 25_000))
        //    with ZERO p_ttz in the gap, but downstream has a crisp PRO-cap TSS (p_tss = 0.45 at 23_710) ->
        //    MUST stay split as 2 separate TUs!
        n0.ingest_nascent_track_interval(chr1, Strand::Plus, 22_000, 22_120, 4.0);
        n0.ingest_nascent_track_interval(chr1, Strand::Plus, 22_120, 23_000, 1.2);
        n0.ingest_nascent_track_interval(chr1, Strand::Plus, 23_700, 23_820, 4.0);
        n0.ingest_nascent_track_interval(chr1, Strand::Plus, 23_820, 25_000, 1.2);

        n0.finish_into_store(&mut store).unwrap();
        n1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        for sname in ["pro0", "pro1"] {
            calib.nascent.push(NascentCalibration {
                sample_name: sname.into(),
                polarity: NascentPolarity::PairedTrack,
                resolution: NascentResolution::SingleNt3Prime,
                noise_floor: 0.02,
                active_uq_norm: 1.0,
                total_signal: 5000.0,
            });
        }
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let boundary = BoundaryOutput {
            plus: Some(make_preds(
                Strand::Plus,
                0,
                30_000,
                &[
                    (
                        10_000,
                        12_000,
                        [0.03, 0.15, 0.80, 0.02],
                        Some((10_010, 0.85)),
                        None,
                    ),
                    (
                        22_000,
                        23_000,
                        [0.03, 0.15, 0.80, 0.02],
                        Some((22_010, 0.80)),
                        None,
                    ),
                    (
                        23_700,
                        25_000,
                        [0.03, 0.15, 0.80, 0.02],
                        Some((23_710, 0.45)),
                        None,
                    ),
                ],
            )),
            minus: Some(make_preds(
                Strand::Minus,
                0,
                30_000,
                &[
                    (
                        14_820,
                        15_000,
                        [0.03, 0.85, 0.10, 0.02],
                        Some((14_990, 0.88)),
                        None,
                    ),
                    (5_000, 14_820, [0.03, 0.04, 0.91, 0.02], None, None),
                ],
            )),
            ..Default::default()
        };

        let tus = decode_joint_two_strand_hsmm(&tg, &calib, &boundary, &[]);

        // 10 kb Minus gene must survive intact as a single NascentTu [5_000, 15_000)
        let minus_tus: Vec<_> = tus.iter().filter(|t| t.strand == Strand::Minus).collect();
        assert_eq!(
            minus_tus.len(),
            1,
            "self-sufficient 10 kb Minus gene must survive intact (not dropped or shattered); got {minus_tus:?}"
        );
        assert_eq!((minus_tus[0].start, minus_tus[0].end), (5_000, 15_000));
        assert_eq!(minus_tus[0].tu_class, TuClass::NascentTu);

        // Two closely spaced Plus PRO-cap starts must stay split despite zero p_ttz in gap
        let close_plus: Vec<_> = tus
            .iter()
            .filter(|t| t.strand == Strand::Plus && t.start >= 21_900 && t.end <= 25_100)
            .collect();
        assert_eq!(
            close_plus.len(),
            2,
            "adjacent PRO-cap starts with downstream p_tss >= 0.35 must stay split; got {close_plus:?}"
        );
        assert_eq!((close_plus[0].start, close_plus[0].end), (22_000, 23_000));
        assert_eq!((close_plus[1].start, close_plus[1].end), (23_700, 25_000));
    }
}
