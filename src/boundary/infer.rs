//! Coarse (10-bp) and fine (1-bp) `BoundaryNet` inference with active-region skipping,
//! FASTA TES logit updates, and non-maximum suppression peak extraction.

use crate::boundary::features::{
    reverse_features_time_axis_inplace, BoundaryFeatureExtractor, ClusterFineCache, FeatureScratch,
    BIN_FLAG_NASC_SENSE, BIN_FLAG_RNA_SENSE,
};
use crate::boundary::priors::{
    FastaPriors, TOTAL_RNA_PRE_MRNA_MIN, TTZ_CLEAVAGE_SUPPORT_DIST_BP, TTZ_MIN_DROPOFF,
};
use crate::io::FastaStore;
use crate::nn::{sigmoid, BoundaryNet, CoarseInferBuf, FineInferBuf};
use crate::sketch::extract_verified_lr_tes_clusters;
use crate::types::{
    BoundaryOutput, BoundaryStrandPreds, CohortCalibration, Strand, TileGroup,
    BOUNDARY_PEAK_THRESHOLD, COARSE_BIN_SIZE, FINE_HALF_WINDOW, FINE_WINDOW_LEN,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[derive(Default)]
pub struct BoundaryInferProfile {
    pub extractor_new_ns: AtomicU64,
    pub active_regions_ns: AtomicU64,
    pub extract_coarse_ns: AtomicU64,
    pub forward_coarse_ns: AtomicU64,
    pub prep_fine_cache_ns: AtomicU64,
    pub extract_fine_win_ns: AtomicU64,
    pub forward_fine_ns: AtomicU64,
    pub post_fine_ns: AtomicU64,
    pub n_coarse_chunks: AtomicU64,
    pub n_coarse_bins: AtomicU64,
    pub n_fine_clusters: AtomicU64,
    pub n_fine_windows: AtomicU64,
}

pub static BOUNDARY_INFER_PROFILE: BoundaryInferProfile = BoundaryInferProfile {
    extractor_new_ns: AtomicU64::new(0),
    active_regions_ns: AtomicU64::new(0),
    extract_coarse_ns: AtomicU64::new(0),
    forward_coarse_ns: AtomicU64::new(0),
    prep_fine_cache_ns: AtomicU64::new(0),
    extract_fine_win_ns: AtomicU64::new(0),
    forward_fine_ns: AtomicU64::new(0),
    post_fine_ns: AtomicU64::new(0),
    n_coarse_chunks: AtomicU64::new(0),
    n_coarse_bins: AtomicU64::new(0),
    n_fine_clusters: AtomicU64::new(0),
    n_fine_windows: AtomicU64::new(0),
};

#[inline]
fn profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("CONFLUENCE_PROFILE").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

#[inline]
fn prof_now() -> Option<Instant> {
    if profile_enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

const COARSE_CHUNK_BINS: usize = 1024;
const COARSE_CHUNK_OVERLAP: usize = 256;
const COARSE_QUERY_RADIUS_BINS: usize = 26; // ±260 bp covers split.rs ±250 bp tandem-gap + ±1 local-max
const FINE_QUERY_RADIUS_BP: usize = 100; // ±100 bp covers builder.rs ±100 bp peaks & split.rs ≤200 bp valleys
const FINE_COVER_HALF_BINS: usize = 20; // ±200 bp, leaving 56 bp margin inside ±256 bp window
const FINE_COARSE_LOCAL_MAX_MIN_PROB: f32 = 0.25;
const FINE_COARSE_HIGH_PROB: f32 = 0.40;
const FINE_NMS_RADIUS_BP: u32 = 25;
const COARSE_TES_FASTA_MIN_PROB: f32 = 0.05;
const FINE_SENSE_RADIUS_BINS: usize = 25; // ±250 bp matches ±256 bp fine window
const FINE_NASC_TSS_RADIUS_BINS: usize = 32; // ±320 bp matches HSMM TSS lookback

#[derive(Default)]
struct ChunkWorkerState {
    scratch: FeatureScratch,
    cluster_cache: ClusterFineCache<'static>,
    coarse_feats: Vec<f32>,
    fine_feats: Vec<f32>,
    bin_flags: Vec<u8>,
    coarse_query_mask: Vec<u8>,
    fine_centers: Vec<u32>,
    triggers_buf: Vec<(usize, f32)>,
    covered_buf: Vec<bool>,
    cluster_probs: Vec<(f32, f32, f32)>,
    local_maxima_buf: Vec<(u32, f32)>,
    kept_buf: Vec<(u32, f32)>,
    coarse_out: CoarseInferBuf,
    fine_out: FineInferBuf,
}

thread_local! {
    static CHUNK_WORKER_STATE: RefCell<ChunkWorkerState> = RefCell::new(ChunkWorkerState::default());
}

/// Runs coarse 10-bp + fine 1-bp `BoundaryNet` inference across both strands of `tg`.
pub fn predict_tile_boundaries(
    tg: &TileGroup,
    calib: &CohortCalibration,
    net: &BoundaryNet,
    fasta: Option<&FastaStore>,
) -> BoundaryOutput {
    let plus = predict_strand_boundaries(tg, Strand::Plus, calib, net, fasta);
    let minus = predict_strand_boundaries(tg, Strand::Minus, calib, net, fasta);

    BoundaryOutput {
        plus,
        minus,
        nascent_tus: Vec::new(),
        split_points_plus: Vec::new(),
        split_points_minus: Vec::new(),
    }
}

/// Runs coarse + fine `BoundaryNet` inference for a single `strand` on `tg`.
pub fn predict_strand_boundaries(
    tg: &TileGroup,
    strand: Strand,
    calib: &CohortCalibration,
    net: &BoundaryNet,
    fasta: Option<&FastaStore>,
) -> Option<BoundaryStrandPreds> {
    predict_strand_boundaries_with_fine(tg, strand, calib, net, fasta, true)
}

/// Runs `BoundaryNet` inference for a single `strand`, optionally skipping the 1-bp fine
/// refinement stage when downstream callers consume only coarse predictions (e.g. `--nascent`).
pub fn predict_strand_boundaries_with_fine(
    tg: &TileGroup,
    strand: Strand,
    calib: &CohortCalibration,
    net: &BoundaryNet,
    fasta: Option<&FastaStore>,
    run_fine: bool,
) -> Option<BoundaryStrandPreds> {
    let t0 = prof_now();
    let extractor = BoundaryFeatureExtractor::new(tg, strand, calib);
    if let Some(t) = t0 {
        BOUNDARY_INFER_PROFILE
            .extractor_new_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let t0 = prof_now();
    let active_regions = extractor.find_active_regions();
    if let Some(t) = t0 {
        BOUNDARY_INFER_PROFILE
            .active_regions_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if active_regions.is_empty() {
        return None;
    }

    let preds_start = active_regions.first().unwrap().0;
    let preds_end = active_regions.last().unwrap().1;
    if preds_start >= preds_end {
        return None;
    }
    let total_bins = (preds_end - preds_start).div_ceil(COARSE_BIN_SIZE) as usize;

    let mut p_tss_coarse = vec![0.0_f32; total_bins];
    let mut p_tes_coarse = vec![0.0_f32; total_bins];
    let mut p_ttz_coarse = vec![0.0_f32; total_bins];
    let mut p_split_coarse = vec![0.0_f32; total_bins];
    let mut state_probs_coarse = vec![[1.0_f32, 0.0, 0.0, 0.0]; total_bins];

    let mut all_refined_tss: Vec<(u32, f32)> = Vec::new();
    let mut all_refined_tes: Vec<(u32, f32)> = Vec::new();
    let mut all_refined_split: Vec<(u32, f32)> = Vec::new();

    struct CoarseChunkTask {
        reg_start: u32,
        reg_end: u32,
        reg_s_i: i64,
        reg_e_i: i64,
        dst_reg_off: usize,
        has_nasc: bool,
        matched_tracks: Arc<[usize]>,
        region_total_rna: bool,
        chunk_b0: usize,
        chunk_b1: usize,
        left_trim: usize,
        valid_end: usize,
    }

    struct ChunkTaskOut {
        dst_offset: usize,
        valid_len: usize,
        tss: Vec<f32>,
        tes: Vec<f32>,
        ttz: Vec<f32>,
        split: Vec<f32>,
        state: Vec<[f32; 4]>,
        refined_tss: Vec<(u32, f32)>,
        refined_tes: Vec<(u32, f32)>,
        refined_split: Vec<(u32, f32)>,
    }

    let mut tasks: Vec<CoarseChunkTask> = Vec::new();
    for (reg_start, reg_end) in active_regions {
        let n_bins = (reg_end - reg_start).div_ceil(COARSE_BIN_SIZE) as usize;
        if n_bins == 0 {
            continue;
        }
        let reg_s_i = reg_start.max(tg.start) as i64;
        let reg_e_i = reg_end.min(tg.end) as i64;
        if reg_s_i >= reg_e_i {
            continue;
        }
        let (has_nasc, matched_tracks_vec) =
            extractor.resolve_nascent_locus_tracks(reg_start, reg_end);
        let matched_tracks: Arc<[usize]> = Arc::from(matched_tracks_vec);
        let region_total_rna =
            extractor.is_total_rna_dominated(reg_start, reg_end, TOTAL_RNA_PRE_MRNA_MIN);
        let dst_reg_off = ((reg_start - preds_start) / COARSE_BIN_SIZE) as usize;

        let mut core_start = 0usize;
        while core_start < n_bins {
            let (chunk_b0, chunk_b1, core_end) = if n_bins <= COARSE_CHUNK_BINS {
                (0usize, n_bins, n_bins)
            } else {
                let b0 = core_start.saturating_sub(COARSE_CHUNK_OVERLAP);
                let b1 = (b0 + COARSE_CHUNK_BINS).min(n_bins);
                let ce = if b1 == n_bins {
                    n_bins
                } else {
                    b1 - COARSE_CHUNK_OVERLAP
                };
                (b0, b1, ce)
            };
            let chunk_len = chunk_b1 - chunk_b0;
            let left_trim = core_start - chunk_b0;
            let right_trim = chunk_b1 - core_end;
            let valid_end = chunk_len - right_trim;

            tasks.push(CoarseChunkTask {
                reg_start,
                reg_end,
                reg_s_i,
                reg_e_i,
                dst_reg_off,
                has_nasc,
                matched_tracks: Arc::clone(&matched_tracks),
                region_total_rna,
                chunk_b0,
                chunk_b1,
                left_trim,
                valid_end,
            });
            core_start = core_end;
        }
    }

    let run_chunk = |task: &CoarseChunkTask, st: &mut ChunkWorkerState| -> ChunkTaskOut {
        let chunk_len = task.chunk_b1 - task.chunk_b0;
        let valid_len = task.valid_end - task.left_trim;
        let chunk_s = task.reg_start + (task.chunk_b0 as u32) * COARSE_BIN_SIZE;
        let chunk_e = (task.reg_start + (task.chunk_b1 as u32) * COARSE_BIN_SIZE).min(task.reg_end);

        if run_fine {
            extractor.fill_chunk_bin_flags(chunk_s, chunk_len, &mut st.bin_flags);
        }
        let use_masked_coarse = chunk_len <= 1024;
        if use_masked_coarse {
            st.coarse_query_mask.resize(chunk_len, 0);
            st.coarse_query_mask[..chunk_len].fill(0);
            let ttz_lookahead = if task.has_nasc && fasta.is_some() {
                (TTZ_CLEAVAGE_SUPPORT_DIST_BP / COARSE_BIN_SIZE) as usize
            } else {
                0
            };
            // Include ±1 neighbor around [left_trim, valid_end) for coarse local-max parity
            // plus TTZ lookahead when nascent tracks are active.
            let win_lo = task.left_trim.saturating_sub(1);
            let win_hi = (task.valid_end + 1).min(chunk_len);
            let mut any_query = false;
            if !task.has_nasc && run_fine {
                // Pure-RNA chunk: restrict queried output positions to within ±COARSE_QUERY_RADIUS_BINS
                // of any RNA sense signal inside [win_lo, win_hi), skipping empty outer/intronic/antisense
                // desert in backward light-cone without altering any queried bin's exact value.
                let flags = &st.bin_flags[..chunk_len];
                for (b, &fl) in flags.iter().enumerate() {
                    if (fl & BIN_FLAG_RNA_SENSE) != 0 {
                        let lo = b.saturating_sub(COARSE_QUERY_RADIUS_BINS).max(win_lo);
                        let hi = (b + COARSE_QUERY_RADIUS_BINS + 1).min(win_hi);
                        if lo < hi {
                            st.coarse_query_mask[lo..hi].fill(1);
                            any_query = true;
                        }
                    }
                }
                if !any_query {
                    return ChunkTaskOut {
                        dst_offset: task.dst_reg_off + task.chunk_b0 + task.left_trim,
                        valid_len,
                        tss: vec![0.0_f32; valid_len],
                        tes: vec![0.0_f32; valid_len],
                        ttz: vec![0.0_f32; valid_len],
                        split: vec![0.0_f32; valid_len],
                        state: vec![[1.0_f32, 0.0, 0.0, 0.0]; valid_len],
                        refined_tss: Vec::new(),
                        refined_tes: Vec::new(),
                        refined_split: Vec::new(),
                    };
                }
            } else {
                // Nascent-active chunk: keep all bins inside the chunk's valid non-overlap core
                // (plus TTZ lookahead) while skipping discarded chunk-overlap margins.
                let lo = if strand == Strand::Minus {
                    win_lo.saturating_sub(ttz_lookahead)
                } else {
                    win_lo
                };
                let hi = if strand == Strand::Plus {
                    (win_hi + ttz_lookahead).min(chunk_len)
                } else {
                    win_hi
                };
                if lo < hi {
                    st.coarse_query_mask[lo..hi].fill(1);
                }
            }
            if strand == Strand::Minus {
                st.coarse_query_mask[..chunk_len].reverse();
            }
        }

        let tc0 = prof_now();
        extractor.extract_coarse_with_nascent_override_into(
            chunk_s,
            chunk_e,
            task.has_nasc,
            &task.matched_tracks,
            &mut st.scratch,
            &mut st.coarse_feats,
        );
        if strand == Strand::Minus {
            reverse_features_time_axis_inplace(&mut st.coarse_feats, chunk_len);
        }
        if let Some(t) = tc0 {
            BOUNDARY_INFER_PROFILE
                .extract_coarse_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            BOUNDARY_INFER_PROFILE
                .n_coarse_chunks
                .fetch_add(1, Ordering::Relaxed);
            BOUNDARY_INFER_PROFILE
                .n_coarse_bins
                .fetch_add(chunk_len as u64, Ordering::Relaxed);
        }

        let tc1 = prof_now();
        if use_masked_coarse {
            net.forward_coarse_infer_masked_into(
                &st.coarse_feats,
                chunk_len,
                Some(&st.coarse_query_mask[..chunk_len]),
                &mut st.coarse_out,
            );
        } else {
            net.forward_coarse_infer_into(&st.coarse_feats, chunk_len, &mut st.coarse_out);
        }
        if let Some(t) = tc1 {
            BOUNDARY_INFER_PROFILE
                .forward_coarse_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if strand == Strand::Minus {
            st.coarse_out.tss_probs.reverse();
            st.coarse_out.tes_probs.reverse();
            st.coarse_out.ttz_probs.reverse();
            st.coarse_out.split_probs.reverse();
            st.coarse_out.state_probs.reverse();
        }

        if let Some(fa) = fasta {
            if st
                .coarse_out
                .tes_probs
                .iter()
                .take(chunk_len)
                .any(|&p| p >= COARSE_TES_FASTA_MIN_PROB)
            {
                let fa_s = chunk_s.saturating_sub(40);
                let fa_e = chunk_e.saturating_add(COARSE_BIN_SIZE + 40);
                let _ = fa.with_seq(tg.chrom_id, fa_s, fa_e, |seq| {
                    for b in 0..chunk_len {
                        let tes_prob = st.coarse_out.tes_probs[b];
                        if tes_prob >= COARSE_TES_FASTA_MIN_PROB {
                            let bin_center =
                                chunk_s + (b as u32) * COARSE_BIN_SIZE + COARSE_BIN_SIZE / 2;
                            let suppress_atract = task.region_total_rna
                                || has_ttz_support_coarse(
                                    &st.coarse_out.ttz_probs,
                                    chunk_len,
                                    b,
                                    strand,
                                );
                            st.coarse_out.tes_probs[b] =
                                FastaPriors::adjust_tes_prob_in_slice_gated(
                                    seq,
                                    fa_s,
                                    bin_center,
                                    strand,
                                    tes_prob,
                                    suppress_atract,
                                );
                        }
                    }
                });
            }
        }

        let out_tss = st.coarse_out.tss_probs[task.left_trim..task.valid_end].to_vec();
        let out_tes = st.coarse_out.tes_probs[task.left_trim..task.valid_end].to_vec();
        let out_ttz = st.coarse_out.ttz_probs[task.left_trim..task.valid_end].to_vec();
        let out_split = st.coarse_out.split_probs[task.left_trim..task.valid_end].to_vec();
        let out_state = st.coarse_out.state_probs[task.left_trim..task.valid_end].to_vec();

        let mut chunk_refined_tss: Vec<(u32, f32)> = Vec::new();
        let mut chunk_refined_tes: Vec<(u32, f32)> = Vec::new();
        let mut chunk_refined_split: Vec<(u32, f32)> = Vec::new();

        if run_fine {
            select_fine_window_centers_into(
                chunk_s,
                chunk_e,
                task.left_trim,
                task.valid_end,
                &st.coarse_out.tss_probs,
                &st.coarse_out.tes_probs,
                &st.coarse_out.split_probs,
                &st.bin_flags,
                &mut st.triggers_buf,
                &mut st.covered_buf,
                &mut st.fine_centers,
            );
        } else {
            st.fine_centers.clear();
        }
        if !st.fine_centers.is_empty() {
            let mut c_idx = 0usize;
            while c_idx < st.fine_centers.len() {
                let first_c = st.fine_centers[c_idx];
                let mut last_c = first_c;
                let mut c_end = c_idx + 1;
                while c_end < st.fine_centers.len()
                    && st.fine_centers[c_end].saturating_sub(last_c) <= FINE_WINDOW_LEN as u32
                {
                    last_c = st.fine_centers[c_end];
                    c_end += 1;
                }

                let cluster_s_i = ((first_c as i64) - (FINE_HALF_WINDOW as i64)).max(task.reg_s_i);
                let cluster_e_i = ((last_c as i64) - (FINE_HALF_WINDOW as i64)
                    + (FINE_WINDOW_LEN as i64))
                    .min(task.reg_e_i);
                if cluster_s_i < cluster_e_i {
                    let cache_s_i =
                        ((first_c as i64) - (FINE_HALF_WINDOW as i64)).max(tg.start as i64);
                    let cache_e_i = ((last_c as i64) - (FINE_HALF_WINDOW as i64)
                        + (FINE_WINDOW_LEN as i64))
                        .min(tg.end as i64);
                    let tp0 = prof_now();
                    // SAFETY: `cluster_cache` is cleared at the start of `prepare_cluster_fine_cache`
                    // and never escapes past this chunk's synchronous borrow of `extractor`.
                    let cache_ref: &mut ClusterFineCache<'_> = unsafe {
                        std::mem::transmute::<
                            &mut ClusterFineCache<'static>,
                            &mut ClusterFineCache<'_>,
                        >(&mut st.cluster_cache)
                    };
                    extractor.prepare_cluster_fine_cache(
                        cache_s_i,
                        cache_e_i,
                        &mut st.scratch,
                        cache_ref,
                    );
                    if let Some(t) = tp0 {
                        BOUNDARY_INFER_PROFILE
                            .prep_fine_cache_ns
                            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        BOUNDARY_INFER_PROFILE
                            .n_fine_clusters
                            .fetch_add(1, Ordering::Relaxed);
                    }

                    let cluster_s = cluster_s_i as u32;
                    let cluster_len = (cluster_e_i - cluster_s_i) as usize;
                    st.cluster_probs.clear();
                    st.cluster_probs
                        .resize(cluster_len, (0.0_f32, 0.0_f32, 0.0_f32));

                    for &center_pos in &st.fine_centers[c_idx..c_end] {
                        let tf0 = prof_now();
                        extractor.extract_fine_window_from_cluster_into(
                            center_pos,
                            cache_ref,
                            &mut st.scratch,
                            &mut st.fine_feats,
                        );
                        if strand == Strand::Minus {
                            reverse_features_time_axis_inplace(&mut st.fine_feats, FINE_WINDOW_LEN);
                        }
                        if let Some(t) = tf0 {
                            BOUNDARY_INFER_PROFILE
                                .extract_fine_win_ns
                                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            BOUNDARY_INFER_PROFILE
                                .n_fine_windows
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        let b_genomic = (((center_pos.saturating_sub(chunk_s)) / COARSE_BIN_SIZE)
                            as usize)
                            .min(chunk_len.saturating_sub(1));
                        let b_canon = if strand == Strand::Minus {
                            chunk_len - 1 - b_genomic
                        } else {
                            b_genomic
                        };
                        let c_coarse = net.coarse_channels;
                        let ctx =
                            &st.coarse_out.fused_lc[b_canon * c_coarse..(b_canon + 1) * c_coarse];
                        let win_start_i = (center_pos as i64) - (FINE_HALF_WINDOW as i64);
                        let i_lo = (cluster_s_i - win_start_i).max(0) as usize;
                        let i_hi =
                            (cluster_e_i - win_start_i).clamp(0, FINE_WINDOW_LEN as i64) as usize;
                        let (canon_i_lo, canon_i_hi) = if strand == Strand::Minus {
                            (FINE_WINDOW_LEN - i_hi, FINE_WINDOW_LEN - i_lo)
                        } else {
                            (i_lo, i_hi)
                        };
                        let (q_lo, q_hi) = if canon_i_lo < canon_i_hi {
                            if task.has_nasc {
                                // Nascent Pol II pause peaks sit +30..+80 bp downstream of the
                                // true TSS and divergent PROMPTs rely on antisense Ch 10 context,
                                // so evaluate the full cluster-overlap range when nascent tracks
                                // are active.
                                (canon_i_lo, canon_i_hi)
                            } else {
                                let mut first_sig = FINE_WINDOW_LEN;
                                let mut last_sig = 0usize;
                                for &ch in &[0usize, 3, 4, 5, 6] {
                                    let row = &st.fine_feats
                                        [ch * FINE_WINDOW_LEN..(ch + 1) * FINE_WINDOW_LEN];
                                    if let Some(p) = row[..first_sig].iter().position(|&v| v > 0.0)
                                    {
                                        first_sig = p;
                                    }
                                    if let Some(r) = row[last_sig..].iter().rposition(|&v| v > 0.0)
                                    {
                                        last_sig = last_sig + r + 1;
                                    }
                                }
                                if first_sig < last_sig {
                                    (
                                        first_sig
                                            .saturating_sub(FINE_QUERY_RADIUS_BP)
                                            .max(canon_i_lo),
                                        (last_sig + FINE_QUERY_RADIUS_BP).min(canon_i_hi),
                                    )
                                } else {
                                    (0, 0)
                                }
                            }
                        } else {
                            (0, 0)
                        };

                        let tf1 = prof_now();
                        net.forward_fine_infer_range_into(
                            &st.fine_feats,
                            Some(ctx),
                            q_lo,
                            q_hi,
                            &mut st.fine_out,
                        );
                        if let Some(t) = tf1 {
                            BOUNDARY_INFER_PROFILE
                                .forward_fine_ns
                                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        let tf2 = prof_now();
                        if strand == Strand::Minus {
                            st.fine_out.tss_probs.reverse();
                            st.fine_out.tes_probs.reverse();
                            st.fine_out.split_probs.reverse();
                        }

                        if i_lo < i_hi && q_lo < q_hi {
                            let off0 = (win_start_i + (i_lo as i64) - cluster_s_i) as usize;
                            let n_copy = i_hi - i_lo;
                            let dst = &mut st.cluster_probs[off0..off0 + n_copy];
                            let src_tss = &st.fine_out.tss_probs[i_lo..i_hi];
                            let src_tes = &st.fine_out.tes_probs[i_lo..i_hi];
                            let src_spl = &st.fine_out.split_probs[i_lo..i_hi];
                            for k in 0..n_copy {
                                let slot = &mut dst[k];
                                slot.0 = slot.0.max(src_tss[k]);
                                slot.1 = slot.1.max(src_tes[k]);
                                slot.2 = slot.2.max(src_spl[k]);
                            }
                        }
                        if let Some(t) = tf2 {
                            BOUNDARY_INFER_PROFILE
                                .post_fine_ns
                                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }

                    // Apply monotonic FASTA TES logit prior ONCE per cluster base after window
                    // max-merge (bit-identical for all peaks >= BOUNDARY_PEAK_THRESHOLD = 0.15
                    // since COARSE_TES_FASTA_MIN_PROB = 0.05 < 0.15) with zero heap allocation.
                    if let Some(fa) = fasta {
                        let tf_fa = prof_now();
                        if st
                            .cluster_probs
                            .iter()
                            .any(|v| v.1 >= COARSE_TES_FASTA_MIN_PROB)
                        {
                            let cluster_fa_s = cluster_s.saturating_sub(40);
                            let cluster_fa_e = (cluster_e_i as u32).saturating_add(40);
                            let _ = fa.with_seq(tg.chrom_id, cluster_fa_s, cluster_fa_e, |seq| {
                                for (off, slot) in st.cluster_probs.iter_mut().enumerate() {
                                    let p_tes = slot.1;
                                    if p_tes >= COARSE_TES_FASTA_MIN_PROB {
                                        let pos = cluster_s + (off as u32);
                                        let suppress_atract = task.region_total_rna
                                            || has_ttz_support_fine(
                                                &st.coarse_out.ttz_probs,
                                                chunk_len,
                                                chunk_s,
                                                pos,
                                                strand,
                                            );
                                        slot.1 = FastaPriors::adjust_tes_prob_in_slice_gated(
                                            seq,
                                            cluster_fa_s,
                                            pos,
                                            strand,
                                            p_tes,
                                            suppress_atract,
                                        );
                                    }
                                }
                            });
                        }
                        if let Some(t) = tf_fa {
                            BOUNDARY_INFER_PROFILE
                                .post_fine_ns
                                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }

                    extract_cluster_local_maxima_into(
                        cluster_s,
                        &st.cluster_probs,
                        |v| v.0,
                        &mut st.local_maxima_buf,
                        &mut st.kept_buf,
                        &mut chunk_refined_tss,
                    );
                    extract_cluster_local_maxima_into(
                        cluster_s,
                        &st.cluster_probs,
                        |v| v.1,
                        &mut st.local_maxima_buf,
                        &mut st.kept_buf,
                        &mut chunk_refined_tes,
                    );
                    extract_cluster_local_maxima_into(
                        cluster_s,
                        &st.cluster_probs,
                        |v| v.2,
                        &mut st.local_maxima_buf,
                        &mut st.kept_buf,
                        &mut chunk_refined_split,
                    );
                    cache_ref.clear_borrowed_slices();
                }

                c_idx = c_end;
            }
        }

        ChunkTaskOut {
            dst_offset: task.dst_reg_off + task.chunk_b0 + task.left_trim,
            valid_len,
            tss: out_tss,
            tes: out_tes,
            ttz: out_ttz,
            split: out_split,
            state: out_state,
            refined_tss: chunk_refined_tss,
            refined_tes: chunk_refined_tes,
            refined_split: chunk_refined_split,
        }
    };

    let run_chunk_tls = |task: &CoarseChunkTask| -> ChunkTaskOut {
        CHUNK_WORKER_STATE.with(|cell| {
            if let Ok(mut st) = cell.try_borrow_mut() {
                run_chunk(task, &mut st)
            } else {
                let mut local = ChunkWorkerState::default();
                run_chunk(task, &mut local)
            }
        })
    };

    let n_threads = rayon::current_num_threads();
    if tasks.len() >= 2 && n_threads > 1 {
        // Process in bounded parallel batches (128 chunks ~= 4 MiB transient output) with
        // thread-local scratch reuse so peak memory stays bounded without batch-barrier stalls.
        let batch_sz = (n_threads * 8).max(128);
        for task_batch in tasks.chunks(batch_sz) {
            let outs: Vec<ChunkTaskOut> = task_batch.par_iter().map(&run_chunk_tls).collect();
            for out in outs {
                let end = (out.dst_offset + out.valid_len).min(total_bins);
                if out.dst_offset < end {
                    let n = end - out.dst_offset;
                    p_tss_coarse[out.dst_offset..end].copy_from_slice(&out.tss[..n]);
                    p_tes_coarse[out.dst_offset..end].copy_from_slice(&out.tes[..n]);
                    p_ttz_coarse[out.dst_offset..end].copy_from_slice(&out.ttz[..n]);
                    p_split_coarse[out.dst_offset..end].copy_from_slice(&out.split[..n]);
                    state_probs_coarse[out.dst_offset..end].copy_from_slice(&out.state[..n]);
                }
                all_refined_tss.extend(out.refined_tss);
                all_refined_tes.extend(out.refined_tes);
                all_refined_split.extend(out.refined_split);
            }
        }
    } else {
        for task in &tasks {
            let out = run_chunk_tls(task);
            let end = (out.dst_offset + out.valid_len).min(total_bins);
            if out.dst_offset < end {
                let n = end - out.dst_offset;
                p_tss_coarse[out.dst_offset..end].copy_from_slice(&out.tss[..n]);
                p_tes_coarse[out.dst_offset..end].copy_from_slice(&out.tes[..n]);
                p_ttz_coarse[out.dst_offset..end].copy_from_slice(&out.ttz[..n]);
                p_split_coarse[out.dst_offset..end].copy_from_slice(&out.split[..n]);
                state_probs_coarse[out.dst_offset..end].copy_from_slice(&out.state[..n]);
            }
            all_refined_tss.extend(out.refined_tss);
            all_refined_tes.extend(out.refined_tes);
            all_refined_split.extend(out.refined_split);
        }
    }

    let refined_tss = nms_dedup_peaks(all_refined_tss);
    let refined_tes = nms_dedup_peaks(all_refined_tes);
    let refined_split = nms_dedup_peaks(all_refined_split);

    Some(BoundaryStrandPreds {
        strand,
        start: preds_start,
        end: preds_end,
        bin_size: COARSE_BIN_SIZE,
        p_tss_coarse,
        p_tes_coarse,
        p_ttz_coarse,
        p_split_coarse,
        state_probs_coarse,
        refined_tss,
        refined_tes,
        refined_split,
    })
}

/// Applies the calibrated post-`BoundaryNet` verified long-read 3' TES Bayes log-odds prior to
/// `boundary_out` strictly AFTER locus splitting (`partition_and_split_loci_mut`) and nascent
/// TU decoding (`decode_nascent_tus_with_loci`) so neither gene splitting nor nascent TUs are
/// perturbed, and short-read-only runs (`tg.long_read_samples.is_empty()`) are a 0-byte no-op.
pub fn apply_long_read_tes_bayes_prior_to_output(
    tg: &TileGroup,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    boundary_out: &mut BoundaryOutput,
) {
    if tg.long_read_samples.is_empty() {
        return;
    }
    for strand_preds in [boundary_out.plus.as_mut(), boundary_out.minus.as_mut()]
        .into_iter()
        .flatten()
    {
        if strand_preds.strand == Strand::Unstranded {
            continue;
        }
        let total_bins = strand_preds.p_tes_coarse.len();
        apply_long_read_tes_bayes_prior(
            tg,
            strand_preds.strand,
            calib,
            fasta,
            strand_preds.start,
            strand_preds.end,
            total_bins,
            &mut strand_preds.p_tes_coarse,
            &strand_preds.p_ttz_coarse,
            &strand_preds.state_probs_coarse,
            &mut strand_preds.refined_tes,
        );
    }
}

#[inline]
fn bayes_update_prob(p: f32, delta_logodds: f32) -> f32 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    let logit = (pc / (1.0 - pc)).ln();
    sigmoid(logit + delta_logodds)
}

/// Applies calibrated post-`BoundaryNet` 3' TES Bayes log-odds updates from verified
/// long-read 3' termini (passing the genomic A-tract internal-priming veto unless rescued by
/// nascent TTZ cleavage drop) ONLY onto already-detected TES peaks (`all_refined_tes` within
/// `±40 bp` or `p_tes_coarse >= 0.40`), preserving splice-graph exon partitioning 100%.
#[allow(clippy::too_many_arguments)]
fn apply_long_read_tes_bayes_prior(
    tg: &TileGroup,
    strand: Strand,
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    preds_start: u32,
    preds_end: u32,
    total_bins: usize,
    p_tes_coarse: &mut [f32],
    p_ttz_coarse: &[f32],
    state_probs_coarse: &[[f32; 4]],
    all_refined_tes: &mut [(u32, f32)],
) {
    let clusters = extract_verified_lr_tes_clusters(tg, strand, calib, fasta);
    if clusters.is_empty() || total_bins == 0 {
        return;
    }

    // Sort existing refined TES peaks once for deterministic O(log P) proximity lookup.
    all_refined_tes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));

    const REFINE_MATCH_RAD: u32 = 40;

    for cl in &clusters {
        if cl.pos < preds_start || cl.pos >= preds_end || cl.log_odds_delta <= 0.0 {
            continue;
        }
        // Strict genomic A-tract internal-priming veto unless rescued by nascent TTZ drop.
        let has_ttz = has_ttz_support_fine(p_ttz_coarse, total_bins, preds_start, cl.pos, strand);
        if cl.is_atract_no_pas && !has_ttz {
            continue;
        }

        let b = ((cl.pos - preds_start) / COARSE_BIN_SIZE) as usize;
        if b >= total_bins {
            continue;
        }
        let bin_active = state_probs_coarse[b][0] < 0.995 || p_tes_coarse[b] > 0.0;
        if !bin_active {
            continue;
        }

        let delta = cl.log_odds_delta;
        let orig_coarse = p_tes_coarse[b];
        let lo =
            all_refined_tes.partition_point(|&(p, _)| p < cl.pos.saturating_sub(REFINE_MATCH_RAD));
        let hi =
            all_refined_tes.partition_point(|&(p, _)| p <= cl.pos.saturating_add(REFINE_MATCH_RAD));
        let has_refined_near = lo < hi;

        // Probability-only calibration on already-detected BoundaryNet TES peaks/bins
        // (never creates new internal exon cuts or splits inside `builder.rs`!).
        if has_refined_near {
            for item in &mut all_refined_tes[lo..hi] {
                item.1 = bayes_update_prob(item.1, delta);
            }
            if orig_coarse >= BOUNDARY_PEAK_THRESHOLD {
                p_tes_coarse[b] = bayes_update_prob(orig_coarse, delta);
            }
        } else if orig_coarse >= BOUNDARY_PEAK_THRESHOLD {
            p_tes_coarse[b] = bayes_update_prob(orig_coarse, delta);
        }
    }
}

#[inline]
fn has_ttz_support_coarse(
    ttz_probs: &[f32],
    chunk_len: usize,
    bin_idx: usize,
    strand: Strand,
) -> bool {
    let valid_len = ttz_probs.len().min(chunk_len);
    if valid_len == 0 || bin_idx >= valid_len {
        return false;
    }
    let lookahead_bins = (TTZ_CLEAVAGE_SUPPORT_DIST_BP / COARSE_BIN_SIZE) as usize;
    let (lo_b, hi_b) = match strand {
        Strand::Plus => (bin_idx, (bin_idx + lookahead_bins).min(valid_len - 1)),
        Strand::Minus => (bin_idx.saturating_sub(lookahead_bins), bin_idx),
        Strand::Unstranded => (bin_idx, bin_idx),
    };
    (lo_b..=hi_b).any(|bi| ttz_probs[bi] >= TTZ_MIN_DROPOFF)
}

#[inline]
fn has_ttz_support_fine(
    ttz_probs: &[f32],
    chunk_len: usize,
    chunk_s: u32,
    pos: u32,
    strand: Strand,
) -> bool {
    let valid_len = ttz_probs.len().min(chunk_len);
    if valid_len == 0 {
        return false;
    }
    let (p_lo, p_hi) = match strand {
        Strand::Plus => (pos, pos.saturating_add(TTZ_CLEAVAGE_SUPPORT_DIST_BP)),
        Strand::Minus => (pos.saturating_sub(TTZ_CLEAVAGE_SUPPORT_DIST_BP), pos),
        Strand::Unstranded => (pos, pos),
    };
    let max_bi = valid_len - 1;
    let b_lo = (((p_lo.saturating_sub(chunk_s)) / COARSE_BIN_SIZE) as usize).min(max_bi);
    let b_hi = (((p_hi.saturating_sub(chunk_s)) / COARSE_BIN_SIZE) as usize).min(max_bi);
    (b_lo..=b_hi).any(|bi| ttz_probs[bi] >= TTZ_MIN_DROPOFF)
}

#[inline]
fn any_flag_in_radius(flags: &[u8], b: usize, radius: usize, mask: u8) -> bool {
    let lo = b.saturating_sub(radius);
    let hi = (b + radius + 1).min(flags.len());
    flags[lo..hi].iter().any(|&f| (f & mask) != 0)
}

#[allow(clippy::too_many_arguments)]
fn select_fine_window_centers_into(
    chunk_start: u32,
    chunk_end: u32,
    trim_lo: usize,
    trim_hi: usize,
    tss: &[f32],
    tes: &[f32],
    split: &[f32],
    bin_flags: &[u8],
    triggers: &mut Vec<(usize, f32)>,
    covered: &mut Vec<bool>,
    centers: &mut Vec<u32>,
) {
    let n_bins = tss.len();
    let has_flags = bin_flags.len() == n_bins;
    triggers.clear();
    for b in trim_lo..trim_hi.min(n_bins) {
        let raw_m = tss[b].max(tes[b]).max(split[b]);
        if raw_m < FINE_COARSE_LOCAL_MAX_MIN_PROB {
            continue;
        }
        let m = if !has_flags {
            raw_m
        } else {
            let has_rna_sense =
                any_flag_in_radius(bin_flags, b, FINE_SENSE_RADIUS_BINS, BIN_FLAG_RNA_SENSE);
            let has_nasc_sense =
                any_flag_in_radius(bin_flags, b, FINE_NASC_TSS_RADIUS_BINS, BIN_FLAG_NASC_SENSE);
            let tss_g = if has_rna_sense || has_nasc_sense {
                tss[b]
            } else {
                0.0
            };
            let tes_g = if has_rna_sense { tes[b] } else { 0.0 };
            let spl_g = if has_rna_sense { split[b] } else { 0.0 };
            let gated_m = tss_g.max(tes_g).max(spl_g);
            if gated_m < FINE_COARSE_LOCAL_MAX_MIN_PROB {
                continue;
            }
            gated_m
        };
        if m >= FINE_COARSE_HIGH_PROB {
            triggers.push((b, m));
        } else if m >= FINE_COARSE_LOCAL_MAX_MIN_PROB {
            let left_m = if b > 0 {
                tss[b - 1].max(tes[b - 1]).max(split[b - 1])
            } else {
                0.0
            };
            let right_m = if b + 1 < n_bins {
                tss[b + 1].max(tes[b + 1]).max(split[b + 1])
            } else {
                0.0
            };
            if m >= left_m && m >= right_m {
                triggers.push((b, m));
            }
        }
    }
    centers.clear();
    if triggers.is_empty() {
        return;
    }

    triggers.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    covered.resize(n_bins, false);
    covered[..n_bins].fill(false);

    for &(b, _) in triggers.iter() {
        if covered[b] {
            continue;
        }
        let raw_center = chunk_start + (b as u32) * COARSE_BIN_SIZE + COARSE_BIN_SIZE / 2;
        let center = raw_center.min(chunk_end.saturating_sub(1));
        centers.push(center);

        let lo = b.saturating_sub(FINE_COVER_HALF_BINS);
        let hi = (b + FINE_COVER_HALF_BINS + 1).min(n_bins);
        covered[lo..hi].fill(true);
    }

    centers.sort_unstable();
    centers.dedup();
}

fn extract_cluster_local_maxima_into<F>(
    cluster_start: u32,
    probs: &[(f32, f32, f32)],
    get: F,
    local_maxima: &mut Vec<(u32, f32)>,
    kept: &mut Vec<(u32, f32)>,
    out: &mut Vec<(u32, f32)>,
) where
    F: Fn(&(f32, f32, f32)) -> f32,
{
    let n = probs.len();
    local_maxima.clear();
    for i in 0..n {
        let p = get(&probs[i]);
        if p < BOUNDARY_PEAK_THRESHOLD {
            continue;
        }
        let left_p = if i > 0 { get(&probs[i - 1]) } else { 0.0 };
        let right_p = if i + 1 < n { get(&probs[i + 1]) } else { 0.0 };
        if p >= left_p && p >= right_p {
            local_maxima.push((cluster_start + (i as u32), p));
        }
    }
    if local_maxima.is_empty() {
        return;
    }
    nms_dedup_peaks_into(local_maxima, kept);
    out.extend_from_slice(kept);
}

fn nms_dedup_peaks_into(candidates: &mut [(u32, f32)], kept: &mut Vec<(u32, f32)>) {
    kept.clear();
    if candidates.is_empty() {
        return;
    }
    // Greedy NMS sorted by (-prob, pos)
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if candidates.len() <= 32 {
        for &(pos, p) in candidates.iter() {
            let suppressed = kept
                .iter()
                .any(|&(kp, _)| kp.abs_diff(pos) < FINE_NMS_RADIUS_BP);
            if !suppressed {
                kept.push((pos, p));
            }
        }
    } else {
        let mut kept_pos: BTreeSet<u32> = BTreeSet::new();
        let rad_minus_1 = FINE_NMS_RADIUS_BP - 1;
        for &(pos, p) in candidates.iter() {
            let lo = pos.saturating_sub(rad_minus_1);
            let hi = pos.saturating_add(rad_minus_1);
            if kept_pos.range(lo..=hi).next().is_none() {
                kept_pos.insert(pos);
                kept.push((pos, p));
            }
        }
    }
    kept.sort_unstable_by_key(|&(pos, _)| pos);
}

fn nms_dedup_peaks(mut candidates: Vec<(u32, f32)>) -> Vec<(u32, f32)> {
    let mut kept = Vec::new();
    nms_dedup_peaks_into(&mut candidates, &mut kept);
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::features::reverse_features_time_axis;
    use crate::sketch::{NascentTileBuilder, RnaTileBuilder, SketchStore};
    use crate::types::{
        AlignedRead, ChromRegistry, NascentCalibration, NascentPolarity, NascentResolution,
        RawOrient, RnaCalibration, StrandMode, FINE_HALF_WINDOW,
    };
    use smallvec::smallvec;

    #[test]
    fn cluster_fine_extraction_and_coarse_into_match_reference_exactly() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 20_000);
        let mut store = SketchStore::new(1, 1).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..8 {
            rna.ingest_read(&AlignedRead {
                chrom_id: chr1,
                start: 5_000,
                end: 5_500,
                blocks: smallvec![(5_000, 5_500)],
                introns: smallvec![],
                left_overhangs: smallvec![],
                right_overhangs: smallvec![],
                raw_orient: RawOrient::R1Rev,
                is_paired: false,
                is_proper_pair: false,
                mate_chrom_id: None,
                mate_start: None,
                tlen: 0,
                mapq: 60,
                nh: 1,
                is_secondary: false,
                xs_strand: None,
                mismatches: 0,
                ..Default::default()
            });
            rna.ingest_read(&AlignedRead {
                chrom_id: chr1,
                start: 5_200,
                end: 6_200,
                blocks: smallvec![(5_200, 5_300), (6_000, 6_200)],
                introns: smallvec![(5_300, 6_000)],
                left_overhangs: smallvec![10],
                right_overhangs: smallvec![10],
                raw_orient: RawOrient::R1Rev,
                is_paired: false,
                is_proper_pair: false,
                mate_chrom_id: None,
                mate_start: None,
                tlen: 0,
                mapq: 60,
                nh: 1,
                is_secondary: false,
                xs_strand: None,
                mismatches: 0,
                ..Default::default()
            });
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut nasc = NascentTileBuilder::new(0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_000, 5_120, 10.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_120, 6_200, 2.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 4_800, 5_050, 4.0);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 2.0,
            mu_bg: 0.05,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "n0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            active_uq_norm: 1.0,
            noise_floor: 0.01,
            total_signal: 500.0,
        });

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        for strand in [Strand::Plus, Strand::Minus] {
            let extractor = BoundaryFeatureExtractor::new(&tg, strand, &calib);
            let mut scratch = FeatureScratch::default();
            let mut cache = ClusterFineCache::default();

            let (has_nasc, matched) = extractor.resolve_nascent_locus_tracks(4_000, 7_000);
            let ref_coarse =
                extractor.extract_coarse_with_nascent_override(4_000, 7_000, has_nasc, &matched);
            let mut opt_coarse = Vec::new();
            extractor.extract_coarse_with_nascent_override_into(
                4_000,
                7_000,
                has_nasc,
                &matched,
                &mut scratch,
                &mut opt_coarse,
            );
            assert_eq!(ref_coarse, opt_coarse);

            let mut ref_rev = reverse_features_time_axis(&ref_coarse, 300);
            let mut opt_rev = opt_coarse.clone();
            reverse_features_time_axis_inplace(&mut opt_rev, 300);
            assert_eq!(ref_rev, opt_rev);

            let centers = [5_005_u32, 5_215, 5_425, 6_015];
            let cache_s_i = ((centers[0] as i64) - (FINE_HALF_WINDOW as i64)).max(tg.start as i64);
            let cache_e_i = ((centers[3] as i64) - (FINE_HALF_WINDOW as i64)
                + (FINE_WINDOW_LEN as i64))
                .min(tg.end as i64);
            extractor.prepare_cluster_fine_cache(cache_s_i, cache_e_i, &mut scratch, &mut cache);

            let mut opt_fine = Vec::new();
            for &c in &centers {
                let ref_fine = extractor.extract_fine_window(c);
                extractor.extract_fine_window_from_cluster_into(
                    c,
                    &cache,
                    &mut scratch,
                    &mut opt_fine,
                );
                assert_eq!(
                    ref_fine, opt_fine,
                    "mismatch at center={c} strand={strand:?}"
                );

                ref_rev = reverse_features_time_axis(&ref_fine, FINE_WINDOW_LEN);
                opt_rev.clear();
                opt_rev.extend_from_slice(&opt_fine);
                reverse_features_time_axis_inplace(&mut opt_rev, FINE_WINDOW_LEN);
                assert_eq!(ref_rev, opt_rev);
            }
        }
    }

    #[test]
    fn ttz_support_coarse_and_fine_gate_downstream_500bp_only() {
        let chunk_s = 10_000_u32;
        let chunk_len = 120_usize; // [10_000, 11_200)
        let mut ttz_probs = vec![0.0_f32; chunk_len];
        // Place TTZ peak >= 0.40 at bin 60 (genomic [10_600, 10_610))
        ttz_probs[60] = 0.45;
        // Place sub-threshold TTZ bump at bin 90 (genomic [10_900, 10_910))
        ttz_probs[90] = 0.39;

        // Plus strand: downstream of bin 10 (10_100..10_600) includes bin 60 -> true
        assert!(has_ttz_support_coarse(
            &ttz_probs,
            chunk_len,
            10,
            Strand::Plus
        ));
        // Plus strand: bin 9 is 51 bins away (510 bp) -> false
        assert!(!has_ttz_support_coarse(
            &ttz_probs,
            chunk_len,
            9,
            Strand::Plus
        ));
        // Plus strand: bin 61 is downstream of bin 60 -> false
        assert!(!has_ttz_support_coarse(
            &ttz_probs,
            chunk_len,
            61,
            Strand::Plus
        ));

        // Minus strand: downstream of bin 110 (10_600..11_100) includes bin 60 -> true
        assert!(has_ttz_support_coarse(
            &ttz_probs,
            chunk_len,
            110,
            Strand::Minus
        ));
        // Minus strand: bin 111 is 51 bins away -> false
        assert!(!has_ttz_support_coarse(
            &ttz_probs,
            chunk_len,
            111,
            Strand::Minus
        ));
        // Sub-threshold bump at bin 90 must NOT trigger support
        assert!(!has_ttz_support_coarse(
            &ttz_probs,
            chunk_len,
            85,
            Strand::Plus
        ));

        // Fine position checks with clamping at chunk boundaries
        assert!(has_ttz_support_fine(
            &ttz_probs,
            chunk_len,
            chunk_s,
            10_105,
            Strand::Plus
        ));
        assert!(!has_ttz_support_fine(
            &ttz_probs,
            chunk_len,
            chunk_s,
            10_099,
            Strand::Plus
        ));
        assert!(has_ttz_support_fine(
            &ttz_probs,
            chunk_len,
            chunk_s,
            11_109,
            Strand::Minus
        ));
        assert!(!has_ttz_support_fine(
            &ttz_probs,
            chunk_len,
            chunk_s,
            11_110,
            Strand::Minus
        ));
        // Out-of-bounds fine positions clamp safely without panic
        assert!(!has_ttz_support_fine(
            &ttz_probs,
            chunk_len,
            chunk_s,
            9_000,
            Strand::Minus
        ));
        assert!(!has_ttz_support_fine(
            &ttz_probs,
            chunk_len,
            chunk_s,
            20_000,
            Strand::Plus
        ));
    }

    #[test]
    fn predict_strand_boundaries_suppresses_atract_in_total_rna_cohort() {
        use crate::io::FastaStore;
        use crate::nn::load_embedded_boundary_net;
        use std::io::Write;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("atract.fa");
        let fai_path = dir.path().join("atract.fa.fai");
        let mut seq = vec![b'C'; 20_000];
        // Plus gene [5_000, 5_600) with strong downstream A-tract [5_600, 5_630)
        seq[5_600..5_630].fill(b'A');
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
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

        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 20_000);
        let fasta = FastaStore::open_with_registry(&fa_path, &chrom_reg).unwrap();
        let net = load_embedded_boundary_net()
            .unwrap_or_else(|_| crate::nn::boundary_net::synthetic_boundary_net());

        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);
        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..20 {
            rna.ingest_read(&AlignedRead {
                chrom_id: chr1,
                start: 5_000,
                end: 5_600,
                blocks: smallvec![(5_000, 5_600)],
                introns: smallvec![],
                left_overhangs: smallvec![],
                right_overhangs: smallvec![],
                raw_orient: RawOrient::R1Rev,
                is_paired: false,
                is_proper_pair: false,
                mate_chrom_id: None,
                mate_start: None,
                tlen: 0,
                mapq: 60,
                nh: 1,
                is_secondary: false,
                xs_strand: None,
                mismatches: 0,
                ..Default::default()
            });
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib_polya = CohortCalibration::default();
        calib_polya.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            mu_bg: 0.05,
            pre_mrna_ratio: 0.02,
            ..Default::default()
        });
        let tg_polya = store
            .materialize_tile_group(chr1, &[0], &calib_polya)
            .unwrap();
        let pred_polya =
            predict_strand_boundaries(&tg_polya, Strand::Plus, &calib_polya, &net, Some(&fasta))
                .unwrap();

        let mut calib_total = calib_polya.clone();
        calib_total.rna[0].pre_mrna_ratio = 0.20;
        let tg_total = store
            .materialize_tile_group(chr1, &[0], &calib_total)
            .unwrap();
        let pred_total =
            predict_strand_boundaries(&tg_total, Strand::Plus, &calib_total, &net, Some(&fasta))
                .unwrap();

        let max_tes_in = |p: &BoundaryStrandPreds| -> f32 {
            let mut m = 0.0_f32;
            for (bi, &v) in p.p_tes_coarse.iter().enumerate() {
                let pos = p.start + (bi as u32) * p.bin_size;
                if (5_550..=5_630).contains(&pos) {
                    m = m.max(v);
                }
            }
            m
        };
        let m_polya = max_tes_in(&pred_polya);
        let m_total = max_tes_in(&pred_total);
        assert!(
            m_total > m_polya,
            "expected total-RNA TES prob ({m_total}) > polyA A-tract-penalized prob ({m_polya})"
        );

        // Mixed cohort (s0=polyA+, s1=total-RNA): polyA-dominated region keeps A-tract penalty,
        // while total-RNA-dominated region suppresses it.
        let mut mix_store = SketchStore::new(2, 0).unwrap();
        mix_store.register_chrom_lengths(&chrom_reg);
        let mut s0 = RnaTileBuilder::new(0);
        let mut s1 = RnaTileBuilder::new(1);
        for _ in 0..20 {
            s0.ingest_read(&AlignedRead {
                chrom_id: chr1,
                start: 5_000,
                end: 5_600,
                blocks: smallvec![(5_000, 5_600)],
                introns: smallvec![],
                left_overhangs: smallvec![],
                right_overhangs: smallvec![],
                raw_orient: RawOrient::R1Rev,
                is_paired: false,
                is_proper_pair: false,
                mate_chrom_id: None,
                mate_start: None,
                tlen: 0,
                mapq: 60,
                nh: 1,
                is_secondary: false,
                xs_strand: None,
                mismatches: 0,
                ..Default::default()
            });
        }
        for _ in 0..4 {
            s1.ingest_read(&AlignedRead {
                chrom_id: chr1,
                start: 5_000,
                end: 5_600,
                blocks: smallvec![(5_000, 5_600)],
                introns: smallvec![],
                left_overhangs: smallvec![],
                right_overhangs: smallvec![],
                raw_orient: RawOrient::R1Rev,
                is_paired: false,
                is_proper_pair: false,
                mate_chrom_id: None,
                mate_start: None,
                tlen: 0,
                mapq: 60,
                nh: 1,
                is_secondary: false,
                xs_strand: None,
                mismatches: 0,
                ..Default::default()
            });
        }
        s0.finish_into_store(&mut mix_store).unwrap();
        s1.finish_into_store(&mut mix_store).unwrap();

        let mut calib_mix = CohortCalibration::default();
        calib_mix.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            mu_bg: 0.05,
            pre_mrna_ratio: 0.02,
            ..Default::default()
        });
        calib_mix.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            mu_bg: 0.05,
            pre_mrna_ratio: 0.20,
            ..Default::default()
        });
        let tg_mix = mix_store
            .materialize_tile_group(chr1, &[0], &calib_mix)
            .unwrap();
        let ext_mix = BoundaryFeatureExtractor::new(&tg_mix, Strand::Plus, &calib_mix);
        assert!(!ext_mix.is_total_rna_dominated(5_000, 5_600, TOTAL_RNA_PRE_MRNA_MIN));

        // Flip norm_factor on s0 (polyA+ 10x deeper) so normalized total-RNA dominates:
        calib_mix.rna[0].norm_factor = 10.0;
        let ext_mix_tot = BoundaryFeatureExtractor::new(&tg_mix, Strand::Plus, &calib_mix);
        assert!(ext_mix_tot.is_total_rna_dominated(5_000, 5_600, TOTAL_RNA_PRE_MRNA_MIN));
    }

    #[test]
    fn long_read_tes_bayes_prior_boosts_verified_vetoes_atract_and_rescues_with_ttz() {
        use crate::types::{LongReadCalibration, LongReadTileSketch};
        use std::io::Write;
        use tempfile::TempDir;

        // Reference (4000 bp):
        // - Site A at 1000 (+): canonical AATAAA at 975..981, clean downstream -> BOOSTED!
        // - Site B at 2000 (+): genomic A-tract [2000..2010), no PAS, NO TTZ -> VETOED!
        // - Site C at 3000 (+): genomic A-tract [3000..3010), no PAS, WITH TTZ >= 0.45 -> RESCUED!
        let mut seq = vec![b'C'; 4000];
        seq[975..981].copy_from_slice(b"AATAAA");
        seq[2000..2010].copy_from_slice(b"AAAAAAAAAA");
        seq[3000..3010].copy_from_slice(b"AAAAAAAAAA");
        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("ref.fa");
        let fai_path = dir.path().join("ref.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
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
        let fa = FastaStore::open_with_registry(&fa_path, &reg).unwrap();

        let tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 4000,
            tile_indices: vec![0],
            long_read_samples: vec![LongReadTileSketch {
                tes_ends: vec![
                    (999, Strand::Plus, 5.0),
                    (1999, Strand::Plus, 6.0),
                    (2999, Strand::Plus, 6.0),
                ],
                polya_tes_ends: vec![
                    (999, Strand::Plus, 3.0),
                    (1999, Strand::Plus, 4.0),
                    (2999, Strand::Plus, 4.0),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        calib.long_reads.push(LongReadCalibration::default());

        let total_bins = 400usize; // [0, 4000) at 10 bp bins
        let mut p_tes_coarse = vec![0.0f32; total_bins];
        p_tes_coarse[100] = 0.40;
        p_tes_coarse[200] = 0.40;
        p_tes_coarse[300] = 0.40;
        let mut p_ttz_coarse = vec![0.0f32; total_bins];
        p_ttz_coarse[310] = 0.65; // downstream nascent TTZ cleavage drop for Site C!
        let state_probs_coarse = vec![[0.10, 0.90, 0.0, 0.0]; total_bins];
        let mut refined_tes = vec![(1002, 0.45), (2002, 0.45), (3002, 0.45)];

        apply_long_read_tes_bayes_prior(
            &tg,
            Strand::Plus,
            &calib,
            Some(&fa),
            0,
            4000,
            total_bins,
            &mut p_tes_coarse,
            &p_ttz_coarse,
            &state_probs_coarse,
            &mut refined_tes,
        );

        // Site A boosted cleanly!
        assert!(
            p_tes_coarse[100] > 0.85,
            "Site A coarse should boost: {}",
            p_tes_coarse[100]
        );
        assert!(
            refined_tes[0].1 > 0.85,
            "Site A refined should boost: {}",
            refined_tes[0].1
        );
        // Site B (A-tract without PAS or TTZ) strictly vetoed (bit-unchanged)!
        assert_eq!(p_tes_coarse[200], 0.40);
        assert_eq!(refined_tes[1].1, 0.45);
        // Site C (A-tract rescued by nascent TTZ drop) boosted!
        assert!(
            p_tes_coarse[300] > 0.85,
            "Site C rescued by TTZ should boost: {}",
            p_tes_coarse[300]
        );
        assert!(
            refined_tes[2].1 > 0.85,
            "Site C refined should boost: {}",
            refined_tes[2].1
        );

        // Short-read-only TileGroup (`long_read_samples` empty): 0-byte invariant!
        let empty_tg = TileGroup {
            chrom_id: 0,
            start: 0,
            end: 4000,
            tile_indices: vec![0],
            ..Default::default()
        };
        let mut p_sr = vec![0.40f32; total_bins];
        let mut r_sr = vec![(1002, 0.45)];
        apply_long_read_tes_bayes_prior(
            &empty_tg,
            Strand::Plus,
            &calib,
            Some(&fa),
            0,
            4000,
            total_bins,
            &mut p_sr,
            &p_ttz_coarse,
            &state_probs_coarse,
            &mut r_sr,
        );
        assert_eq!(p_sr, vec![0.40f32; total_bins]);
        assert_eq!(r_sr, vec![(1002, 0.45)]);
    }
}
