use std::collections::BTreeSet;

use crate::io::fasta::FastaStore;
use crate::types::{
    CohortCalibration, FastHashMap, GuideTranscript, JunctionKey, JunctionStats, RnaCalibration,
    Strand,
};

/// Result of the exact-Bayes splice junction log-odds filter.
#[derive(Clone, Debug, PartialEq)]
pub struct FilteredJunction {
    pub key: JunctionKey,
    pub cov_per_sample: Vec<f32>,
    pub total_support: f32,
    pub llr: f32,
    pub overhang_entropy: f32,
    pub canonical_logodds: f32,
    pub active_sample_frac: f32,
    pub is_guide: bool,
}

/// Result of the nascent-calibrated intron retention NB LLR filter.
#[derive(Clone, Debug, PartialEq)]
pub struct RetainedIntronCandidate {
    pub donor: u32,
    pub acceptor: u32,
    pub cov_per_sample: Vec<f32>,
    pub mu_pre_per_sample: Vec<f32>,
    pub llr: f32,
}

#[inline]
fn complement_base(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        _ => b'N',
    }
}

#[inline]
fn revcomp_dinuc(d: [u8; 2]) -> [u8; 2] {
    [complement_base(d[1]), complement_base(d[0])]
}

#[inline]
fn score_canonical_pair(donor_di: [u8; 2], acc_di: [u8; 2]) -> f32 {
    match (&donor_di, &acc_di) {
        (b"GT", b"AG") => 2.5,
        (b"GC", b"AG") => 1.0,
        (b"AT", b"AC") => 0.5,
        _ => -3.5,
    }
}

/// Exact FASTA splice dinucleotide log-odds prior:
/// `GT-AG` +2.5, `GC-AG` +1.0, `AT-AC` +0.5, non-canonical -3.5; `0.0` if `fasta.is_none()`.
pub fn splice_dinucleotide_logodds(
    fasta: Option<&FastaStore>,
    chrom_id: usize,
    donor: u32,
    acceptor: u32,
    strand: Strand,
) -> f32 {
    let Some(fa) = fasta else {
        return 0.0;
    };
    if acceptor < donor.saturating_add(4) {
        return 0.0;
    }
    let Some(left) = fa.get_seq(chrom_id, donor, donor + 2) else {
        return 0.0;
    };
    let Some(right) = fa.get_seq(chrom_id, acceptor - 2, acceptor) else {
        return 0.0;
    };
    if left.len() < 2 || right.len() < 2 {
        return 0.0;
    }
    let l = [left[0].to_ascii_uppercase(), left[1].to_ascii_uppercase()];
    let r = [right[0].to_ascii_uppercase(), right[1].to_ascii_uppercase()];

    match strand {
        Strand::Plus => score_canonical_pair(l, r),
        Strand::Minus => score_canonical_pair(revcomp_dinuc(r), revcomp_dinuc(l)),
        Strand::Unstranded => {
            let plus_score = score_canonical_pair(l, r);
            let minus_score = score_canonical_pair(revcomp_dinuc(r), revcomp_dinuc(l));
            plus_score.max(minus_score)
        }
    }
}

/// Maps `JunctionStats::overhang_hist` 8 buckets (`0..=1, 2..=3, 4..=5, 6..=7, 8..=11, 12..=15, 16..=23, 24+`)
/// into `JunctionErrorModel::fpr_by_overhang` (`[f32; 16]`).
fn effective_overhang_fpr(stats: &JunctionStats, fpr_by_overhang: &[f32; 16]) -> f32 {
    const BUCKET_TO_IDX: [usize; 8] = [0, 2, 4, 6, 9, 13, 15, 15];
    let max_min_ov = stats.max_left_overhang.min(stats.max_right_overhang);
    let max_idx = if max_min_ov == 0 {
        0
    } else {
        (max_min_ov.min(16) - 1) as usize
    };
    let best_fpr = fpr_by_overhang[max_idx].clamp(1e-5, 0.9);

    let hist_sum: u32 = stats.overhang_hist.iter().map(|&c| c as u32).sum();
    if hist_sum == 0 {
        return best_fpr;
    }
    let mut weighted_fpr = 0.0f32;
    for (b, &cnt) in stats.overhang_hist.iter().enumerate() {
        if cnt > 0 {
            weighted_fpr += (cnt as f32) * fpr_by_overhang[BUCKET_TO_IDX[b]].clamp(1e-5, 0.9);
        }
    }
    let mean_fpr = (weighted_fpr / (hist_sum as f32)).clamp(1e-5, 0.9);
    // Blend geometric mean of weighted FPR and best-anchor FPR so a genuine junction with
    // mostly long overhangs is not penalized by one short-overhang read, while 1-read
    // short-overhang errors retain high FPR.
    (best_fpr * mean_fpr).sqrt().clamp(1e-5, 0.9)
}

/// Computes normalized Shannon entropy `[0.0, 1.0]` of the overhang histogram across cohorts.
pub fn compute_overhang_entropy(overhang_hist: &[u32; 8]) -> f32 {
    let total: u32 = overhang_hist.iter().sum();
    if total <= 1 {
        return 0.0;
    }
    let tf = total as f32;
    let mut h = 0.0f32;
    for &c in overhang_hist {
        if c > 0 {
            let p = (c as f32) / tf;
            h -= p * p.ln();
        }
    }
    let max_h = (8.0f32).ln();
    (h / max_h).clamp(0.0, 1.0)
}

/// Exact-Bayes multi-sample splice junction log-odds filter.
///
/// Retains a junction iff `LLR >= ln(MDL_bit_cost)`, OR if it belongs to an overlapping
/// `-G` `GuideTranscript` (when supported by `>= 1` read or guide-seeded for $P_0$).
pub fn filter_junctions(
    junctions_per_sample: &[Vec<(JunctionKey, JunctionStats)>],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
    locus_start: u32,
    locus_end: u32,
    guides: &[GuideTranscript],
) -> Vec<FilteredJunction> {
    let n_samples = junctions_per_sample.len().max(calib.rna.len());
    filter_junctions_with_context(
        junctions_per_sample,
        calib,
        fasta,
        chrom_id,
        locus_start,
        locus_end,
        guides,
        n_samples,
        None,
    )
}

/// Exact-Bayes multi-sample splice junction log-odds filter with locus-level active sample count
/// Per-sample sense RLE coverage slices passed into junction filtering.
pub type SampleSenseCovs<'a> = &'a [&'a [(u32, u32, f32)]];

/// and local sense exon coverage for non-canonical fractional-depth guarding.
#[allow(clippy::too_many_arguments)]
pub fn filter_junctions_with_context(
    junctions_per_sample: &[Vec<(JunctionKey, JunctionStats)>],
    calib: &CohortCalibration,
    fasta: Option<&FastaStore>,
    chrom_id: usize,
    locus_start: u32,
    locus_end: u32,
    guides: &[GuideTranscript],
    locus_active_samples: usize,
    sense_covs: Option<SampleSenseCovs<'_>>,
) -> Vec<FilteredJunction> {
    let n_samples = junctions_per_sample.len().max(calib.rna.len());
    if n_samples == 0 || (guides.is_empty() && junctions_per_sample.iter().all(|v| v.is_empty())) {
        return Vec::new();
    }

    let mut guide_juncs: BTreeSet<JunctionKey> = BTreeSet::new();
    for g in guides {
        if g.chrom_id != chrom_id || g.end <= locus_start || g.start >= locus_end {
            continue;
        }
        for &(d, a) in &g.introns {
            if d < a && d >= locus_start && a <= locus_end {
                guide_juncs.insert(JunctionKey {
                    donor: d,
                    acceptor: a,
                    strand: g.strand,
                });
            }
        }
    }

    let mut flat: Vec<(JunctionKey, usize, &JunctionStats)> = Vec::new();
    for (s, sample_juncs) in junctions_per_sample.iter().enumerate() {
        for (jk, st) in sample_juncs {
            if jk.donor >= jk.acceptor || jk.donor < locus_start || jk.acceptor > locus_end {
                continue;
            }
            flat.push((*jk, s, st));
        }
    }
    flat.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let guide_vec: Vec<JunctionKey> = guide_juncs.into_iter().collect();

    let locus_len = locus_end.saturating_sub(locus_start).max(64) as f32;
    let mdl_bit_cost = (2.0 * locus_len.log2()).max(4.0);
    let mdl_thresh = mdl_bit_cost.ln();
    let depth_deficit = calib.low_depth_deficit();
    let shallow_alpha = calib.low_depth_alpha();

    let default_calib = RnaCalibration::default();
    let mut out = Vec::with_capacity(guide_vec.len() + flat.len().min(64));

    let mut fi = 0usize;
    let mut gi = 0usize;
    while fi < flat.len() || gi < guide_vec.len() {
        let (jk, is_guide, has_flat) = match (flat.get(fi), guide_vec.get(gi)) {
            (Some(f), Some(g)) => match f.0.cmp(g) {
                std::cmp::Ordering::Less => (f.0, false, true),
                std::cmp::Ordering::Greater => {
                    gi += 1;
                    (*g, true, false)
                }
                std::cmp::Ordering::Equal => {
                    gi += 1;
                    (f.0, true, true)
                }
            },
            (Some(f), None) => (f.0, false, true),
            (None, Some(g)) => {
                gi += 1;
                (*g, true, false)
            }
            (None, None) => break,
        };

        let canonical_logodds =
            splice_dinucleotide_logodds(fasta, chrom_id, jk.donor, jk.acceptor, jk.strand);

        let mut cov_per_sample = vec![0.0f32; n_samples];
        let mut hist_sum = [0u32; 8];
        let mut total_support = 0.0f32;
        let mut total_reads: u32 = 0;
        let mut active_samples = 0usize;
        let mut sample_llr_sum = 0.0f32;
        let mut supported_samples = 0usize;
        let mut max_overhang: u16 = 0;

        if has_flat {
            let group_start = fi;
            while fi < flat.len() && flat[fi].0 == jk {
                fi += 1;
            }
            let group = &flat[group_start..fi];
            let mut k = 0usize;
            while k < group.len() {
                let s = group[k].1;
                let k_start = k;
                while k < group.len() && group[k].1 == s {
                    k += 1;
                }
                let mut merged_buf;
                let st: &JunctionStats = if k - k_start == 1 {
                    group[k_start].2
                } else {
                    merged_buf = group[k_start].2.clone();
                    for item in &group[(k_start + 1)..k] {
                        merged_buf.merge(item.2);
                    }
                    &merged_buf
                };

                let w_s = st.total_weight();
                cov_per_sample[s] = w_s;
                total_support += w_s;
                total_reads = total_reads.saturating_add(st.read_count);
                if w_s <= 0.0 && st.read_count == 0 {
                    continue;
                }
                active_samples += 1;
                max_overhang = max_overhang.max(st.max_left_overhang.min(st.max_right_overhang));
                for b in 0..8 {
                    hist_sum[b] = hist_sum[b].saturating_add(st.overhang_hist[b] as u32);
                }

                let rc = calib.rna.get(s).unwrap_or(&default_calib);
                let p_err = effective_overhang_fpr(st, &rc.junction_error_model.fpr_by_overhang);
                let per_read_llr = ((1.0 - p_err) / p_err).ln();
                let mm_penalty = rc.junction_error_model.mismatch_odds_slope * st.mismatch_sum;
                let s_llr = w_s * per_read_llr - mm_penalty;
                sample_llr_sum += s_llr;
                if s_llr > 0.0 && w_s >= 0.5 {
                    supported_samples += 1;
                }
            }
        }

        // Non-canonical fractional-depth guard: reject low-fraction cryptic alignment artifacts
        // inside deep exons (e.g. XIST giant exons) unless corroborated at >= 1.5% local depth.
        let compute_local_depth = || -> f32 {
            if let Some(covs) = sense_covs {
                covs.iter()
                    .map(|cov| {
                        let left = rle_mean(cov, jk.donor.saturating_sub(50), jk.donor);
                        let right = rle_mean(cov, jk.acceptor, jk.acceptor.saturating_add(50));
                        left.max(right)
                    })
                    .fold(0.0_f32, f32::max)
            } else {
                0.0
            }
        };
        if !is_guide && canonical_logodds < 0.0 {
            let sample_ok = if n_samples >= 2 {
                supported_samples >= 2
            } else {
                total_reads >= 5
            };
            if !sample_ok || total_support < 5.0 {
                continue;
            }
            let local_depth = compute_local_depth();
            if total_support < 5.0_f32.max(0.015 * local_depth) {
                continue;
            }
        }

        // Ultra-long ultra-low-fraction exon-to-exon chimeric junction guard: reject <=4-read
        // >25 kb junctions at <0.5% of >=100x flanking depth ONLY when BOTH sides of the donor
        // and BOTH sides of the acceptor sit inside continuous deep exons (>=50x and >=35% of
        // outer flank — no splice drop into an intron, e.g. NEAT1->MALAT1 RT chimeras).
        if !is_guide && jk.acceptor.saturating_sub(jk.donor) > 25_000 && total_reads <= 4 {
            if let Some(covs) = sense_covs {
                let req_stranded = jk.strand != Strand::Unstranded
                    && calib
                        .rna
                        .iter()
                        .any(|r| r.strand_mode != crate::types::StrandMode::Unstranded);
                let is_exon_to_exon_chimera = covs.iter().enumerate().any(|(s, cov)| {
                    if req_stranded
                        && calib
                            .rna
                            .get(s)
                            .map(|r| r.strand_mode)
                            .unwrap_or(crate::types::StrandMode::Unstranded)
                            == crate::types::StrandMode::Unstranded
                    {
                        return false;
                    }
                    let d_out = rle_mean(cov, jk.donor.saturating_sub(50), jk.donor);
                    let d_in = rle_mean(cov, jk.donor, jk.donor.saturating_add(50));
                    let a_in = rle_mean(cov, jk.acceptor.saturating_sub(50), jk.acceptor);
                    let a_out = rle_mean(cov, jk.acceptor, jk.acceptor.saturating_add(50));
                    let local_depth = d_out.max(a_out);
                    local_depth >= 100.0
                        && d_in >= 50.0
                        && a_in >= 50.0
                        && d_in >= 0.35 * d_out
                        && a_in >= 0.35 * a_out
                        && total_support < 0.005 * local_depth
                });
                if is_exon_to_exon_chimera {
                    continue;
                }
            }
        }

        // Multi-sample reproducibility bonus across independent samples (never penalizes 1-of-N)
        let repro_bonus = if supported_samples > 1 {
            ((supported_samples - 1) as f32) * 0.75
        } else {
            0.0
        };

        // Sequencing/mapping error null prior before read/dinucleotide evidence.
        // Single-read junctions in multi-sample cohorts or spanning >10 kb are overwhelmingly
        // readthrough/chimeric mapping artifacts at standard depth (>= 1.5 bp/bp). At low depth
        // (< 1.5 bp/bp), Poisson-Bayes prior log-odds of clean canonical junctions rise smoothly
        // as ~0.85 * ln(D_ref / d) while non-canonical and short-overhang artifacts keep strict filtering.
        const NULL_PRIOR_LOGODDS: f32 = -3.5;
        let ilen = jk.acceptor.saturating_sub(jk.donor);
        let is_clean_canon_shallow = shallow_alpha > 0.0
            && ((canonical_logodds >= 0.5 && max_overhang >= 8)
                || (fasta.is_none() && max_overhang >= 10));
        let null_prior = if is_clean_canon_shallow {
            if canonical_logodds >= 0.5 {
                (NULL_PRIOR_LOGODDS + (0.85 * depth_deficit).min(3.5)).min(0.0)
            } else {
                (NULL_PRIOR_LOGODDS + (0.50 * depth_deficit).min(2.0)).min(-1.5)
            }
        } else {
            NULL_PRIOR_LOGODDS
        };
        let singleton_penalty = if total_reads < 2 {
            if is_clean_canon_shallow
                && canonical_logodds >= 0.5
                && ilen
                    <= if shallow_alpha >= 0.5 && canonical_logodds >= 2.0 && max_overhang >= 12 {
                        100_000
                    } else {
                        50_000
                    }
            {
                if locus_active_samples >= 2 {
                    -4.5 * (1.0 - shallow_alpha)
                } else {
                    0.0
                }
            } else if canonical_logodds >= 2.0 && max_overhang >= 12 && ilen <= 50_000 {
                if locus_active_samples >= 2 {
                    -4.5
                } else {
                    0.0
                }
            } else if n_samples >= 2 || ilen > 10_000 {
                -4.5
            } else {
                0.0
            }
        } else {
            0.0
        };
        let llr = sample_llr_sum + repro_bonus + canonical_logodds + null_prior + singleton_penalty;

        if is_guide || llr >= mdl_thresh {
            let overhang_entropy = compute_overhang_entropy(&hist_sum);
            let active_sample_frac = (active_samples as f32) / (n_samples as f32);
            out.push(FilteredJunction {
                key: jk,
                cov_per_sample,
                total_support,
                llr,
                overhang_entropy,
                canonical_logodds,
                active_sample_frac,
                is_guide,
            });
        }
    }

    out
}

/// Computes `(mean, cv)` over `[start, end)` from a sorted non-overlapping RLE coverage slice.
pub fn rle_mean_and_cv(rle: &[(u32, u32, f32)], start: u32, end: u32) -> (f32, f32) {
    if end <= start {
        return (0.0, 0.0);
    }
    let len = (end - start) as f64;
    let idx = rle.partition_point(|seg| seg.1 <= start);
    let mut sum1 = 0.0f64;
    let mut sum2 = 0.0f64;
    for &(s, e, d) in &rle[idx..] {
        if s >= end {
            break;
        }
        let ov_s = s.max(start);
        let ov_e = e.min(end);
        if ov_e > ov_s && d > 0.0 {
            let ov = (ov_e - ov_s) as f64;
            let df = d as f64;
            sum1 += ov * df;
            sum2 += ov * df * df;
        }
    }
    let mean = sum1 / len;
    if end - start <= 1 {
        return (mean as f32, 0.0);
    }
    let var = (sum2 / len - mean * mean).max(0.0);
    let cv = var.sqrt() / (mean + 1e-3);
    (mean as f32, cv as f32)
}

/// Computes mean coverage over `[start, end)` from a sorted non-overlapping RLE coverage slice.
#[inline]
pub fn rle_mean(rle: &[(u32, u32, f32)], start: u32, end: u32) -> f32 {
    if end <= start {
        return 0.0;
    }
    let len = (end - start) as f64;
    let idx = rle.partition_point(|seg| seg.1 <= start);
    let mut sum1 = 0.0f64;
    for &(s, e, d) in &rle[idx..] {
        if s >= end {
            break;
        }
        let ov_s = s.max(start);
        let ov_e = e.min(end);
        if ov_e > ov_s && d > 0.0 {
            sum1 += ((ov_e - ov_s) as f64) * (d as f64);
        }
    }
    (sum1 / len) as f32
}

/// Computes mean nascent signal over `[start, end)` from sorted 10-bp bin-mean points `(bin_start, val)`.
pub fn bins_10bp_mean(bins: &[(u32, f32)], start: u32, end: u32) -> f32 {
    if end <= start || bins.is_empty() {
        return 0.0;
    }
    let len = (end - start) as f64;
    let first_bin = (start / 10) * 10;
    let idx = bins.partition_point(|&(b, _)| b < first_bin);
    let mut sum = 0.0f64;
    for &(b, val) in &bins[idx..] {
        if b >= end {
            break;
        }
        let ov_s = b.max(start);
        let ov_e = (b + 10).min(end);
        if ov_e > ov_s && val > 0.0 {
            sum += ((ov_e - ov_s) as f64) * (val as f64);
        }
    }
    (sum / len) as f32
}

/// Negative-Binomial log-likelihood up to data-only constants:
/// `y * ln(alpha * mu / (1 + alpha * mu)) - (1 / alpha) * ln(1 + alpha * mu)`.
#[inline]
pub fn nb_loglik_core(y: f64, mu: f64, alpha: f64) -> f64 {
    let a = alpha.clamp(1e-4, 100.0);
    let m = mu.max(1e-6);
    let am = a * m;
    let r = 1.0 / a;
    let term1 = if y > 0.0 {
        y * (am / (1.0 + am)).ln()
    } else {
        0.0
    };
    let term2 = r * (1.0 + am).ln();
    term1 - term2
}

/// Computes `(mu_pre_per_sample, flank_mean_per_sample)` for intronic interval `(donor, acceptor)`
/// using matched active nascent slope `beta_nasc * r_nasc + mu_bg` or RNA-only fallback
/// `pre_mrna_ratio * flank_mean + mu_bg`.
pub fn compute_intron_mu_pre_and_flank(
    donor: u32,
    acceptor: u32,
    rna_sense_cov: &[&[(u32, u32, f32)]],
    nasc_sense_10bp: &[&[(u32, f32)]],
    has_nascent_locus: bool,
    nasc_active_per_track: &[bool],
    calib: &CohortCalibration,
) -> (Vec<f32>, Vec<f32>) {
    let n_rna = rna_sense_cov.len();
    let default_calib = RnaCalibration::default();
    let mut mu_pre_per_sample = Vec::with_capacity(n_rna);
    let mut flank_per_sample = Vec::with_capacity(n_rna);

    let ilen = acceptor.saturating_sub(donor);
    let trim = if ilen >= 100 {
        25
    } else if ilen >= 40 {
        10
    } else {
        0
    };
    let int_s = donor.saturating_add(trim);
    let int_e = acceptor.saturating_sub(trim).max(int_s);

    for (s, rna_cov) in rna_sense_cov.iter().enumerate().take(n_rna) {
        let rc = calib.rna.get(s).unwrap_or(&default_calib);
        let left_flank = rle_mean(rna_cov, donor.saturating_sub(200), donor);
        let right_flank = rle_mean(rna_cov, acceptor, acceptor.saturating_add(200));
        let flank_mean = 0.5 * (left_flank + right_flank);
        flank_per_sample.push(flank_mean);

        let mut matched_pre_sum = 0.0f32;
        let mut matched_cnt = 0usize;
        if has_nascent_locus && int_e > int_s {
            for (m, n10) in nasc_sense_10bp.iter().enumerate() {
                let is_active = nasc_active_per_track.get(m).copied().unwrap_or(false);
                if is_active && calib.affinity.is_matched(s, m) {
                    let beta = calib
                        .affinity
                        .beta_nasc
                        .get(s)
                        .and_then(|row| row.get(m))
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0);
                    let r_nasc = bins_10bp_mean(n10, int_s, int_e);
                    matched_pre_sum += beta * r_nasc;
                    matched_cnt += 1;
                }
            }
        }

        let mu_pre = if matched_cnt > 0 {
            let nasc_pre = matched_pre_sum / (matched_cnt as f32);
            let rna_floor = 0.5 * rc.pre_mrna_ratio * flank_mean;
            nasc_pre.max(rna_floor) + rc.mu_bg
        } else {
            rc.pre_mrna_ratio * flank_mean + rc.mu_bg
        };
        mu_pre_per_sample.push(mu_pre);
    }

    (mu_pre_per_sample, flank_per_sample)
}

/// Nascent-calibrated intron retention filter.
///
/// For each intronic interval `I = (donor, acceptor)` and each RNA sample `s`:
/// - Computes expected co-transcriptional pre-mRNA level `\hat{\mu}_{pre}^{(s)}(I)`:
///   - If sample `s` has matched active nascent track(s) at the locus (`has_nascent_locus` and
///     `calib.affinity.is_matched(s, m)` with `nasc_active_per_track[m]`):
///     `mean_m(\hat{\beta}_{nasc}^{(s,m)} * r_{nasc}^{(m)}(I)) + \hat{\mu}_{bg}^{(s)}`.
///   - Otherwise (RNA-only or unmatched condition fallback):
///     `\hat{\rho}_{pre-mRNA}^{(s)} * \bar{c}_{flank}^{(s)}(I) + \hat{\mu}_{bg}^{(s)}`.
/// - Tests Negative-Binomial LLR of observed intronic coverage `c_I^{(s)}` over
///   `\hat{\mu}_{pre}^{(s)}(I)` across expressed samples; emits `RetainedIntronCandidate` iff
///   total LLR exceeds edge MDL bit cost.
pub fn filter_retained_introns(
    introns: &[(u32, u32)],
    rna_sense_cov: &[&[(u32, u32, f32)]],
    nasc_sense_10bp: &[&[(u32, f32)]],
    has_nascent_locus: bool,
    nasc_active_per_track: &[bool],
    calib: &CohortCalibration,
    num_nodes_est: usize,
) -> Vec<RetainedIntronCandidate> {
    filter_retained_introns_and_baselines(
        introns,
        rna_sense_cov,
        nasc_sense_10bp,
        has_nascent_locus,
        nasc_active_per_track,
        calib,
        num_nodes_est,
    )
    .0
}

pub(crate) type UnretainedBaselineMap = FastHashMap<(u32, u32), (Vec<f32>, Vec<f32>)>;

/// Single-pass intron retention filter that also returns `(mu_pre, flank_mean)` baselines for
/// un-retained introns and precomputed `(d+trim, a-trim)` intron coverage vectors for `ilen >= 100 || ilen < 40`.
pub(crate) fn filter_retained_introns_and_baselines(
    introns: &[(u32, u32)],
    rna_sense_cov: &[&[(u32, u32, f32)]],
    nasc_sense_10bp: &[&[(u32, f32)]],
    has_nascent_locus: bool,
    nasc_active_per_track: &[bool],
    calib: &CohortCalibration,
    num_nodes_est: usize,
) -> (
    Vec<RetainedIntronCandidate>,
    UnretainedBaselineMap,
    Vec<Vec<f32>>,
) {
    let n_rna = rna_sense_cov.len();
    if n_rna == 0 || introns.is_empty() {
        return (Vec::new(), FastHashMap::default(), Vec::new());
    }

    let edge_mdl_cost = ((num_nodes_est.max(4) as f32).ln() * 2.0).max(3.0) as f64;
    let default_calib = RnaCalibration::default();
    let mut out = Vec::new();
    let mut unretained_baselines: UnretainedBaselineMap = FastHashMap::default();
    let mut intron_cov_cache: Vec<Vec<f32>> = Vec::with_capacity(introns.len());
    let mut nasc_means_buf: Vec<f32> = Vec::with_capacity(nasc_sense_10bp.len());

    for &(donor, acceptor) in introns {
        if donor >= acceptor {
            intron_cov_cache.push(vec![0.0f32; n_rna]);
            continue;
        }
        let ilen = acceptor - donor;
        let trim = if ilen >= 100 {
            25
        } else if ilen >= 40 {
            10
        } else {
            0
        };
        let int_s = donor + trim;
        let int_e = acceptor - trim;
        if int_e <= int_s {
            intron_cov_cache.push(vec![0.0f32; n_rna]);
            continue;
        }

        // Effective independent 50-bp window observations across the intron (capped so long
        // introns cannot accumulate artificial LLR purely from length under pre-mRNA)
        let l_eff = ((int_e - int_s) as f64 / 50.0).clamp(1.0, 10.0);

        nasc_means_buf.clear();
        if has_nascent_locus {
            for (m, n10) in nasc_sense_10bp.iter().enumerate() {
                let is_active = nasc_active_per_track.get(m).copied().unwrap_or(false);
                if is_active {
                    nasc_means_buf.push(bins_10bp_mean(n10, int_s, int_e));
                } else {
                    nasc_means_buf.push(0.0);
                }
            }
        }

        let mut cov_per_sample = Vec::with_capacity(n_rna);
        let mut mu_pre_per_sample = Vec::with_capacity(n_rna);
        let mut flank_per_sample = Vec::with_capacity(n_rna);
        let mut total_llr = 0.0f64;
        let mut any_expressed_above_bg = false;

        for (s, rna_cov) in rna_sense_cov.iter().enumerate().take(n_rna) {
            let rc = calib.rna.get(s).unwrap_or(&default_calib);
            let (c_intron, c_cv) = rle_mean_and_cv(rna_cov, int_s, int_e);
            cov_per_sample.push(c_intron);

            let left_flank = rle_mean(rna_cov, donor.saturating_sub(200), donor);
            let right_flank = rle_mean(rna_cov, acceptor, acceptor.saturating_add(200));
            let flank_mean = 0.5 * (left_flank + right_flank);
            flank_per_sample.push(flank_mean);

            // Compute nascent-calibrated pre-mRNA baseline if sample s has matched active nascent tracks
            let mut matched_pre_sum = 0.0f32;
            let mut matched_cnt = 0usize;
            if has_nascent_locus {
                for (m, &r_nasc) in nasc_means_buf.iter().enumerate() {
                    let is_active = nasc_active_per_track.get(m).copied().unwrap_or(false);
                    if is_active && calib.affinity.is_matched(s, m) {
                        let beta = calib
                            .affinity
                            .beta_nasc
                            .get(s)
                            .and_then(|row| row.get(m))
                            .copied()
                            .unwrap_or(0.0)
                            .max(0.0);
                        matched_pre_sum += beta * r_nasc;
                        matched_cnt += 1;
                    }
                }
            }

            let mu_pre = if matched_cnt > 0 {
                let nasc_pre = matched_pre_sum / (matched_cnt as f32);
                let rna_floor = 0.5 * rc.pre_mrna_ratio * flank_mean;
                nasc_pre.max(rna_floor) + rc.mu_bg
            } else {
                rc.pre_mrna_ratio * flank_mean + rc.mu_bg
            };
            mu_pre_per_sample.push(mu_pre);

            // Require:
            // 1) Signal well above background & locus pre-mRNA baseline (> 1.5 * mu_pre)
            // 2) Continuous uniform coverage across the intron (cv <= 0.90, and >= 8% on both ends)
            // 3) Conservative retention fraction (>= 25% of flanking exon in BOTH RNA-only and Joint
            //    modes) so 15-24% pre-mRNA with sparse nascent signal never spawns false RetainedIntron edges.
            let min_frac = 0.25_f32;
            let min_frac_ok = flank_mean <= rc.mu_bg || c_intron >= min_frac * flank_mean;
            let ends_continuous = int_e - int_s < 50 || flank_mean <= rc.mu_bg || {
                let l_in = rle_mean(rna_cov, int_s, int_s + 25);
                let r_in = rle_mean(rna_cov, int_e - 25, int_e);
                l_in >= 0.08 * flank_mean && r_in >= 0.08 * flank_mean
            };

            if c_intron > (2.0 * rc.mu_bg).max(0.2)
                && c_intron > 1.5 * mu_pre
                && c_cv <= 0.90
                && min_frac_ok
                && ends_continuous
            {
                any_expressed_above_bg = true;
                let y = (c_intron as f64) * l_eff;
                let mu0 = (mu_pre.max(1e-4) as f64) * l_eff;
                let mu1 = (c_intron.max(mu_pre).max(1e-4) as f64) * l_eff;
                let alpha = rc.alpha_bg.clamp(0.10, 2.0) as f64;
                let llr_s =
                    (nb_loglik_core(y, mu1, alpha) - nb_loglik_core(y, mu0, alpha)).max(0.0);
                total_llr += llr_s;
            }
        }

        if (40..100).contains(&ilen) {
            let mut full_cov = Vec::with_capacity(n_rna);
            for rna_cov in rna_sense_cov.iter().take(n_rna) {
                full_cov.push(rle_mean(rna_cov, donor, acceptor));
            }
            intron_cov_cache.push(full_cov);
        } else {
            intron_cov_cache.push(cov_per_sample.clone());
        }

        if any_expressed_above_bg && total_llr > edge_mdl_cost {
            out.push(RetainedIntronCandidate {
                donor,
                acceptor,
                cov_per_sample,
                mu_pre_per_sample,
                llr: total_llr as f32,
            });
        } else {
            unretained_baselines.insert((donor, acceptor), (mu_pre_per_sample, flank_per_sample));
        }
    }

    (out, unretained_baselines, intron_cov_cache)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NascentCalibration, SampleAffinityMatrix};

    #[test]
    fn b2_joint_mode_sparse_nascent_floors_mu_pre_and_keeps_conservative_min_frac() {
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "s0".into(),
            mu_bg: 0.05,
            alpha_bg: 0.25,
            pre_mrna_ratio: 0.20,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "n0".into(),
            noise_floor: 0.01,
            active_uq_norm: 1.0,
            ..Default::default()
        });
        let mut aff = SampleAffinityMatrix::new(1, 1);
        aff.matched[0][0] = true;
        aff.beta_nasc[0][0] = 2.0;
        calib.affinity = aff;

        // Flanking exons = 200 bp at 100x each so ±200 bp flank_mean == 100.0 exactly.
        // Intron A (300..800): 18x pre-mRNA (18% < 0.25) with ZERO nascent bins inside intron!
        //   Old code: mu_pre = 0 + 0.05 = 0.05, min_frac = 0.15 -> false RetainedIntron!
        //   B2 fix:   mu_pre = max(0, 0.5*0.20*100) + 0.05 = 10.05, min_frac = 0.25 -> REJECTED!
        // Intron B (1000..1500): 14x pre-mRNA with sparse nascent 0.1 -> mu_pre = max(0.2, 10.0)+0.05 = 10.05 -> 14 < 1.5*10.05 -> REJECTED!
        // Intron C (1700..2200): 40x true retained intron (40% >= 0.25, 40 > 1.5*10.05) -> KEPT!
        let rna_cov = vec![
            (100, 300, 100.0),
            (300, 800, 18.0),
            (800, 1000, 100.0),
            (1000, 1500, 14.0),
            (1500, 1700, 100.0),
            (1700, 2200, 40.0),
            (2200, 2400, 100.0),
        ];
        // Sparse nascent only in intron B at 0.1
        let nasc_10bp = vec![(1100, 0.1), (1200, 0.1)];

        let (mu_a, _) = compute_intron_mu_pre_and_flank(
            300,
            800,
            &[&rna_cov],
            &[&nasc_10bp],
            true,
            &[true],
            &calib,
        );
        assert!(
            (mu_a[0] - 10.05).abs() < 1e-4,
            "expected floored mu_pre=10.05 when nascent is 0 inside intron, got {}",
            mu_a[0]
        );

        let retained = filter_retained_introns(
            &[(300, 800), (1000, 1500), (1700, 2200)],
            &[&rna_cov],
            &[&nasc_10bp],
            true,
            &[true],
            &calib,
            8,
        );
        assert_eq!(
            retained.len(),
            1,
            "expected only genuine 40% retained intron (1700, 2200), got {retained:?}"
        );
        assert_eq!((retained[0].donor, retained[0].acceptor), (1700, 2200));
    }

    #[test]
    fn adaptive_low_depth_junction_filter_recovers_clean_canonical_singleton_and_rejects_noise() {
        use crate::types::{ChromRegistry, JunctionErrorModel, JunctionKey, JunctionStats};
        use std::io::Write;
        use tempfile::TempDir;

        let mut seq = vec![b'C'; 5_000];
        // Clean canonical GT-AG intron [1000, 1500)
        seq[1000..1002].copy_from_slice(b"GT");
        seq[1498..1500].copy_from_slice(b"AG");
        // Non-canonical CC-CC intron [2000, 2500)
        // Canonical GT-AG intron [3000, 3500) with tiny overhang (3 bp)
        seq[3000..3002].copy_from_slice(b"GT");
        seq[3498..3500].copy_from_slice(b"AG");

        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("t.fa");
        let fai_path = dir.path().join("t.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr2").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(
                f,
                "chr2\t{}\t6\t{}\t{}",
                seq.len(),
                seq.len(),
                seq.len() + 1
            )
            .unwrap();
        }
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr2", seq.len() as u32);
        let fasta = FastaStore::open_with_registry(&fa_path, &reg).unwrap();

        let mk_single = |ov: u16| -> JunctionStats {
            JunctionStats {
                unique_cnt: 1.0,
                max_left_overhang: ov,
                max_right_overhang: ov,
                overhang_hist: [0, 0, 0, 0, 0, 1, 0, 0],
                read_count: 1,
                ..Default::default()
            }
        };

        let sample0 = vec![
            (
                JunctionKey {
                    donor: 1000,
                    acceptor: 1500,
                    strand: Strand::Plus,
                },
                mk_single(15),
            ),
            (
                JunctionKey {
                    donor: 2000,
                    acceptor: 2500,
                    strand: Strand::Plus,
                },
                mk_single(15),
            ),
            (
                JunctionKey {
                    donor: 3000,
                    acceptor: 3500,
                    strand: Strand::Plus,
                },
                mk_single(3),
            ),
        ];
        let sample1: Vec<(JunctionKey, JunctionStats)> = Vec::new();
        let juncs_per_sample = [sample0, sample1];

        let jem = JunctionErrorModel {
            fpr_by_overhang: [
                0.40, 0.30, 0.25, 0.20, 0.12, 0.08, 0.05, 0.03, 0.02, 0.015, 0.01, 0.008, 0.006,
                0.004, 0.003, 0.002,
            ],
            ..Default::default()
        };

        // Deep 2-sample cohort (d = 5.0 >= 1.50): 1-read canonical singleton in 2-active-sample locus rejected
        let mut deep_cal = CohortCalibration::default();
        for s in 0..2 {
            deep_cal.rna.push(RnaCalibration {
                sample_name: format!("s{s}"),
                junction_error_model: jem.clone(),
                mapped_bp: 250_000_000.0,
                active_chrom_bp: 100_000_000.0,
                ..Default::default()
            });
        }
        let deep_kept = filter_junctions_with_context(
            &juncs_per_sample,
            &deep_cal,
            Some(&fasta),
            0,
            0,
            5_000,
            &[],
            2,
            None,
        );
        assert!(
            deep_kept.is_empty(),
            "deep 2-sample cohort must reject 1-read singletons, got {deep_kept:?}"
        );

        // Shallow 2-sample cohort (d = 0.05): clean canonical ov=15 survives; non-canonical & ov=3 rejected!
        let mut shallow_cal = deep_cal;
        shallow_cal.rna[0].mapped_bp = 2_500_000.0;
        shallow_cal.rna[1].mapped_bp = 2_500_000.0;
        let shallow_kept = filter_junctions_with_context(
            &juncs_per_sample,
            &shallow_cal,
            Some(&fasta),
            0,
            0,
            5_000,
            &[],
            2,
            None,
        );
        assert_eq!(
            shallow_kept.len(),
            1,
            "expected only clean canonical ov=15 singleton, got {shallow_kept:?}"
        );
        assert_eq!(
            (shallow_kept[0].key.donor, shallow_kept[0].key.acceptor),
            (1000, 1500)
        );
    }
}
