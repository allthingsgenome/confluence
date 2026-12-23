use crate::calibrate::nascent::NascentCalibSummary;
use crate::calibrate::rna::{median_f32, CalibGeneLocus, RnaCalibSummary};
use crate::types::{ChromRegistry, SampleAffinityMatrix, Strand};

#[derive(Clone)]
struct UnifiedLocus {
    chrom_id: usize,
    start: u32,
    end: u32,
    strand: Strand,
    introns: Vec<(u32, u32)>,
}

/// Compute the cross-modality `SampleAffinityMatrix` using anti-housekeeping
/// variance/IQR locus ranking, double-centered Spearman correlation, and
/// deterministic permutation null bounds.
pub fn compute_sample_affinity(
    rna_summaries: &[RnaCalibSummary],
    nasc_summaries: &[NascentCalibSummary],
    _chrom_registry: &ChromRegistry,
) -> SampleAffinityMatrix {
    let n_rna = rna_summaries.len();
    let n_nasc = nascent_len(nasc_summaries);
    let mut mat = SampleAffinityMatrix::new(n_rna, n_nasc);

    if n_rna == 0 || (n_nasc == 0 && n_rna < 2) {
        return mat;
    }

    let unified = build_unified_loci(rna_summaries);
    if unified.len() < 3 {
        return mat;
    }

    let g_total = unified.len();
    let mut rna_exon_cov = vec![vec![0.0f32; g_total]; n_rna];
    let mut rna_intron_cov = vec![vec![0.0f32; g_total]; n_rna];
    let mut nasc_act = vec![vec![0.0f32; g_total]; n_nasc];
    let mut nasc_intron = vec![vec![0.0f32; g_total]; n_nasc];

    for (g_idx, loc) in unified.iter().enumerate() {
        for (s, rs) in rna_summaries.iter().enumerate() {
            let (ec, ic) = eval_rna_locus(rs, loc);
            rna_exon_cov[s][g_idx] = ec;
            rna_intron_cov[s][g_idx] = ic;
        }
        for (m, ns) in nasc_summaries.iter().enumerate() {
            let act = ns.query_sense_signal(loc.chrom_id, loc.start, loc.end, loc.strand);
            let isig = eval_nascent_intron(ns, loc, act);
            nasc_act[m][g_idx] = act;
            nasc_intron[m][g_idx] = isig;
        }
    }

    // Select up to 500 canonical loci
    let selected_indices: Vec<usize> = if n_rna > 1 {
        select_top_variable_loci(&unified, &rna_exon_cov, rna_summaries, 500)
    } else {
        select_top_active_loci_single(&unified, &rna_exon_cov[0], &rna_summaries[0], 500)
    };

    if selected_indices.len() < 3 {
        return mat;
    }

    let k = selected_indices.len();
    let mut x_res: Vec<Vec<f64>> = vec![vec![0.0; k]; n_rna];
    for s in 0..n_rna {
        let norm_s = rna_summaries[s].calibration.norm_factor.max(1.0) as f64;
        for (gi, &u_idx) in selected_indices.iter().enumerate() {
            x_res[s][gi] = ((rna_exon_cov[s][u_idx] as f64) / norm_s).ln_1p();
        }
    }

    let x_raw_ranks: Vec<Vec<f64>> = x_res.iter().map(|v| average_ranks(v)).collect();
    let mut min_pair_corr = 1.0f64;
    if n_rna > 1 {
        for s1 in 0..n_rna {
            mat.rna_rna_corr[s1][s1] = 1.0;
            for s2 in (s1 + 1)..n_rna {
                let c = pearson_f64(&x_raw_ranks[s1], &x_raw_ranks[s2]);
                let c_f32 = if c.is_finite() { c as f32 } else { 0.0 };
                mat.rna_rna_corr[s1][s2] = c_f32;
                mat.rna_rna_corr[s2][s1] = c_f32;
                min_pair_corr = min_pair_corr.min(c);
            }
        }
    }

    if n_nasc == 0 {
        return mat;
    }

    let mut y_res: Vec<Vec<f64>> = vec![vec![0.0; k]; n_nasc];
    for m in 0..n_nasc {
        let norm_m = nasc_summaries[m].calibration.active_uq_norm.max(1e-3) as f64;
        for (gi, &u_idx) in selected_indices.iter().enumerate() {
            y_res[m][gi] = ((nasc_act[m][u_idx] as f64) / norm_m).ln_1p();
        }
    }

    let mut all_active_min_corr = 1.0f64;
    let is_homogeneous_cohort = if n_rna > 1 {
        let mut all_x: Vec<Vec<f64>> = vec![Vec::new(); n_rna];
        for g in 0..g_total {
            let is_act = rna_exon_cov
                .iter()
                .zip(rna_summaries.iter())
                .any(|(row, rs)| row[g] > 2.0 * rs.calibration.mu_bg);
            if is_act {
                for s in 0..n_rna {
                    let norm_s = rna_summaries[s].calibration.norm_factor.max(1.0) as f64;
                    all_x[s].push(((rna_exon_cov[s][g] as f64) / norm_s).ln_1p());
                }
            }
        }
        if all_x[0].len() >= 3 {
            let all_ranks: Vec<Vec<f64>> = all_x.iter().map(|v| average_ranks(v)).collect();
            for s1 in 0..n_rna {
                for s2 in (s1 + 1)..n_rna {
                    let ca = pearson_f64(&all_ranks[s1], &all_ranks[s2]);
                    all_active_min_corr = all_active_min_corr.min(ca);
                }
            }
        } else {
            all_active_min_corr = min_pair_corr;
        }
        let gene_means: Vec<f64> = (0..k)
            .map(|gi| (0..n_rna).map(|s| x_res[s][gi]).sum::<f64>() / (n_rna as f64))
            .collect();
        let gm_mean = gene_means.iter().sum::<f64>() / (k as f64);
        let between_gene_var = gene_means
            .iter()
            .map(|&m| (m - gm_mean) * (m - gm_mean))
            .sum::<f64>()
            / (k as f64);
        let within_sample_var = (0..k)
            .map(|gi| {
                let gm = gene_means[gi];
                (0..n_rna)
                    .map(|s| {
                        let d = x_res[s][gi] - gm;
                        d * d
                    })
                    .sum::<f64>()
                    / (n_rna as f64)
            })
            .sum::<f64>()
            / (k as f64);
        min_pair_corr >= 0.85 && within_sample_var < 0.10 * between_gene_var.max(1e-12)
    } else {
        true
    };

    if n_rna > 1 && !is_homogeneous_cohort {
        // Double-center RNA log1p(norm_expr): subtract gene mean across samples, then sample mean across genes.
        for gi in 0..k {
            let gene_mean = x_res.iter().map(|row| row[gi]).sum::<f64>() / (n_rna as f64);
            for row in &mut x_res {
                row[gi] -= gene_mean;
            }
        }
        for row in &mut x_res {
            let sample_mean = row.iter().sum::<f64>() / (k as f64);
            for v in row {
                *v -= sample_mean;
            }
        }
    }

    // Gene-center nascent activity per track across genes
    for row in &mut y_res {
        let track_mean = row.iter().sum::<f64>() / (k as f64);
        for v in row {
            *v -= track_mean;
        }
    }

    // Precompute ranks for exact & permutation Spearman correlations
    let x_ranks: Vec<Vec<f64>> = x_res.iter().map(|v| average_ranks(v)).collect();
    let y_ranks: Vec<Vec<f64>> = y_res.iter().map(|v| average_ranks(v)).collect();

    for s in 0..n_rna {
        for m in 0..n_nasc {
            let corr = pearson_f64(&x_ranks[s], &y_ranks[m]) as f32;
            mat.affinity[s][m] = if corr.is_finite() { corr } else { 0.0 };
        }
    }

    // Deterministic permutation null bound (99th percentile)
    let null_p99 = compute_permutation_null_p99(&x_ranks, &y_ranks, 200);
    mat.null_p99 = null_p99;

    if n_rna > 1 && !is_homogeneous_cohort {
        let thresh_abs = 0.25_f32.max((null_p99 + 0.10).min(0.80));
        for m in 0..n_nasc {
            let max_col = (0..n_rna)
                .map(|s| mat.affinity[s][m])
                .fold(f32::NEG_INFINITY, f32::max);
            for s in 0..n_rna {
                let a = mat.affinity[s][m];
                mat.matched[s][m] = a >= thresh_abs && a >= max_col - 0.15;
            }
        }
    } else {
        let thresh = 0.30_f32.max((null_p99 + 0.15).min(0.80));
        for s in 0..n_rna {
            for m in 0..n_nasc {
                mat.matched[s][m] = mat.affinity[s][m] >= thresh;
            }
        }
    }

    // Single-centered fallback for single-cell-line mixed-protocol cohorts (e.g. polyA+ + total-RNA)
    // where double-centering cancels shared expression across samples.
    // Mixed-protocol cohorts from the same cell line can have min_pair_corr ~0.50-0.60 (when -f
    // orients both samples and protocol differences dominate high-variance loci), whereas
    // heterogeneous multi-tissue panels have min_pair_corr <= 0.20 on both selected and active loci.
    let single_cell_line_mixed_protocol = min_pair_corr >= 0.45 || all_active_min_corr >= 0.60;
    if n_rna > 1 && !is_homogeneous_cohort && single_cell_line_mixed_protocol {
        let unmatched_tracks: Vec<usize> = (0..n_nasc)
            .filter(|&m| (0..n_rna).all(|s| !mat.matched[s][m]))
            .collect();
        if !unmatched_tracks.is_empty() {
            let raw_null_p99 = compute_permutation_null_p99(&x_raw_ranks, &y_ranks, 200);
            let raw_thresh = 0.30_f32.max((raw_null_p99 + 0.15).min(0.80));
            for m in unmatched_tracks {
                for s in 0..n_rna {
                    let raw_corr = pearson_f64(&x_raw_ranks[s], &y_ranks[m]) as f32;
                    if raw_corr.is_finite() && raw_corr >= raw_thresh {
                        mat.matched[s][m] = true;
                        mat.affinity[s][m] = raw_corr;
                    }
                }
            }
        }
    }

    // Fit pre-mRNA slope beta_nasc[s][m] via robust median ratio on introns
    for s in 0..n_rna {
        let mu_bg_s = rna_summaries[s].calibration.mu_bg;
        for m in 0..n_nasc {
            if !mat.matched[s][m] {
                mat.beta_nasc[s][m] = 0.0;
                continue;
            }
            let nf_m = nasc_summaries[m].calibration.noise_floor;
            let mut ratios = Vec::new();
            for &u_idx in &selected_indices {
                let r_int = rna_intron_cov[s][u_idx];
                let n_int = nasc_intron[m][u_idx];
                if r_int > mu_bg_s && n_int > nf_m {
                    ratios.push((r_int / n_int).clamp(0.0, 100.0));
                }
            }
            if ratios.is_empty() {
                for &u_idx in &selected_indices {
                    let r_int = rna_intron_cov[s][u_idx];
                    let n_act = nasc_act[m][u_idx];
                    if rna_exon_cov[s][u_idx] > 2.0 * mu_bg_s && n_act > nf_m {
                        ratios.push((r_int / n_act).clamp(0.0, 100.0));
                    }
                }
            }
            mat.beta_nasc[s][m] = if ratios.is_empty() {
                0.0
            } else {
                median_f32(&mut ratios).max(0.0)
            };
        }
    }

    mat
}

#[inline]
fn nascent_len(nasc: &[NascentCalibSummary]) -> usize {
    nasc.len()
}

fn build_unified_loci(rna_summaries: &[RnaCalibSummary]) -> Vec<UnifiedLocus> {
    let mut all: Vec<CalibGeneLocus> = Vec::new();
    for rs in rna_summaries {
        all.extend(rs.top_loci.iter().cloned());
    }
    all.sort_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });

    let mut merged: Vec<UnifiedLocus> = Vec::new();
    for loc in all {
        if let Some(last) = merged.last_mut() {
            if last.chrom_id == loc.chrom_id
                && last.strand == loc.strand
                && loc.start <= last.end.saturating_add(1000)
            {
                last.end = last.end.max(loc.end);
                last.introns.extend(loc.introns);
                continue;
            }
        }
        merged.push(UnifiedLocus {
            chrom_id: loc.chrom_id,
            start: loc.start,
            end: loc.end,
            strand: loc.strand,
            introns: loc.introns,
        });
    }

    for loc in &mut merged {
        loc.introns.sort_unstable();
        loc.introns.dedup();
    }
    merged
}

fn eval_rna_locus(rs: &RnaCalibSummary, loc: &UnifiedLocus) -> (f32, f32) {
    if loc.introns.is_empty() {
        let cov = rs.query_mean_cov(loc.chrom_id, loc.start, loc.end);
        return (cov, 0.0);
    }

    let mut exon_sum = 0.0f32;
    let mut exon_cnt = 0usize;
    let mut intron_sum = 0.0f32;
    let mut intron_cnt = 0usize;

    for &(d, a) in &loc.introns {
        exon_sum += rs.query_mean_cov(loc.chrom_id, d.saturating_sub(200), d);
        exon_sum += rs.query_mean_cov(loc.chrom_id, a, a.saturating_add(200));
        exon_cnt += 2;

        let ilen = a.saturating_sub(d);
        if ilen >= 100 {
            intron_sum += rs.query_mean_cov(loc.chrom_id, d + 50, a - 50);
            intron_cnt += 1;
        } else if ilen >= 50 {
            intron_sum += rs.query_mean_cov(loc.chrom_id, d + 25, a - 25);
            intron_cnt += 1;
        }
    }

    let ec = if exon_cnt > 0 {
        exon_sum / (exon_cnt as f32)
    } else {
        rs.query_mean_cov(loc.chrom_id, loc.start, loc.end)
    };
    let ic = if intron_cnt > 0 {
        intron_sum / (intron_cnt as f32)
    } else {
        0.0
    };
    (ec, ic)
}

fn eval_nascent_intron(ns: &NascentCalibSummary, loc: &UnifiedLocus, fallback_act: f32) -> f32 {
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for &(d, a) in &loc.introns {
        let ilen = a.saturating_sub(d);
        if ilen >= 100 {
            sum += ns.query_sense_signal(loc.chrom_id, d + 50, a - 50, loc.strand);
            cnt += 1;
        } else if ilen >= 50 {
            sum += ns.query_sense_signal(loc.chrom_id, d + 25, a - 25, loc.strand);
            cnt += 1;
        }
    }
    if cnt > 0 {
        sum / (cnt as f32)
    } else {
        fallback_act
    }
}

fn select_top_variable_loci(
    unified: &[UnifiedLocus],
    rna_exon_cov: &[Vec<f32>],
    rna_summaries: &[RnaCalibSummary],
    cap: usize,
) -> Vec<usize> {
    let n_rna = rna_summaries.len();
    let g_total = unified.len();
    let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(g_total);

    for (g, _) in unified.iter().enumerate() {
        let mut active = false;
        let mut vals = Vec::with_capacity(n_rna);
        for (cov_row, rs) in rna_exon_cov.iter().zip(rna_summaries.iter()) {
            let cov = cov_row[g];
            if cov > 2.0 * rs.calibration.mu_bg {
                active = true;
            }
            let norm_s = rs.calibration.norm_factor.max(1.0) as f64;
            vals.push(((cov as f64) / norm_s).ln_1p());
        }
        if !active {
            continue;
        }
        let mean = vals.iter().sum::<f64>() / (n_rna as f64);
        let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n_rna as f64);
        vals.sort_unstable_by(|a, b| a.total_cmp(b));
        let q75 = vals[(n_rna * 3) / 4];
        let q25 = vals[n_rna / 4];
        let iqr = q75 - q25;
        scored.push((g, var + 0.5 * iqr * iqr, mean));
    }

    if scored.len() < 3 {
        scored.clear();
        for g in 0..g_total {
            let mean = rna_exon_cov.iter().map(|row| row[g] as f64).sum::<f64>() / (n_rna as f64);
            scored.push((g, mean, mean));
        }
    }

    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| unified[a.0].chrom_id.cmp(&unified[b.0].chrom_id))
            .then_with(|| unified[a.0].start.cmp(&unified[b.0].start))
            .then_with(|| unified[a.0].end.cmp(&unified[b.0].end))
    });

    scored.into_iter().take(cap).map(|(g, _, _)| g).collect()
}

fn select_top_active_loci_single(
    unified: &[UnifiedLocus],
    cov: &[f32],
    rs: &RnaCalibSummary,
    cap: usize,
) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = unified
        .iter()
        .enumerate()
        .filter_map(|(g, _)| {
            let c = cov[g];
            if c > 2.0 * rs.calibration.mu_bg {
                Some((g, c))
            } else {
                None
            }
        })
        .collect();

    if scored.len() < 3 {
        scored = (0..unified.len()).map(|g| (g, cov[g])).collect();
    }

    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| unified[a.0].chrom_id.cmp(&unified[b.0].chrom_id))
            .then_with(|| unified[a.0].start.cmp(&unified[b.0].start))
            .then_with(|| unified[a.0].end.cmp(&unified[b.0].end))
    });

    scored.into_iter().take(cap).map(|(g, _)| g).collect()
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));

    let mut ranks = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[idx[j]] - vals[idx[i]]).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j - 1) as f64) + 1.0;
        for k in i..j {
            ranks[idx[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn pearson_f64(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 || n != b.len() {
        return 0.0;
    }
    let ma = a.iter().sum::<f64>() / (n as f64);
    let mb = b.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let da = va - ma;
        let db = vb - mb;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

fn compute_permutation_null_p99(x_ranks: &[Vec<f64>], y_ranks: &[Vec<f64>], n_perms: usize) -> f32 {
    let k = x_ranks[0].len();
    if k < 4 {
        return 0.0;
    }
    let mut perm_idx: Vec<usize> = (0..k).collect();
    let mut rng_state: u64 = 0x504F_4C46_4C4F_5731;
    let mut null_vals: Vec<f32> = Vec::with_capacity(n_perms * x_ranks.len() * y_ranks.len());
    let mut y_perm = vec![0.0f64; k];

    for _ in 0..n_perms {
        // Fisher-Yates shuffle with deterministic SplitMix64
        for i in (1..k).rev() {
            let j = (splitmix64(&mut rng_state) as usize) % (i + 1);
            perm_idx.swap(i, j);
        }
        for yr in y_ranks {
            for (gi, &pi) in perm_idx.iter().enumerate() {
                y_perm[gi] = yr[pi];
            }
            for xr in x_ranks {
                let c = pearson_f64(xr, &y_perm) as f32;
                if c.is_finite() {
                    null_vals.push(c);
                }
            }
        }
    }

    if null_vals.is_empty() {
        return 0.0;
    }
    null_vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let idx = (((null_vals.len() as f64) * 0.99).floor() as usize).min(null_vals.len() - 1);
    null_vals[idx].max(0.0)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibrate::rna::RnaCalibAccumulator;
    use crate::types::{AlignedRead, RawOrient};
    use smallvec::smallvec;

    fn make_rna_summary(
        name: &str,
        locus_depths: &[usize],
        reg: &ChromRegistry,
    ) -> RnaCalibSummary {
        let mut acc = RnaCalibAccumulator::new(name);
        for (g_idx, &depth) in locus_depths.iter().enumerate() {
            let base = (g_idx as u32 + 1) * 10_000;
            for _ in 0..depth {
                acc.observe_read(&AlignedRead {
                    chrom_id: 0,
                    start: base + 100,
                    end: base + 900,
                    blocks: smallvec![(base + 100, base + 300), (base + 700, base + 900)],
                    introns: smallvec![(base + 300, base + 700)],
                    left_overhangs: smallvec![50],
                    right_overhangs: smallvec![50],
                    raw_orient: RawOrient::R1Rev,
                    xs_strand: Some(Strand::Plus),
                    ..Default::default()
                });
            }
        }
        acc.finalize(reg)
    }

    #[test]
    fn preserves_symmetric_rna_rna_corr_matrix_for_replicates_and_distinct_tissues() {
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", 200_000);

        // 4 samples: (s0, s1) are biological replicates of Tissue A; (s2, s3) of Tissue B.
        let s0 = make_rna_summary("A_rep1", &[80, 60, 40, 20, 4, 2, 1, 1], &reg);
        let s1 = make_rna_summary("A_rep2", &[75, 58, 42, 18, 3, 2, 1, 1], &reg);
        let s2 = make_rna_summary("B_rep1", &[1, 1, 2, 4, 20, 40, 60, 80], &reg);
        let s3 = make_rna_summary("B_rep2", &[1, 1, 3, 5, 22, 38, 62, 76], &reg);

        // Verify RNA-only mode (n_nasc == 0) STILL computes and preserves rna_rna_corr!
        let mat = compute_sample_affinity(&[s0, s1, s2, s3], &[], &reg);
        assert_eq!(mat.rna_rna_corr.len(), 4);
        for i in 0..4 {
            assert_eq!(mat.rna_rna_corr[i].len(), 4);
            assert!((mat.rna_rna_corr[i][i] - 1.0).abs() < 1e-6);
            for j in 0..4 {
                assert!(
                    (mat.rna_rna_corr[i][j] - mat.rna_rna_corr[j][i]).abs() < 1e-6,
                    "rna_rna_corr must be symmetric at ({i}, {j})"
                );
            }
        }
        assert!(
            mat.rna_rna_corr[0][1] > 0.85,
            "Tissue A replicates must correlate > 0.85, got {}",
            mat.rna_rna_corr[0][1]
        );
        assert!(
            mat.rna_rna_corr[2][3] > 0.85,
            "Tissue B replicates must correlate > 0.85, got {}",
            mat.rna_rna_corr[2][3]
        );
        assert!(
            mat.rna_rna_corr[0][2] < 0.0,
            "Distinct tissues must have low/negative correlation, got {}",
            mat.rna_rna_corr[0][2]
        );
        assert!(
            mat.rna_rna_corr[1][3] < 0.0,
            "Distinct tissues must have low/negative correlation, got {}",
            mat.rna_rna_corr[1][3]
        );
    }
}
