use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::graph::filters::nb_loglik_core;
use crate::types::{
    CohortCalibration, EdgeKind, LongReadChain, RnaCalibration, SpliceGraph, Strand,
};

#[inline(always)]
fn use_dense_gram(k: usize, nz_offsets: &[usize]) -> bool {
    k <= 24 || nz_offsets.len() <= k || nz_offsets[k] * 3 >= k * k
}

#[inline]
fn zero_gram_rhs(
    gram: &mut [f64],
    rhs: &mut [f64],
    k: usize,
    nz_offsets: &[usize],
    nz_cols: &[usize],
) {
    rhs[..k].fill(0.0);
    if !use_dense_gram(k, nz_offsets) {
        for i in 0..k {
            let row_base = i * k;
            gram[row_base + i] = 0.0;
            let c0 = nz_offsets[i];
            let c1 = nz_offsets[i + 1];
            for &j in &nz_cols[c0..c1] {
                gram[row_base + j] = 0.0;
            }
        }
    } else {
        gram[..k * k].fill(0.0);
    }
}

/// Expected fragment-spanning probability `f_q(L_span, insert_median) in [0.05, 1.0]`
/// for calibrating short-read `PhasedSubpath` design-matrix incidence `A_{r,k}`.
#[inline]
pub fn fragment_spanning_fraction(span_bp: u32, rc: &RnaCalibration) -> f64 {
    if span_bp == 0 {
        return 1.0;
    }
    let insert_med = (rc.insert_median as f64).max(100.0);
    let insert_p99 = (rc.insert_p99 as f64).max(insert_med);
    let f_eff = insert_med.max(0.5 * insert_p99);
    (-std::f64::consts::LN_2 * (span_bp as f64) / f_eff)
        .exp()
        .clamp(0.05, 1.0)
}

/// Estimates intervening exonic span (bp) between first and last edges of a `PhasedSubpath`
/// when `expected_span_bp == 0`.
fn estimate_subpath_exonic_span_bp(
    graph: &SpliceGraph,
    out_edges: &[Vec<usize>],
    edge_seq: &[usize],
    expected_span_bp: u32,
) -> u32 {
    if expected_span_bp > 0 {
        return expected_span_bp;
    }
    if edge_seq.len() < 2 || graph.exons.is_empty() {
        return 0;
    }
    let num_exons = graph.exons.len();
    let mut total_bp = 0u32;
    for w in edge_seq.windows(2) {
        let Some(ea) = graph.edges.get(w[0]) else {
            continue;
        };
        let Some(eb) = graph.edges.get(w[1]) else {
            continue;
        };
        let start_v = ea.to;
        let end_v = eb.from;
        if start_v >= num_exons || end_v >= num_exons || start_v > end_v {
            continue;
        }
        if start_v == end_v {
            total_bp = total_bp.saturating_add(
                graph.exons[start_v]
                    .end
                    .saturating_sub(graph.exons[start_v].start),
            );
            continue;
        }
        // Shortest exonic distance in DAG from start_v to end_v inclusive
        let len = end_v - start_v + 1;
        let mut dist = vec![u32::MAX; len];
        dist[0] = graph.exons[start_v]
            .end
            .saturating_sub(graph.exons[start_v].start);
        for v in start_v..end_v {
            let dv = dist[v - start_v];
            if dv == u32::MAX {
                continue;
            }
            for &eid in &out_edges[v] {
                let e = &graph.edges[eid];
                if !matches!(
                    e.kind,
                    EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
                ) {
                    continue;
                }
                let u = e.to;
                if u <= v || u > end_v {
                    continue;
                }
                let ri_bp = if e.kind == EdgeKind::RetainedIntron {
                    e.eff_len.round().max(0.0) as u32
                } else {
                    0
                };
                let u_bp = graph.exons[u].end.saturating_sub(graph.exons[u].start);
                let cand = dv.saturating_add(ri_bp).saturating_add(u_bp);
                if cand < dist[u - start_v] {
                    dist[u - start_v] = cand;
                }
            }
        }
        let seg_bp = if dist[len - 1] < u32::MAX {
            dist[len - 1]
        } else {
            graph.exons[start_v]
                .end
                .saturating_sub(graph.exons[start_v].start)
                .saturating_add(
                    graph.exons[end_v]
                        .end
                        .saturating_sub(graph.exons[end_v].start),
                )
        };
        total_bp = total_bp.saturating_add(seg_bp);
    }
    total_bp
}

/// Scalar `f64` dot product.
#[inline]
pub fn dot_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        let va0 = _mm256_loadu_pd(pa.add(i));
        let vb0 = _mm256_loadu_pd(pb.add(i));
        let va1 = _mm256_loadu_pd(pa.add(i + 4));
        let vb1 = _mm256_loadu_pd(pb.add(i + 4));
        acc0 = _mm256_fmadd_pd(va0, vb0, acc0);
        acc1 = _mm256_fmadd_pd(va1, vb1, acc1);
        i += 8;
    }
    while i + 4 <= n {
        let va = _mm256_loadu_pd(pa.add(i));
        let vb = _mm256_loadu_pd(pb.add(i));
        acc0 = _mm256_fmadd_pd(va, vb, acc0);
        i += 4;
    }
    let sum4 = _mm256_add_pd(acc0, acc1);
    let hi = _mm256_extractf128_pd(sum4, 1);
    let lo = _mm256_castpd256_pd128(sum4);
    let sum2 = _mm_add_pd(lo, hi);
    let swapped = _mm_permute_pd(sum2, 0b01);
    let sum1 = _mm_add_sd(sum2, swapped);
    let mut total = _mm_cvtsd_f64(sum1);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

/// Runtime-dispatched AVX2+FMA `f64` dot product with exact scalar fallback.
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::nn::simd::has_avx2_fma() {
            // SAFETY: CPU support for avx2+fma verified at runtime; lengths bounded by n = a.len().min(b.len()).
            return unsafe { dot_f64_avx2(a, b) };
        }
    }
    dot_f64_scalar(a, b)
}

/// Internal representation of a source-to-sink path in a `SpliceGraph`.
#[derive(Clone, Debug)]
pub struct FlowPath {
    pub nodes: Vec<usize>,
    pub edges: Vec<usize>,
    pub non_contig_edges: SmallVec<[usize; 8]>,
    pub introns: Vec<(u32, u32)>,
    pub is_guide_seeded: bool,
    pub guide_idx: Option<usize>,
    pub pen_end: f64,
    pub struct_mdl: f64,
}

/// Precomputed NB-IRLS / MDL problem layout for a single `SpliceGraph`.
pub struct FlowProblem {
    pub n_samples: usize,
    pub num_exons: usize,
    pub num_rows: usize,
    pub phased_row_start: usize,
    pub num_phased: usize,
    /// `targets[s][r]` = observed coverage/count for sample `s`, row `r`.
    pub targets: Vec<Vec<f32>>,
    /// `weights_omega[r]` = effective length/observation weight `\omega_r`.
    pub weights_omega: Vec<f64>,
    /// Flat per-sample calibrated design incidence `A_{r,k}` for phased rows `r >= phased_row_start`,
    /// indexed as `[s * num_phased + (r - phased_row_start)]` (`1.0` for `is_long_read`,
    /// `fragment_spanning_fraction(...)` in `[0.05, 1.0]` for short reads).
    pub phased_scale_flat: Vec<f64>,
    /// Maximum fragment-compatible intervening exonic distance (bp) for gapped `PhasedSubpath`s.
    pub phased_max_gap_bp: Vec<u32>,
    /// Intervening exonic span (bp) used to calibrate each `PhasedSubpath`.
    pub phased_span_bp: Vec<u32>,
    pub alphas: Vec<f64>,
    pub inv_alphas: Vec<f64>,
    pub mu_bgs: Vec<f64>,
    pub mu_floors: Vec<f64>,
    pub mu_floor_ln1p: Vec<f64>,
    pub mu_floor_ln_ratio: Vec<f64>,
    pub nll_sat: Vec<Vec<f64>>,
    pub flat_targets: Vec<f64>,
    pub m_eff: f64,
    pub out_edges: Vec<Vec<usize>>,
    pub in_edges: Vec<Vec<usize>>,
    pub out_deg: Vec<usize>,
    /// Maps `GraphEdge.id` -> row index `r` if active in likelihood (`Splice`, `RetainedIntron`, `Contiguous`).
    pub edge_row_idx: Vec<Option<usize>>,
    /// Whether each `PhasedSubpath` consists solely of non-contiguous (`Splice`/`RetainedIntron`) edges.
    pub phased_is_non_contig_only: Vec<bool>,
    /// Lookup from last edge ID in a `PhasedSubpath` -> list of `phased_subpath` indices.
    pub phased_by_last_edge: HashMap<usize, Vec<usize>>,
    /// Direct edge-indexed lookup from last edge ID in a `PhasedSubpath` -> `phased_subpath` indices.
    pub phased_by_last_edge_vec: Vec<Vec<usize>>,
    /// Replicate graph-Laplacian coupling neighbors per sample `s`:
    /// `(neighbor_s, max(0, r_{s,s'} - 0.85), norm_factor_s / norm_factor_{s'})`.
    pub aff_neighbors: Vec<Vec<(usize, f64, f64)>>,
    pub has_affinity_prior: bool,
}

impl FlowProblem {
    pub fn from_graph(graph: &SpliceGraph, calib: &CohortCalibration) -> Self {
        let num_exons = graph.exons.len();
        let n_samples = graph
            .exons
            .first()
            .map(|e| e.cov_per_sample.len())
            .unwrap_or(0)
            .max(calib.rna.len())
            .max(1);

        let default_rc = RnaCalibration::default();
        let mut alphas = Vec::with_capacity(n_samples);
        let mut mu_bgs = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            alphas.push(rc.alpha_bg.clamp(0.05, 0.5) as f64);
            let loc_bg = graph
                .locus_bg_per_sample
                .get(s)
                .copied()
                .unwrap_or(rc.mu_bg);
            mu_bgs.push(loc_bg.max(rc.mu_bg).max(1e-4) as f64);
        }

        let num_nodes_total = graph.sink_node.max(num_exons + 1) + 1;
        let mut out_edges = vec![Vec::new(); num_nodes_total];
        let mut in_edges = vec![Vec::new(); num_nodes_total];
        for e in &graph.edges {
            if e.from < num_nodes_total && e.to < num_nodes_total {
                out_edges[e.from].push(e.id);
                in_edges[e.to].push(e.id);
            }
        }
        let out_deg: Vec<usize> = out_edges.iter().map(|v| v.len().max(1)).collect();

        // Rows:
        // [0..num_exons): ExonNodes
        // [num_exons..phased_row_start): Splice, RetainedIntron, Contiguous edges
        // [phased_row_start..num_rows): PhasedSubpaths
        let mut targets = vec![Vec::new(); n_samples];
        let mut weights_omega: Vec<f64> = Vec::new();

        for node in &graph.exons {
            let len = (node.end.saturating_sub(node.start)).max(1) as f64;
            let omega = (len / 100.0).max(1.0);
            weights_omega.push(omega);
            for (s, target_s) in targets.iter_mut().enumerate().take(n_samples) {
                let c = node.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0);
                target_s.push(c);
            }
        }

        let mut edge_row_idx = vec![None; graph.edges.len()];
        for e in &graph.edges {
            match e.kind {
                EdgeKind::Splice | EdgeKind::RetainedIntron | EdgeKind::Contiguous => {
                    let r = weights_omega.len();
                    edge_row_idx[e.id] = Some(r);
                    let omega = match e.kind {
                        EdgeKind::Splice => 4.0,
                        EdgeKind::RetainedIntron => (e.eff_len as f64 / 100.0).max(1.0),
                        EdgeKind::Contiguous => 0.5,
                        _ => 0.0,
                    };
                    weights_omega.push(omega);
                    for (s, target_s) in targets.iter_mut().enumerate().take(n_samples) {
                        let c = e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0);
                        target_s.push(c);
                    }
                }
                EdgeKind::SourceToExon | EdgeKind::ExonToSink => {}
            }
        }

        let phased_row_start = weights_omega.len();
        let num_phased = graph.phased_subpaths.len();
        let mut phased_is_non_contig_only = Vec::with_capacity(num_phased);
        let mut phased_by_last_edge: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut phased_by_last_edge_vec: Vec<Vec<usize>> = vec![Vec::new(); graph.edges.len()];
        let mut phased_span_bp = Vec::with_capacity(num_phased);
        let mut phased_max_gap_bp = Vec::with_capacity(num_phased);
        let mut phased_scale_flat = vec![1.0f64; n_samples * num_phased];

        for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
            // High row weight omega_long for full-length long-read phasing anchors;
            // strong weight 2.0 for statistically verified SNV cis-haplotype anchors;
            // gentle weight 0.5 for sparse gapped short-read mate pairs.
            let omega_q = if q.is_long_read {
                6.0
            } else if q.is_snv_phased {
                2.0
            } else if q.is_gapped {
                0.5
            } else {
                1.0
            };
            weights_omega.push(omega_q);
            for (s, target_s) in targets.iter_mut().enumerate().take(n_samples) {
                let y = q.counts_per_sample.get(s).copied().unwrap_or(0.0).max(0.0);
                target_s.push(y);
            }
            let non_contig_only = q.edge_seq.iter().all(|&eid| {
                graph
                    .edges
                    .get(eid)
                    .map(|e| matches!(e.kind, EdgeKind::Splice | EdgeKind::RetainedIntron))
                    .unwrap_or(false)
            });
            phased_is_non_contig_only.push(non_contig_only);
            if let Some(&last_eid) = q.edge_seq.last() {
                phased_by_last_edge.entry(last_eid).or_default().push(q_idx);
                if last_eid < phased_by_last_edge_vec.len() {
                    phased_by_last_edge_vec[last_eid].push(q_idx);
                }
            }

            let span_bp =
                estimate_subpath_exonic_span_bp(graph, &out_edges, &q.edge_seq, q.expected_span_bp);
            phased_span_bp.push(span_bp);

            let max_gap = if q.is_long_read || q.is_snv_phased {
                u32::MAX
            } else {
                let mut g = 800.0f32;
                let any_active = (0..n_samples)
                    .any(|s| q.counts_per_sample.get(s).copied().unwrap_or(0.0) > 0.0);
                for s in 0..n_samples {
                    if any_active && q.counts_per_sample.get(s).copied().unwrap_or(0.0) <= 0.0 {
                        continue;
                    }
                    let rc = calib.rna.get(s).unwrap_or(&default_rc);
                    let cap_s = (rc.insert_p99 * 2.0).max(rc.insert_median + 6.0 * rc.insert_mad);
                    g = g.max(cap_s);
                }
                g.round().max(800.0) as u32
            };
            phased_max_gap_bp.push(max_gap);

            // Cohort-pooled empirical spanning cap for gapped short-read and SNV-phased subpaths so
            // shallow samples with y_s == 0 never suffer massive artificial over-prediction penalties.
            let gapped_emp_cap: Option<f64> = if !q.is_long_read && (q.is_gapped || q.is_snv_phased)
            {
                let mut sum_y = 0.0f64;
                let mut sum_min_cov = 0.0f64;
                for s in 0..n_samples {
                    let y_s = q.counts_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                    let min_end_cov = q
                        .edge_seq
                        .iter()
                        .filter_map(|&eid| graph.edges.get(eid))
                        .map(|e| e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64)
                        .fold(f64::INFINITY, f64::min);
                    if min_end_cov.is_finite() && min_end_cov > 0.0 {
                        sum_y += y_s;
                        sum_min_cov += min_end_cov;
                    }
                }
                if sum_y > 0.0 && sum_min_cov > 0.0 {
                    Some((1.25 * sum_y / sum_min_cov).clamp(1e-3, 1.0))
                } else {
                    None
                }
            } else {
                None
            };

            for s in 0..n_samples {
                let scale = if q.is_long_read {
                    1.0
                } else if q.is_snv_phased {
                    gapped_emp_cap.unwrap_or(0.25)
                } else {
                    let rc = calib.rna.get(s).unwrap_or(&default_rc);
                    let f_frag = fragment_spanning_fraction(span_bp, rc);
                    if let Some(f_cap) = gapped_emp_cap {
                        f_frag.min(f_cap)
                    } else {
                        f_frag
                    }
                };
                phased_scale_flat[s * num_phased + q_idx] = scale;
            }
        }

        // Build Affinity Graph-Laplacian replicate coupling neighbors (zero penalty for r <= 0.85)
        let mut aff_neighbors: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n_samples];
        let mut has_affinity_prior = false;
        let corr = &calib.affinity.rna_rna_corr;
        if n_samples >= 2 && corr.len() >= n_samples {
            for s in 0..n_samples {
                if corr[s].len() < n_samples {
                    continue;
                }
                let nf_s = calib
                    .rna
                    .get(s)
                    .map(|r| r.norm_factor.max(1.0) as f64)
                    .unwrap_or(1.0);
                for sp in 0..n_samples {
                    if sp == s || corr[sp].len() < n_samples {
                        continue;
                    }
                    let r_sym = 0.5 * ((corr[s][sp] as f64) + (corr[sp][s] as f64));
                    if r_sym.is_finite() && r_sym > 0.85 {
                        let c_ss = (r_sym - 0.85).min(0.15);
                        let nf_sp = calib
                            .rna
                            .get(sp)
                            .map(|r| r.norm_factor.max(1.0) as f64)
                            .unwrap_or(1.0);
                        aff_neighbors[s].push((sp, c_ss, nf_s / nf_sp));
                        has_affinity_prior = true;
                    }
                }
            }
        }

        let num_rows = weights_omega.len();
        let omega_sum: f64 = weights_omega.iter().sum();
        let m_eff = omega_sum.max(4.0);
        let mut inv_alphas = Vec::with_capacity(n_samples);
        let mut mu_floors = Vec::with_capacity(n_samples);
        let mut mu_floor_ln1p = Vec::with_capacity(n_samples);
        let mut mu_floor_ln_ratio = Vec::with_capacity(n_samples);
        let mut nll_sat = Vec::with_capacity(n_samples);
        let mut flat_targets = Vec::with_capacity(n_samples * num_rows);
        for s in 0..n_samples {
            let alpha = alphas[s];
            let alpha_c = alpha.clamp(1e-4, 100.0);
            inv_alphas.push(1.0 / alpha_c);
            let mu_floor = (0.25 * mu_bgs[s]).max(1e-3);
            mu_floors.push(mu_floor);
            let am0 = alpha_c * mu_floor;
            let one_p_am0 = 1.0 + am0;
            mu_floor_ln1p.push(one_p_am0.ln());
            mu_floor_ln_ratio.push((am0 / one_p_am0).ln());
            let mut sat_s = Vec::with_capacity(num_rows);
            for &y_f32 in targets[s].iter().take(num_rows) {
                let y = y_f32 as f64;
                flat_targets.push(y);
                let sat = if y > 0.0 {
                    -nb_loglik_core(y, y.max(mu_floor), alpha)
                } else {
                    0.0
                };
                sat_s.push(sat);
            }
            nll_sat.push(sat_s);
        }

        Self {
            n_samples,
            num_exons,
            num_rows,
            phased_row_start,
            num_phased,
            targets,
            weights_omega,
            phased_scale_flat,
            phased_max_gap_bp,
            phased_span_bp,
            alphas,
            inv_alphas,
            mu_bgs,
            mu_floors,
            mu_floor_ln1p,
            mu_floor_ln_ratio,
            nll_sat,
            flat_targets,
            m_eff,
            out_edges,
            in_edges,
            out_deg,
            edge_row_idx,
            phased_is_non_contig_only,
            phased_by_last_edge,
            phased_by_last_edge_vec,
            aff_neighbors,
            has_affinity_prior,
        }
    }

    /// Returns calibrated incidence `A_{r,k}` for sample `s` and row `r` (`1.0` on exon/edge rows).
    #[inline]
    pub fn row_scale(&self, s: usize, r: usize) -> f64 {
        if r < self.phased_row_start {
            1.0
        } else {
            self.phased_scale_flat[s * self.num_phased + (r - self.phased_row_start)]
        }
    }

    /// Constructs a `FlowPath` from an ordered edge list (`SourceToExon -> ... -> ExonToSink`).
    pub fn build_flow_path(
        &self,
        graph: &SpliceGraph,
        edges: Vec<usize>,
        is_guide_seeded: bool,
        guide_idx: Option<usize>,
    ) -> Option<FlowPath> {
        if edges.len() < 2 {
            return None;
        }
        let first_edge = graph.edges.get(edges[0])?;
        let last_edge = graph.edges.get(*edges.last()?)?;
        if first_edge.kind != EdgeKind::SourceToExon || last_edge.kind != EdgeKind::ExonToSink {
            return None;
        }

        let mut nodes = Vec::with_capacity(edges.len() - 1);
        let mut non_contig_edges: SmallVec<[usize; 8]> = SmallVec::new();
        let mut introns = Vec::new();
        let mut struct_mdl = (self.out_deg[graph.source_node].max(1) as f64).ln();

        nodes.push(first_edge.to);
        for &eid in &edges[1..edges.len() - 1] {
            let e = graph.edges.get(eid)?;
            struct_mdl += (self.out_deg[e.from].max(1) as f64).ln();
            nodes.push(e.to);
            match e.kind {
                EdgeKind::Splice => {
                    non_contig_edges.push(eid);
                    let d = graph.exons[e.from].end;
                    let a = graph.exons[e.to].start;
                    if d < a {
                        introns.push((d, a));
                    }
                }
                EdgeKind::RetainedIntron => {
                    non_contig_edges.push(eid);
                }
                EdgeKind::Contiguous => {}
                _ => return None,
            }
        }
        struct_mdl += (self.out_deg[last_edge.from].max(1) as f64).ln();

        let left_node = &graph.exons[*nodes.first()?];
        let right_node = &graph.exons[*nodes.last()?];
        let (p_tss, p_tes) = match graph.strand {
            Strand::Minus => (right_node.p_tss, left_node.p_tes),
            Strand::Plus | Strand::Unstranded => (left_node.p_tss, right_node.p_tes),
        };
        let eps = 1e-4f64;
        let pen_end = -(p_tss as f64).max(eps).ln() - (p_tes as f64).max(eps).ln();

        Some(FlowPath {
            nodes,
            edges,
            non_contig_edges,
            introns,
            is_guide_seeded,
            guide_idx,
            pen_end,
            struct_mdl,
        })
    }

    /// Returns true iff `PhasedSubpath` `q_idx` matches `path` (contiguous subslice when
    /// `!is_gapped`, or ordered subsequence with fragment-compatible intervening exonic distance
    /// when `is_gapped == true`).
    #[inline]
    pub fn subpath_matches_path(&self, graph: &SpliceGraph, q_idx: usize, path: &FlowPath) -> bool {
        let q = &graph.phased_subpaths[q_idx];
        let seq = q.edge_seq.as_slice();
        if seq.is_empty() {
            return false;
        }
        if q.is_gapped {
            return matches_gapped_path(graph, path, seq, self.phased_max_gap_bp[q_idx]);
        }
        if self.phased_is_non_contig_only[q_idx] {
            contains_subslice(&path.non_contig_edges, seq)
        } else {
            contains_subslice(&path.edges, seq)
        }
    }

    /// Returns all row indices `r in 0..num_rows` covered by `path`.
    pub fn path_rows(&self, graph: &SpliceGraph, path: &FlowPath) -> Vec<usize> {
        let mut rows = Vec::with_capacity(path.nodes.len() + path.edges.len() + 4);
        self.path_rows_into(graph, path, &mut rows);
        rows
    }

    /// Appends all row indices `r in 0..num_rows` covered by `path` into `out` (cleared first).
    pub fn path_rows_into(&self, graph: &SpliceGraph, path: &FlowPath, out: &mut Vec<usize>) {
        out.clear();
        for &v in &path.nodes {
            out.push(v);
        }
        for &eid in &path.edges {
            if let Some(r) = self.edge_row_idx[eid] {
                out.push(r);
            }
        }
        if self.num_phased > 0 {
            let phased_pos = out.len();
            for &eid in &path.edges {
                if let Some(q_list) = self.phased_by_last_edge_vec.get(eid) {
                    for &q_idx in q_list {
                        if self.subpath_matches_path(graph, q_idx, path) {
                            out.push(self.phased_row_start + q_idx);
                        }
                    }
                }
            }
            if out.len() > phased_pos + 1 {
                out[phased_pos..].sort_unstable();
            }
        }
    }
}

#[inline]
fn contains_subslice(haystack: &[usize], needle: &[usize]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Checks if `seq[0..m]` appears as an ordered subsequence of `path.edges` with total
/// intervening exonic (plus retained-intron) span `<= max_gap_bp`.
#[inline]
pub fn matches_gapped_path(
    graph: &SpliceGraph,
    path: &FlowPath,
    seq: &[usize],
    max_gap_bp: u32,
) -> bool {
    if seq.is_empty() || path.edges.len() < 2 {
        return false;
    }
    let mut seq_idx = 0usize;
    let mut first_pos: Option<usize> = None;
    let mut last_pos = 0usize;
    for (pos, &eid) in path.edges.iter().enumerate() {
        if eid == seq[seq_idx] {
            if seq_idx == 0 {
                first_pos = Some(pos);
            }
            seq_idx += 1;
            if seq_idx == seq.len() {
                last_pos = pos;
                break;
            }
        }
    }
    if seq_idx != seq.len() {
        return false;
    }
    let Some(p0) = first_pos else {
        return false;
    };
    if p0 >= last_pos || max_gap_bp == u32::MAX {
        return true;
    }
    let mut acc_bp = 0u32;
    for idx in p0..last_pos {
        if let Some(&nid) = path.nodes.get(idx) {
            if let Some(ex) = graph.exons.get(nid) {
                acc_bp = acc_bp.saturating_add(ex.end.saturating_sub(ex.start));
                if acc_bp > max_gap_bp {
                    return false;
                }
            }
        }
        if idx > p0 {
            if let Some(e) = graph.edges.get(path.edges[idx]) {
                if e.kind == EdgeKind::RetainedIntron {
                    acc_bp = acc_bp.saturating_add(e.eff_len.round().max(0.0) as u32);
                    if acc_bp > max_gap_bp {
                        return false;
                    }
                }
            }
        }
    }
    acc_bp <= max_gap_bp
}

/// Seeds initial candidate set `P_0`:
/// 1) Overlapping `-G` `GuideTranscript` exact paths (`is_guide_seeded = true`),
/// 2) Surviving snapped `LongReadChain` paths (`is_guide_seeded = false`, never forcing unexpressed paths),
/// 3) Highest-support phasing-consistent source-to-sink path (found by pricing on initial state).
pub fn build_initial_paths(problem: &FlowProblem, graph: &SpliceGraph) -> Vec<FlowPath> {
    let mut paths: Vec<FlowPath> = Vec::new();
    let mut seen_edges: HashSet<Vec<usize>> = HashSet::new();

    for (gi, g) in graph.guide_transcripts.iter().enumerate() {
        if let Some(edge_seq) = map_guide_to_edges(problem, graph, g) {
            if seen_edges.insert(edge_seq.clone()) {
                if let Some(fp) = problem.build_flow_path(graph, edge_seq, true, Some(gi)) {
                    paths.push(fp);
                }
            }
        }
    }

    // Seed surviving snapped long-read chains deterministically (without setting is_guide_seeded,
    // so unexpressed chains naturally prune to zero if absent from the short-read cohort).
    if !graph.long_read_chains.is_empty() {
        let mut lr_order: Vec<usize> = (0..graph.long_read_chains.len())
            .filter(|&i| {
                let c = &graph.long_read_chains[i];
                !c.is_internal_priming_suspect
                    && c.support > 0.0
                    && (graph.strand == Strand::Unstranded
                        || c.strand == Strand::Unstranded
                        || c.strand == graph.strand)
            })
            .collect();
        lr_order.sort_by(|&a, &b| {
            let ca = &graph.long_read_chains[a];
            let cb = &graph.long_read_chains[b];
            cb.support
                .total_cmp(&ca.support)
                .then_with(|| ca.start.cmp(&cb.start))
                .then_with(|| ca.end.cmp(&cb.end))
                .then_with(|| ca.introns.cmp(&cb.introns))
        });
        let mut lr_added = 0usize;
        for ci in lr_order {
            if lr_added >= 32 {
                break;
            }
            if let Some(edge_seq) =
                map_long_read_chain_to_edges(problem, graph, &graph.long_read_chains[ci])
            {
                if seen_edges.insert(edge_seq.clone()) {
                    if let Some(fp) = problem.build_flow_path(graph, edge_seq, false, None) {
                        paths.push(fp);
                        lr_added += 1;
                    }
                }
            }
        }
    }

    // Add highest-support phasing-consistent source-to-sink path via initial pricing,
    // preferring clean all-spliced / bottleneck-dominant paths over cryptic detours or chimeras.
    let empty_w: Vec<Vec<f64>> = Vec::new();
    let csr_init = crate::flow::pricing::CsrGraph::from_problem(problem, graph);
    let peeled_first = crate::flow::pricing::peel_bottleneck_spliced_paths_ws(
        problem, graph, &csr_init, &paths, 1,
    );
    if let Some(bn_seed) = peeled_first.into_iter().next() {
        if seen_edges.insert(bn_seed.edges.clone()) {
            paths.push(bn_seed);
        }
    } else {
        let seed_cands = crate::flow::pricing::price_next_path(problem, graph, &paths, &empty_w);
        let best_spliced = seed_cands.iter().find(|p| {
            !p.edges
                .iter()
                .any(|&eid| graph.edges[eid].kind == EdgeKind::RetainedIntron)
        });
        if let Some(best_seed) = best_spliced
            .cloned()
            .or_else(|| seed_cands.into_iter().next())
        {
            if seen_edges.insert(best_seed.edges.clone()) {
                paths.push(best_seed);
            }
        }
    }

    paths
}

/// Maps a surviving snapped `LongReadChain` to a valid `SourceToExon -> ... -> ExonToSink`
/// edge sequence in `graph`.
pub fn map_long_read_chain_to_edges(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    chain: &LongReadChain,
) -> Option<Vec<usize>> {
    if graph.exons.is_empty() || chain.is_internal_priming_suspect || chain.support <= 0.0 {
        return None;
    }

    let find_contig_path = |from_v: usize, to_v: usize| -> Option<Vec<usize>> {
        if from_v == to_v {
            return Some(Vec::new());
        }
        if from_v > to_v {
            return None;
        }
        let mut cur = from_v;
        let mut seg = Vec::new();
        while cur < to_v {
            let next_e = problem.out_edges[cur].iter().copied().find(|&eid| {
                let e = &graph.edges[eid];
                e.kind == EdgeKind::Contiguous && e.to > cur && e.to <= to_v
            })?;
            seg.push(next_e);
            cur = graph.edges[next_e].to;
        }
        if cur == to_v {
            Some(seg)
        } else {
            None
        }
    };

    if chain.introns.is_empty() {
        if chain.five_prime_complete < 0.5 || chain.support < 1.0 {
            return None;
        }
        // Single-exon long read: find contiguous exon run with >= 50% reciprocal overlap
        let clen = chain.end.saturating_sub(chain.start).max(1) as f32;
        let mut best: Option<(f32, Vec<usize>)> = None;
        for &src_eid in &problem.out_edges[graph.source_node] {
            let sv = graph.edges[src_eid].to;
            if sv >= graph.exons.len() || graph.exons[sv].start >= chain.end {
                continue;
            }
            let mut cur = sv;
            let mut edges = vec![src_eid];
            loop {
                let run_s = graph.exons[sv].start;
                let run_e = graph.exons[cur].end;
                let ov = run_e.min(chain.end).saturating_sub(run_s.max(chain.start)) as f32;
                let rlen = run_e.saturating_sub(run_s).max(1) as f32;
                if ov / clen >= 0.5 && ov / rlen >= 0.5 {
                    if let Some(&snk_eid) = problem.out_edges[cur]
                        .iter()
                        .find(|&&eid| graph.edges[eid].to == graph.sink_node)
                    {
                        let mut full = edges.clone();
                        full.push(snk_eid);
                        let jac =
                            ov / (run_e.max(chain.end) - run_s.min(chain.start)).max(1) as f32;
                        if best.as_ref().map(|(bj, _)| jac > *bj).unwrap_or(true) {
                            best = Some((jac, full));
                        }
                    }
                }
                let Some(&next_e) = problem.out_edges[cur].iter().find(|&&eid| {
                    let e = &graph.edges[eid];
                    e.kind == EdgeKind::Contiguous
                        && e.to > cur
                        && graph.exons[e.to].start < chain.end
                }) else {
                    break;
                };
                edges.push(next_e);
                cur = graph.edges[next_e].to;
            }
        }
        return best.map(|(_, e)| e);
    }

    // Multi-exon chain: match every intron to a Splice edge in `graph`
    let mut splice_eids = Vec::with_capacity(chain.introns.len());
    for &(d, a) in &chain.introns {
        let matched = graph
            .edges
            .iter()
            .filter(|e| {
                e.kind == EdgeKind::Splice
                    && e.from < graph.exons.len()
                    && e.to < graph.exons.len()
                    && graph.exons[e.from].end == d
                    && graph.exons[e.to].start == a
            })
            .max_by(|x, y| {
                x.junc_support
                    .total_cmp(&y.junc_support)
                    .then_with(|| y.id.cmp(&x.id))
            })?;
        splice_eids.push(matched.id);
    }

    // Choose best start node reaching first_splice.from via Contiguous edges
    let first_donor_v = graph.edges[splice_eids[0]].from;
    let mut left_nodes = vec![first_donor_v];
    let mut cur_l = first_donor_v;
    while let Some(&prev_e) = problem.in_edges[cur_l].iter().find(|&&eid| {
        let e = &graph.edges[eid];
        e.kind == EdgeKind::Contiguous && e.from < cur_l
    }) {
        cur_l = graph.edges[prev_e].from;
        left_nodes.push(cur_l);
    }
    let mut best_start: Option<(u32, usize, usize)> = None; // (dist, start_v, src_eid)
    for &sv in &left_nodes {
        let Some(&src_eid) = problem.out_edges[graph.source_node]
            .iter()
            .find(|&&eid| graph.edges[eid].to == sv)
        else {
            continue;
        };
        let dist = if chain.five_prime_complete < 0.5 && graph.strand != Strand::Minus {
            // 5'-truncated on Plus strand: prefer upstream full-length start node
            sv as u32
        } else {
            graph.exons[sv].start.abs_diff(chain.start)
        };
        if best_start
            .as_ref()
            .map(|(bd, bv, _)| dist < *bd || (dist == *bd && sv < *bv))
            .unwrap_or(true)
        {
            best_start = Some((dist, sv, src_eid));
        }
    }
    let (_, start_v, src_eid) = best_start?;

    // Choose best end node reachable from last_splice.to via Contiguous edges
    let last_acc_v = graph.edges[*splice_eids.last()?].to;
    let mut right_nodes = vec![last_acc_v];
    let mut cur_r = last_acc_v;
    while let Some(&next_e) = problem.out_edges[cur_r].iter().find(|&&eid| {
        let e = &graph.edges[eid];
        e.kind == EdgeKind::Contiguous && e.to > cur_r && e.to < graph.exons.len()
    }) {
        cur_r = graph.edges[next_e].to;
        right_nodes.push(cur_r);
    }
    let mut best_end: Option<(u32, usize, usize)> = None; // (dist, end_v, snk_eid)
    for &ev in &right_nodes {
        let Some(&snk_eid) = problem.out_edges[ev]
            .iter()
            .find(|&&eid| graph.edges[eid].to == graph.sink_node)
        else {
            continue;
        };
        let dist = if chain.five_prime_complete < 0.5 && graph.strand == Strand::Minus {
            // 5'-truncated on Minus strand: prefer rightmost full-length start node
            (graph.exons.len().saturating_sub(ev)) as u32
        } else {
            graph.exons[ev].end.abs_diff(chain.end)
        };
        if best_end
            .as_ref()
            .map(|(bd, bv, _)| dist < *bd || (dist == *bd && ev > *bv))
            .unwrap_or(true)
        {
            best_end = Some((dist, ev, snk_eid));
        }
    }
    let (_, end_v, snk_eid) = best_end?;

    let mut edges = Vec::with_capacity(splice_eids.len() * 2 + 4);
    edges.push(src_eid);
    edges.extend(find_contig_path(start_v, first_donor_v)?);
    for (idx, &seid) in splice_eids.iter().enumerate() {
        edges.push(seid);
        if idx + 1 < splice_eids.len() {
            let v = graph.edges[seid].to;
            let u = graph.edges[splice_eids[idx + 1]].from;
            edges.extend(find_contig_path(v, u)?);
        }
    }
    edges.extend(find_contig_path(last_acc_v, end_v)?);
    edges.push(snk_eid);
    Some(edges)
}

fn map_guide_to_edges(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    g: &crate::types::GuideTranscript,
) -> Option<Vec<usize>> {
    if g.exons.is_empty() || graph.exons.is_empty() {
        return None;
    }
    let mut edges = Vec::new();

    // Find starting node matching g.exons[0].0
    let first_start = g.exons[0].0;
    let first_node = graph.exons.iter().position(|n| n.start == first_start)?;
    let source_edge = *problem.out_edges[graph.source_node]
        .iter()
        .find(|&&eid| graph.edges[eid].to == first_node)?;
    edges.push(source_edge);

    let mut cur_node = first_node;
    for (ei, &(es, ee)) in g.exons.iter().enumerate() {
        if graph.exons[cur_node].start != es {
            return None;
        }
        // Walk Contiguous edges across sub-exon nodes until reaching ee
        while graph.exons[cur_node].end < ee {
            let next_edge = *problem.out_edges[cur_node].iter().find(|&&eid| {
                let e = &graph.edges[eid];
                e.kind == EdgeKind::Contiguous && graph.exons[e.to].end <= ee
            })?;
            edges.push(next_edge);
            cur_node = graph.edges[next_edge].to;
        }
        if graph.exons[cur_node].end != ee {
            return None;
        }

        if ei + 1 < g.exons.len() {
            let next_start = g.exons[ei + 1].0;
            let jump_edge = *problem.out_edges[cur_node].iter().find(|&&eid| {
                let e = &graph.edges[eid];
                (e.kind == EdgeKind::Splice || e.kind == EdgeKind::RetainedIntron)
                    && graph.exons[e.to].start == next_start
            })?;
            edges.push(jump_edge);
            cur_node = graph.edges[jump_edge].to;
        }
    }

    let sink_edge = *problem.out_edges[cur_node]
        .iter()
        .find(|&&eid| graph.edges[eid].to == graph.sink_node)?;
    edges.push(sink_edge);

    Some(edges)
}

/// Reusable arena workspace for Gram-accelerated AVX2+FMA IRLS-NNLS and NB objective evaluation.
pub struct IrlsWorkspace {
    pub flat_rows: Vec<usize>,
    pub row_offsets: Vec<usize>,
    path_unphased_offsets: Vec<usize>,
    row_counts: Vec<usize>,
    row_path_offsets: Vec<usize>,
    row_paths_flat: Vec<usize>,
    row_cursor: Vec<usize>,
    gram: Vec<f64>,
    rhs: Vec<f64>,
    w_s: Vec<f64>,
    mu: Vec<f64>,
    irls_wt: Vec<f64>,
    temp_rows: Vec<usize>,
    nz_offsets: Vec<usize>,
    nz_cols: Vec<usize>,
    adj_stamp: Vec<u32>,
    w_prev: Vec<f64>,
    pub sample_nb: Vec<f64>,
    mu_base: Vec<f64>,
    base_sample_nb: Vec<f64>,
    base_active_cnt: Vec<usize>,
    cand_active_cnt: Vec<usize>,
    cand_rows: Vec<usize>,
    row_in_cand: Vec<u32>,
    cand_row_stamp: u32,
    pub cand_w_flat: Vec<f64>,
    cand_w_prev_flat: Vec<f64>,
    cand_w_solved: Vec<bool>,
    base_omega: Vec<f64>,
    loo_w_init: Vec<f64>,
    loo_active_cnt: Vec<usize>,
    comp_paths_with_rm: Vec<usize>,
    comp_paths: Vec<usize>,
    comp_rows: Vec<usize>,
    comp_global_to_local: Vec<usize>,
    comp_local_nz_off: Vec<usize>,
    comp_local_nz_col: Vec<usize>,
    comp_local_row_off: Vec<usize>,
    comp_local_row_paths: Vec<usize>,
    comp_adj_stamp: Vec<u32>,
    comp_row_seen: Vec<u32>,
    comp_row_stamp: u32,
    base_comps: Vec<usize>,
    base_row_comp: Vec<usize>,
    base_comp_path_off: Vec<usize>,
    base_comp_paths_flat: Vec<usize>,
    base_comp_row_off: Vec<usize>,
    base_comp_rows_flat: Vec<usize>,
    base_comp_sample_nb: Vec<f64>,
    cand_touched_comps: Vec<usize>,
    cand_comp_stamp: Vec<u32>,
    cand_comp_stamp_val: u32,
    temp_rows2: Vec<usize>,
    base_gram: Vec<f64>,
    base_rhs: Vec<f64>,
    base_row_wta2: Vec<f64>,
    base_row_wty: Vec<f64>,
    base_row_nb: Vec<f64>,
    base_gram_k: usize,
    loo_base_ready: bool,
    swap_cand_nbrs: Vec<usize>,
    swap_cand_adj_stamp: Vec<u32>,
    swap_cand_stamp_val: u32,
    active_rows: Vec<usize>,
    active_unphased_end: usize,
    grad_cd: Vec<f64>,
    cert_orig_row_offsets: Vec<usize>,
    cert_orig_unphased_offsets: Vec<usize>,
    cert_orig_flat_rows: Vec<usize>,
    cert_keep_indices: Vec<usize>,
    cert_eval_rows: Vec<usize>,
    cert_unclaimed_rows: Vec<usize>,
}

impl Default for IrlsWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl IrlsWorkspace {
    pub fn base_sample_nb_slice(&self) -> &[f64] {
        &self.base_sample_nb
    }

    pub fn new() -> Self {
        Self {
            flat_rows: Vec::new(),
            row_offsets: Vec::new(),
            path_unphased_offsets: Vec::new(),
            row_counts: Vec::new(),
            row_path_offsets: Vec::new(),
            row_paths_flat: Vec::new(),
            row_cursor: Vec::new(),
            gram: Vec::new(),
            rhs: Vec::new(),
            w_s: Vec::new(),
            mu: Vec::new(),
            irls_wt: Vec::new(),
            temp_rows: Vec::new(),
            nz_offsets: Vec::new(),
            nz_cols: Vec::new(),
            adj_stamp: Vec::new(),
            w_prev: Vec::new(),
            sample_nb: Vec::new(),
            mu_base: Vec::new(),
            base_sample_nb: Vec::new(),
            base_active_cnt: Vec::new(),
            cand_active_cnt: Vec::new(),
            cand_rows: Vec::new(),
            row_in_cand: Vec::new(),
            cand_row_stamp: 0,
            cand_w_flat: Vec::new(),
            cand_w_prev_flat: Vec::new(),
            cand_w_solved: Vec::new(),
            base_omega: Vec::new(),
            loo_w_init: Vec::new(),
            loo_active_cnt: Vec::new(),
            comp_paths_with_rm: Vec::new(),
            comp_paths: Vec::new(),
            comp_rows: Vec::new(),
            comp_global_to_local: Vec::new(),
            comp_local_nz_off: Vec::new(),
            comp_local_nz_col: Vec::new(),
            comp_local_row_off: Vec::new(),
            comp_local_row_paths: Vec::new(),
            comp_adj_stamp: Vec::new(),
            comp_row_seen: Vec::new(),
            comp_row_stamp: 0,
            base_comps: Vec::new(),
            base_row_comp: Vec::new(),
            base_comp_path_off: Vec::new(),
            base_comp_paths_flat: Vec::new(),
            base_comp_row_off: Vec::new(),
            base_comp_rows_flat: Vec::new(),
            base_comp_sample_nb: Vec::new(),
            cand_touched_comps: Vec::new(),
            cand_comp_stamp: Vec::new(),
            cand_comp_stamp_val: 0,
            temp_rows2: Vec::new(),
            base_gram: Vec::new(),
            base_rhs: Vec::new(),
            base_row_wta2: Vec::new(),
            base_row_wty: Vec::new(),
            base_row_nb: Vec::new(),
            base_gram_k: 0,
            loo_base_ready: false,
            swap_cand_nbrs: Vec::new(),
            swap_cand_adj_stamp: Vec::new(),
            swap_cand_stamp_val: 0,
            active_rows: Vec::new(),
            active_unphased_end: 0,
            grad_cd: Vec::new(),
            cert_orig_row_offsets: Vec::new(),
            cert_orig_unphased_offsets: Vec::new(),
            cert_orig_flat_rows: Vec::new(),
            cert_keep_indices: Vec::new(),
            cert_eval_rows: Vec::new(),
            cert_unclaimed_rows: Vec::new(),
        }
    }

    /// Indexes `paths` into flat path->row and inverted row->path CSR buffers (zero extra `Vec`s per path).
    pub fn index_paths(&mut self, problem: &FlowProblem, graph: &SpliceGraph, paths: &[FlowPath]) {
        self.base_gram_k = 0;
        self.loo_base_ready = false;
        let k = paths.len();
        let num_rows = problem.num_rows;
        self.flat_rows.clear();
        self.row_offsets.clear();
        self.row_offsets.reserve(k + 1);
        self.row_offsets.push(0);
        self.path_unphased_offsets.clear();
        self.path_unphased_offsets.reserve(k);

        self.row_counts.resize(num_rows, 0);
        self.row_counts.fill(0);

        for p in paths {
            let path_start = self.flat_rows.len();
            problem.path_rows_into(graph, p, &mut self.temp_rows);
            let mid = self
                .temp_rows
                .partition_point(|&r| r < problem.phased_row_start);
            self.path_unphased_offsets.push(path_start + mid);
            self.flat_rows.extend_from_slice(&self.temp_rows);
            self.row_offsets.push(self.flat_rows.len());
            for &r in &self.temp_rows {
                self.row_counts[r] += 1;
            }
        }

        self.row_path_offsets.resize(num_rows + 1, 0);
        let mut acc = 0usize;
        for r in 0..num_rows {
            self.row_path_offsets[r] = acc;
            acc += self.row_counts[r];
        }
        self.row_path_offsets[num_rows] = acc;

        self.row_paths_flat.resize(acc, 0);
        self.row_cursor.resize(num_rows, 0);
        self.row_cursor
            .copy_from_slice(&self.row_path_offsets[..num_rows]);

        for i in 0..k {
            let s = self.row_offsets[i];
            let e = self.row_offsets[i + 1];
            for &r in &self.flat_rows[s..e] {
                let pos = self.row_cursor[r];
                self.row_paths_flat[pos] = i;
                self.row_cursor[r] = pos + 1;
            }
        }

        self.active_rows.clear();
        let unphased_limit = problem.phased_row_start.min(num_rows);
        for r in 0..unphased_limit {
            if self.row_path_offsets[r + 1] > self.row_path_offsets[r] {
                self.active_rows.push(r);
            }
        }
        self.active_unphased_end = self.active_rows.len();
        for r in unphased_limit..num_rows {
            if self.row_path_offsets[r + 1] > self.row_path_offsets[r] {
                self.active_rows.push(r);
            }
        }

        self.nz_offsets.clear();
        if k > 16 {
            self.nz_cols.clear();
            self.nz_offsets.push(0);
            self.adj_stamp.resize(k, 0);
            self.adj_stamp.fill(0);
            let mut stamp = 1u32;
            for i in 0..k {
                let start_pos = self.nz_cols.len();
                let s = self.row_offsets[i];
                let e = self.row_offsets[i + 1];
                for &r in &self.flat_rows[s..e] {
                    let ps = self.row_path_offsets[r];
                    let pe = self.row_path_offsets[r + 1];
                    for &j in &self.row_paths_flat[ps..pe] {
                        if j != i && self.adj_stamp[j] != stamp {
                            self.adj_stamp[j] = stamp;
                            self.nz_cols.push(j);
                        }
                    }
                }
                self.nz_cols[start_pos..].sort_unstable();
                self.nz_offsets.push(self.nz_cols.len());
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    self.adj_stamp.fill(0);
                    stamp = 1;
                }
            }
        }
    }

    #[inline]
    pub fn path_row_slice(&self, i: usize) -> &[usize] {
        &self.flat_rows[self.row_offsets[i]..self.row_offsets[i + 1]]
    }

    #[inline]
    pub fn row_path_slice(&self, r: usize) -> &[usize] {
        &self.row_paths_flat[self.row_path_offsets[r]..self.row_path_offsets[r + 1]]
    }
}

/// Master problem (`solve_irls_nnls`):
/// For fixed path set `P`, solves per-sample decoupled IRLS-NNLS (`3` outer IRLS updates
/// using NB variance `v_r = mu_tilde + alpha * mu_tilde^2` and warm-started projected
/// coordinate descent with `w_{k,s} >= 0`).
pub fn solve_irls_nnls(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w_init: Option<&[Vec<f64>]>,
) -> Vec<Vec<f64>> {
    let mut ws = IrlsWorkspace::new();
    solve_irls_nnls_ws(&mut ws, problem, graph, paths, w_init)
}

/// Workspace-reusing Gram-accelerated AVX2+FMA IRLS-NNLS solver (exact equivalence to scalar IRLS).
pub fn solve_irls_nnls_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w_init: Option<&[Vec<f64>]>,
) -> Vec<Vec<f64>> {
    let k = paths.len();
    let n = problem.n_samples;
    if k == 0 || n == 0 || problem.num_rows == 0 {
        return vec![vec![0.0; n]; k];
    }
    ws.index_paths(problem, graph, paths);
    solve_irls_nnls_indexed(ws, problem, k, w_init)
}

#[inline]
fn run_gram_cd(
    gram: &[f64],
    rhs: &[f64],
    k: usize,
    w_s: &mut [f64],
    grad_cd: &mut Vec<f64>,
    nz_offsets: &[usize],
    nz_cols: &[usize],
) -> f64 {
    run_gram_cd_tol(gram, rhs, k, w_s, grad_cd, nz_offsets, nz_cols, 80, 1e-4)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_gram_cd_tol(
    gram: &[f64],
    rhs: &[f64],
    k: usize,
    w_s: &mut [f64],
    grad_cd: &mut Vec<f64>,
    nz_offsets: &[usize],
    nz_cols: &[usize],
    max_sweeps: usize,
    stop_tol: f64,
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::nn::simd::has_avx2_fma() {
            // SAFETY: AVX2+FMA verified at runtime via OnceLock.
            return unsafe {
                run_gram_cd_avx2(
                    gram, rhs, k, w_s, grad_cd, nz_offsets, nz_cols, max_sweeps, stop_tol,
                )
            };
        }
    }
    run_gram_cd_inner::<false>(
        gram, rhs, k, w_s, grad_cd, nz_offsets, nz_cols, max_sweeps, stop_tol,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gram_cd_avx2(
    gram: &[f64],
    rhs: &[f64],
    k: usize,
    w_s: &mut [f64],
    grad_cd: &mut Vec<f64>,
    nz_offsets: &[usize],
    nz_cols: &[usize],
    max_sweeps: usize,
    stop_tol: f64,
) -> f64 {
    run_gram_cd_inner::<true>(
        gram, rhs, k, w_s, grad_cd, nz_offsets, nz_cols, max_sweeps, stop_tol,
    )
}

#[inline(always)]
unsafe fn gram_add_upper_local(
    gram: *mut f64,
    rhs: *mut f64,
    sub_k: usize,
    plist: &[usize],
    wta2: f64,
    wty: f64,
) {
    let n = plist.len();
    let pp = plist.as_ptr();
    for a_idx in 0..n {
        let li = *pp.add(a_idx);
        debug_assert!(li < sub_k);
        *rhs.add(li) += wty;
        let row_base = li * sub_k;
        *gram.add(row_base + li) += wta2;
        for b_idx in (a_idx + 1)..n {
            let lj = *pp.add(b_idx);
            debug_assert!(lj < sub_k);
            *gram.add(row_base + lj) += wta2;
        }
    }
}

#[inline(always)]
unsafe fn gram_add_upper_masked(
    gram: *mut f64,
    rhs: *mut f64,
    k: usize,
    plist: &[usize],
    skip_path: usize,
    wta2: f64,
    wty: f64,
) {
    let n = plist.len();
    let pp = plist.as_ptr();
    for a_idx in 0..n {
        let pi = *pp.add(a_idx);
        if pi == skip_path {
            continue;
        }
        debug_assert!(pi < k);
        *rhs.add(pi) += wty;
        let row_base = pi * k;
        *gram.add(row_base + pi) += wta2;
        for b_idx in (a_idx + 1)..n {
            let pj = *pp.add(b_idx);
            if pj == skip_path {
                continue;
            }
            debug_assert!(pj < k);
            *gram.add(row_base + pj) += wta2;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_gram_cd_inner<const USE_AVX2: bool>(
    gram: &[f64],
    rhs: &[f64],
    k: usize,
    w_s: &mut [f64],
    grad_cd: &mut Vec<f64>,
    nz_offsets: &[usize],
    nz_cols: &[usize],
    max_sweeps: usize,
    stop_tol: f64,
) -> f64 {
    grad_cd.resize(k, 0.0);
    let gram_s = &gram[..k * k];
    let rhs_s = &rhs[..k];
    let w_sl = &mut w_s[..k];
    let grad_sl = &mut grad_cd[..k];
    let mut outer_change = 0.0f64;
    if k <= 16 || nz_offsets.len() <= k {
        for i in 0..k {
            let g_row = &gram_s[i * k..(i + 1) * k];
            #[cfg(target_arch = "x86_64")]
            let dot_all = if USE_AVX2 {
                // SAFETY: USE_AVX2 is only true inside `run_gram_cd_avx2`.
                unsafe { dot_f64_avx2(g_row, w_sl) }
            } else {
                dot_f64_scalar(g_row, w_sl)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let dot_all = {
                let _ = USE_AVX2;
                dot_f64_scalar(g_row, w_sl)
            };
            grad_sl[i] = dot_all - rhs_s[i];
        }
    } else if w_sl.iter().all(|&v| v == 0.0) {
        for i in 0..k {
            grad_sl[i] = -rhs_s[i];
        }
    } else {
        let gp_all = gram_s.as_ptr();
        let wp = w_sl.as_ptr();
        let nzp = nz_cols.as_ptr();
        for i in 0..k {
            // SAFETY: `i < k`, `gram_s.len() == k * k`, `nz_offsets.len() > k`, and every `nz_cols` index is `< k`.
            unsafe {
                let g_row = gp_all.add(i * k);
                let mut dot_all = *g_row.add(i) * *wp.add(i);
                let c0 = *nz_offsets.get_unchecked(i);
                let c1 = *nz_offsets.get_unchecked(i + 1);
                let mut idx = c0;
                while idx + 4 <= c1 {
                    let j0 = *nzp.add(idx);
                    let j1 = *nzp.add(idx + 1);
                    let j2 = *nzp.add(idx + 2);
                    let j3 = *nzp.add(idx + 3);
                    debug_assert!(j0 < k && j1 < k && j2 < k && j3 < k);
                    dot_all += *g_row.add(j0) * *wp.add(j0);
                    dot_all += *g_row.add(j1) * *wp.add(j1);
                    dot_all += *g_row.add(j2) * *wp.add(j2);
                    dot_all += *g_row.add(j3) * *wp.add(j3);
                    idx += 4;
                }
                while idx < c1 {
                    let j = *nzp.add(idx);
                    debug_assert!(j < k);
                    dot_all += *g_row.add(j) * *wp.add(j);
                    idx += 1;
                }
                *grad_sl.get_unchecked_mut(i) = dot_all - *rhs_s.get_unchecked(i);
            }
        }
    }
    if use_dense_gram(k, nz_offsets) {
        for _sweep in 0..max_sweeps {
            let mut max_delta = 0.0f64;
            for i in 0..k {
                let old_w = w_sl[i];
                let gi = grad_sl[i];
                if old_w == 0.0 && gi >= 0.0 {
                    continue;
                }
                let g_row = &gram_s[i * k..(i + 1) * k];
                let den = g_row[i];
                let new_w = if den > 1e-12 {
                    (old_w - gi / den).max(0.0)
                } else {
                    0.0
                };
                let delta = new_w - old_w;
                if delta.abs() > 1e-9 {
                    w_sl[i] = new_w;
                    let ad = delta.abs();
                    max_delta = max_delta.max(ad);
                    outer_change = outer_change.max(ad);
                    #[cfg(target_arch = "x86_64")]
                    if USE_AVX2 && k >= 4 {
                        use std::arch::x86_64::*;
                        // SAFETY: USE_AVX2 is only true inside `run_gram_cd_avx2`, and `k <= grad_sl.len()`, `k <= g_row.len()`.
                        unsafe {
                            let vd = _mm256_set1_pd(delta);
                            let gp = g_row.as_ptr();
                            let cp = grad_sl.as_mut_ptr();
                            let mut j = 0usize;
                            while j + 8 <= k {
                                let vg0 = _mm256_loadu_pd(gp.add(j));
                                let vc0 = _mm256_loadu_pd(cp.add(j));
                                let vg1 = _mm256_loadu_pd(gp.add(j + 4));
                                let vc1 = _mm256_loadu_pd(cp.add(j + 4));
                                let vp0 = _mm256_mul_pd(vg0, vd);
                                let vp1 = _mm256_mul_pd(vg1, vd);
                                _mm256_storeu_pd(cp.add(j), _mm256_add_pd(vc0, vp0));
                                _mm256_storeu_pd(cp.add(j + 4), _mm256_add_pd(vc1, vp1));
                                j += 8;
                            }
                            while j + 4 <= k {
                                let vg = _mm256_loadu_pd(gp.add(j));
                                let vc = _mm256_loadu_pd(cp.add(j));
                                let vp = _mm256_mul_pd(vg, vd);
                                _mm256_storeu_pd(cp.add(j), _mm256_add_pd(vc, vp));
                                j += 4;
                            }
                            while j < k {
                                *cp.add(j) += *gp.add(j) * delta;
                                j += 1;
                            }
                        }
                    } else {
                        for j in 0..k {
                            grad_sl[j] += g_row[j] * delta;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = USE_AVX2;
                        for j in 0..k {
                            grad_sl[j] += g_row[j] * delta;
                        }
                    }
                }
            }
            if max_delta < stop_tol {
                break;
            }
        }
    } else {
        for _sweep in 0..max_sweeps {
            let mut max_delta = 0.0f64;
            for i in 0..k {
                let old_w = w_sl[i];
                let gi = grad_sl[i];
                if old_w == 0.0 && gi >= 0.0 {
                    continue;
                }
                let g_row = &gram_s[i * k..(i + 1) * k];
                let den = g_row[i];
                let new_w = if den > 1e-12 {
                    (old_w - gi / den).max(0.0)
                } else {
                    0.0
                };
                let delta = new_w - old_w;
                if delta.abs() > 1e-9 {
                    w_sl[i] = new_w;
                    let ad = delta.abs();
                    max_delta = max_delta.max(ad);
                    outer_change = outer_change.max(ad);
                    grad_sl[i] += den * delta;
                    let c0 = nz_offsets[i];
                    let c1 = nz_offsets[i + 1];
                    // SAFETY: `nz_cols[c0..c1]` entries are `< k`, and `g_row.len() == k == grad_sl.len()`.
                    unsafe {
                        let gp = g_row.as_ptr();
                        let cp = grad_sl.as_mut_ptr();
                        let nzp = nz_cols.as_ptr();
                        let mut idx = c0;
                        while idx + 4 <= c1 {
                            let j0 = *nzp.add(idx);
                            let j1 = *nzp.add(idx + 1);
                            let j2 = *nzp.add(idx + 2);
                            let j3 = *nzp.add(idx + 3);
                            debug_assert!(j0 < k && j1 < k && j2 < k && j3 < k);
                            *cp.add(j0) += *gp.add(j0) * delta;
                            *cp.add(j1) += *gp.add(j1) * delta;
                            *cp.add(j2) += *gp.add(j2) * delta;
                            *cp.add(j3) += *gp.add(j3) * delta;
                            idx += 4;
                        }
                        while idx < c1 {
                            let j = *nzp.add(idx);
                            debug_assert!(j < k);
                            *cp.add(j) += *gp.add(j) * delta;
                            idx += 1;
                        }
                    }
                }
            }
            if max_delta < stop_tol {
                break;
            }
        }
    }
    outer_change
}

#[inline]
fn solve_sample_irls_indexed(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    k: usize,
    s: usize,
    prev_len: usize,
    w_s_init: &[f64],
) {
    solve_sample_irls_indexed_masked_iters(ws, problem, k, s, prev_len, w_s_init, usize::MAX, 3);
}

/// Masked variant of `solve_sample_irls_indexed` skipping path `skip_path` (`usize::MAX` = none)
/// without re-indexing `ws` or cloning `paths`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_sample_irls_indexed_masked_iters(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    k: usize,
    s: usize,
    prev_len: usize,
    w_s_init: &[f64],
    skip_path: usize,
    max_irls_iters: usize,
) {
    let num_rows = problem.num_rows;
    let alpha = problem.alphas[s];
    let mu_bg = problem.mu_bgs[s];
    let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

    ws.w_s[..k].copy_from_slice(&w_s_init[..k]);
    if skip_path < k {
        ws.w_s[skip_path] = 0.0;
    }
    if prev_len == 0 && !ws.active_rows.iter().any(|&r| target[r] > 0.0) {
        ws.w_s[..k].fill(0.0);
        return;
    }
    for &r in &ws.active_rows {
        ws.mu[r] = 0.0;
    }
    for i in 0..k {
        if i == skip_path {
            continue;
        }
        if i < prev_len {
            let wi = ws.w_s[i];
            if wi > 0.0 {
                let rs = ws.row_offsets[i];
                let mid = ws.path_unphased_offsets[i];
                let re = ws.row_offsets[i + 1];
                for &r in &ws.flat_rows[rs..mid] {
                    ws.mu[r] += wi;
                }
                for &r in &ws.flat_rows[mid..re] {
                    ws.mu[r] += wi * problem.row_scale(s, r);
                }
            }
        }
    }
    for i in 0..k {
        if i == skip_path {
            continue;
        }
        if ws.w_s[i] == 0.0 && i >= prev_len {
            let mut min_res = f64::INFINITY;
            let rs = ws.row_offsets[i];
            let mid = ws.path_unphased_offsets[i];
            let re = ws.row_offsets[i + 1];
            for &r in &ws.flat_rows[rs..mid] {
                let res = (target[r] - ws.mu[r]).max(0.0);
                min_res = min_res.min(res);
            }
            for &r in &ws.flat_rows[mid..re] {
                let a_r = problem.row_scale(s, r);
                if a_r > 1e-6 {
                    let res = (target[r] - ws.mu[r]).max(0.0) / a_r;
                    min_res = min_res.min(res);
                }
            }
            if min_res.is_finite() && min_res > 0.0 {
                ws.w_s[i] = min_res;
                for &r in &ws.flat_rows[rs..mid] {
                    ws.mu[r] += min_res;
                }
                for &r in &ws.flat_rows[mid..re] {
                    ws.mu[r] += min_res * problem.row_scale(s, r);
                }
            }
        }
    }

    let mu0 = mu_bg.max(0.25);
    let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
    let max_irls_iters = max_irls_iters.max(1);
    for irls_iter in 0..max_irls_iters {
        zero_gram_rhs(&mut ws.gram, &mut ws.rhs, k, &ws.nz_offsets, &ws.nz_cols);
        assert!(ws.gram.len() >= k * k && ws.rhs.len() >= k);
        let gram_ptr = ws.gram.as_mut_ptr();
        let rhs_ptr = ws.rhs.as_mut_ptr();

        if skip_path >= k {
            for &r in &ws.active_rows[..ws.active_unphased_end] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let wty = wt * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_local(gram_ptr, rhs_ptr, k, plist, wt, wty);
                }
            }
            for &r in &ws.active_rows[ws.active_unphased_end..] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                if y <= 0.0 || mu_r >= y {
                    continue;
                }
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let a_r = problem.row_scale(s, r);
                let wta = wt * a_r;
                let wta2 = wta * a_r;
                let wty = wta * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_local(gram_ptr, rhs_ptr, k, plist, wta2, wty);
                }
            }
        } else {
            for &r in &ws.active_rows[..ws.active_unphased_end] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let wty = wt * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_masked(gram_ptr, rhs_ptr, k, plist, skip_path, wt, wty);
                }
            }
            for &r in &ws.active_rows[ws.active_unphased_end..] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                if y <= 0.0 || mu_r >= y {
                    continue;
                }
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let a_r = problem.row_scale(s, r);
                let wta = wt * a_r;
                let wta2 = wta * a_r;
                let wty = wta * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_masked(gram_ptr, rhs_ptr, k, plist, skip_path, wta2, wty);
                }
            }
        }
        if k > 16 && ws.nz_offsets.len() > k {
            for pi in 0..k {
                let row_base = pi * k;
                let c0 = ws.nz_offsets[pi];
                let c1 = ws.nz_offsets[pi + 1];
                for &pj in &ws.nz_cols[c0..c1] {
                    if pj > pi {
                        ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                    }
                }
            }
        } else {
            for pi in 0..k {
                let row_base = pi * k;
                for pj in (pi + 1)..k {
                    ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                }
            }
        }

        let outer_change = run_gram_cd(
            &ws.gram,
            &ws.rhs,
            k,
            &mut ws.w_s,
            &mut ws.grad_cd,
            &ws.nz_offsets,
            &ws.nz_cols,
        );
        if skip_path < k {
            ws.w_s[skip_path] = 0.0;
        }

        if irls_iter + 1 < max_irls_iters {
            if outer_change <= 1e-7 {
                break;
            }
            for &r in &ws.active_rows {
                ws.mu[r] = 0.0;
            }
            for i in 0..k {
                if i == skip_path {
                    continue;
                }
                let wi = ws.w_s[i];
                if wi > 0.0 {
                    let rs = ws.row_offsets[i];
                    let mid = ws.path_unphased_offsets[i];
                    let re = ws.row_offsets[i + 1];
                    for &r in &ws.flat_rows[rs..mid] {
                        ws.mu[r] += wi;
                    }
                    for &r in &ws.flat_rows[mid..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
        }
    }
}

/// Solves IRLS-NNLS using an already-indexed `IrlsWorkspace`.
pub fn solve_irls_nnls_indexed(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    k: usize,
    w_init: Option<&[Vec<f64>]>,
) -> Vec<Vec<f64>> {
    solve_irls_nnls_indexed_iters(ws, problem, k, w_init, 3)
}

/// Solves IRLS-NNLS using an already-indexed `IrlsWorkspace` with a bounded IRLS iteration count.
pub fn solve_irls_nnls_indexed_iters_flat_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    k: usize,
    prev_len: usize,
    max_irls_iters: usize,
) {
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    if k == 0 || n == 0 || num_rows == 0 {
        return;
    }

    ws.mu.resize(num_rows, 0.0);
    ws.irls_wt.resize(num_rows, 0.0);
    ws.gram.resize(k * k, 0.0);
    ws.gram.fill(0.0);
    ws.rhs.resize(k, 0.0);
    ws.w_s.resize(k, 0.0);

    for s in 0..n {
        let w_ptr = unsafe { ws.cand_w_flat.as_ptr().add(s * k) };
        // SAFETY: `ws.cand_w_flat.len() >= n * k` and `solve_sample_irls_indexed_masked_iters`
        // never reads or mutates `ws.cand_w_flat`.
        let w_init_slice = unsafe { std::slice::from_raw_parts(w_ptr, k) };
        solve_sample_irls_indexed_masked_iters(
            ws,
            problem,
            k,
            s,
            prev_len,
            w_init_slice,
            usize::MAX,
            max_irls_iters,
        );
        let dst = &mut ws.cand_w_flat[s * k..(s + 1) * k];
        for i in 0..k {
            dst[i] = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
        }
    }

    // Optional Affinity Graph-Laplacian Cross-Sample Prior:
    // One symmetric Jacobi coupled pass sharing strength strictly among true biological
    // replicates (r_{s,s'} > 0.85), imposing ZERO penalty across distinct cell types (r <= 0.85).
    if problem.has_affinity_prior {
        ws.cand_w_prev_flat.resize(n * k, 0.0);
        ws.cand_w_prev_flat[..n * k].copy_from_slice(&ws.cand_w_flat[..n * k]);
        for s in 0..n {
            if problem.aff_neighbors[s].is_empty() {
                continue;
            }
            let prev_s = &ws.cand_w_prev_flat[s * k..(s + 1) * k];
            let any_active_in_hood = prev_s.iter().any(|&v| v > 0.0)
                || problem.aff_neighbors[s].iter().any(|&(sp, _, _)| {
                    ws.cand_w_prev_flat[sp * k..(sp + 1) * k]
                        .iter()
                        .any(|&v| v > 0.0)
                });
            if !any_active_in_hood {
                continue;
            }
            let alpha = problem.alphas[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

            for &r in &ws.active_rows {
                ws.mu[r] = 0.0;
            }
            for i in 0..k {
                let wi = prev_s[i];
                ws.w_s[i] = wi;
                if wi > 0.0 {
                    let rs = ws.row_offsets[i];
                    let mid = ws.path_unphased_offsets[i];
                    let re = ws.row_offsets[i + 1];
                    for &r in &ws.flat_rows[rs..mid] {
                        ws.mu[r] += wi;
                    }
                    for &r in &ws.flat_rows[mid..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }

            let mu0 = mu_bg.max(0.25);
            let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
            zero_gram_rhs(&mut ws.gram, &mut ws.rhs, k, &ws.nz_offsets, &ws.nz_cols);
            let gram_ptr = ws.gram.as_mut_ptr();
            let rhs_ptr = ws.rhs.as_mut_ptr();
            for &r in &ws.active_rows[..ws.active_unphased_end] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let wty = wt * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_local(gram_ptr, rhs_ptr, k, plist, wt, wty);
                }
            }
            for &r in &ws.active_rows[ws.active_unphased_end..] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                if y <= 0.0 || mu_r >= y {
                    continue;
                }
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let a_r = problem.row_scale(s, r);
                let wta = wt * a_r;
                let wta2 = wta * a_r;
                let wty = wta * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_local(gram_ptr, rhs_ptr, k, plist, wta2, wty);
                }
            }
            if k > 16 && ws.nz_offsets.len() > k {
                for pi in 0..k {
                    let row_base = pi * k;
                    let c0 = ws.nz_offsets[pi];
                    let c1 = ws.nz_offsets[pi + 1];
                    for &pj in &ws.nz_cols[c0..c1] {
                        if pj > pi {
                            ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                        }
                    }
                }
            } else {
                for pi in 0..k {
                    let row_base = pi * k;
                    for pj in (pi + 1)..k {
                        ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                    }
                }
            }

            for i in 0..k {
                let w_self = prev_s[i];
                let any_aff = problem.aff_neighbors[s].iter().any(|&(sp, _, nf_ratio)| {
                    w_self.max(ws.cand_w_prev_flat[sp * k + i] * nf_ratio) > 1e-4
                });
                if !any_aff {
                    continue;
                }
                let rs = ws.row_offsets[i];
                let mid = ws.path_unphased_offsets[i];
                let re = ws.row_offsets[i + 1];
                let mut omega_i = 0.0f64;
                for &r in &ws.flat_rows[rs..mid] {
                    omega_i += problem.weights_omega[r];
                }
                for &r in &ws.flat_rows[mid..re] {
                    let a_r = problem.row_scale(s, r);
                    omega_i += problem.weights_omega[r] * a_r * a_r;
                }
                let omega_eff = omega_i.clamp(1.0, 20.0);
                for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                    let w_target = ws.cand_w_prev_flat[sp * k + i] * nf_ratio;
                    let w_ref = 0.5 * (w_self + w_target);
                    if w_self.max(w_target) <= 1e-4 {
                        continue;
                    }
                    let m_bar = w_ref.max(mu_bg).max(0.5);
                    let v_prior = m_bar + alpha * m_bar * m_bar;
                    // Scale-invariant quadratic coupling: lambda_aff * max(0, r - 0.85) * (w_{k,s} - w_{k,s'})^2
                    let lam = (2.5 * omega_eff * c_ss) / v_prior.max(1.0);
                    ws.gram[i * k + i] += lam;
                    ws.rhs[i] += lam * w_target;
                }
            }

            run_gram_cd(
                &ws.gram,
                &ws.rhs,
                k,
                &mut ws.w_s,
                &mut ws.grad_cd,
                &ws.nz_offsets,
                &ws.nz_cols,
            );

            let dst = &mut ws.cand_w_flat[s * k..(s + 1) * k];
            for i in 0..k {
                dst[i] = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
            }
        }
    }
}

pub fn solve_irls_nnls_indexed_iters(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    k: usize,
    w_init: Option<&[Vec<f64>]>,
    max_irls_iters: usize,
) -> Vec<Vec<f64>> {
    let n = problem.n_samples;
    if k == 0 || n == 0 || problem.num_rows == 0 {
        return vec![vec![0.0; n]; k];
    }
    ws.cand_w_flat.resize(n * k, 0.0);
    ws.cand_w_flat[..n * k].fill(0.0);
    if let Some(prev) = w_init {
        for (i, row) in prev.iter().enumerate().take(k) {
            for (s, &val) in row.iter().enumerate().take(n) {
                ws.cand_w_flat[s * k + i] = val.max(0.0);
            }
        }
    }
    let prev_len = w_init.map(|p| p.len()).unwrap_or(0);
    solve_irls_nnls_indexed_iters_flat_ws(ws, problem, k, prev_len, max_irls_iters);

    let mut w = vec![vec![0.0f64; n]; k];
    for s in 0..n {
        let src = &ws.cand_w_flat[s * k..(s + 1) * k];
        for i in 0..k {
            w[i][s] = src[i];
        }
    }
    w
}

/// Scalar reference implementation of IRLS-NNLS (retained for parity verification tests).
#[cfg(test)]
pub fn solve_irls_nnls_scalar_ref(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w_init: Option<&[Vec<f64>]>,
) -> Vec<Vec<f64>> {
    let k = paths.len();
    let n = problem.n_samples;
    if k == 0 || n == 0 || problem.num_rows == 0 {
        return vec![vec![0.0; n]; k];
    }

    let path_rows: Vec<Vec<usize>> = paths.iter().map(|p| problem.path_rows(graph, p)).collect();

    let mut w = vec![vec![0.0f64; n]; k];
    if let Some(prev) = w_init {
        for (i, row) in prev.iter().enumerate().take(k) {
            for s in 0..n.min(row.len()) {
                w[i][s] = row[s].max(0.0);
            }
        }
    }

    let mut mu = vec![0.0f64; problem.num_rows];
    let mut irls_wt = vec![0.0f64; problem.num_rows];

    for s in 0..n {
        let alpha = problem.alphas[s];
        let mu_bg = problem.mu_bgs[s];
        let target = &problem.targets[s];

        mu.fill(0.0);
        for i in 0..k {
            if w_init.map(|p| i < p.len()).unwrap_or(false) {
                let wi = w[i][s];
                if wi > 0.0 {
                    for &r in &path_rows[i] {
                        mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
        }
        for i in 0..k {
            if w[i][s] == 0.0 && w_init.map(|p| i >= p.len()).unwrap_or(true) {
                let mut min_res = f64::INFINITY;
                for &r in &path_rows[i] {
                    let a_r = problem.row_scale(s, r);
                    if a_r > 1e-6 {
                        let res = ((target[r] as f64) - mu[r]).max(0.0) / a_r;
                        min_res = min_res.min(res);
                    }
                }
                if min_res.is_finite() && min_res > 0.0 {
                    w[i][s] = min_res;
                    for &r in &path_rows[i] {
                        mu[r] += min_res * problem.row_scale(s, r);
                    }
                }
            }
        }

        for _irls_iter in 0..3 {
            for r in 0..problem.num_rows {
                let y = target[r] as f64;
                if r >= problem.phased_row_start && (y <= 0.0 || mu[r] >= y) {
                    irls_wt[r] = 0.0;
                    continue;
                }
                let m_tilde = mu[r].max(mu_bg).max(0.25);
                let var = m_tilde + alpha * m_tilde * m_tilde;
                irls_wt[r] = problem.weights_omega[r] / var.max(1e-6);
            }

            for _sweep in 0..80 {
                let mut max_delta = 0.0f64;
                for i in 0..k {
                    let old_w = w[i][s];
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for &r in &path_rows[i] {
                        let wt = irls_wt[r];
                        let a_r = problem.row_scale(s, r);
                        let resid_excl_i = (target[r] as f64) - (mu[r] - a_r * old_w);
                        num += wt * a_r * resid_excl_i;
                        den += wt * a_r * a_r;
                    }
                    let new_w = if den > 1e-12 {
                        (num / den).max(0.0)
                    } else {
                        0.0
                    };
                    let delta = new_w - old_w;
                    if delta.abs() > 1e-9 {
                        w[i][s] = new_w;
                        for &r in &path_rows[i] {
                            mu[r] = (mu[r] + problem.row_scale(s, r) * delta).max(0.0);
                        }
                        max_delta = max_delta.max(delta.abs());
                    }
                }
                if max_delta < 1e-4 {
                    break;
                }
            }
        }

        for w_row in w.iter_mut().take(k) {
            if w_row[s] < 1e-5 {
                w_row[s] = 0.0;
            }
        }
    }

    w
}

/// Evaluates `(total_J, nb_deviance_only)` for the exact MDL + NB + boundary objective `\mathcal{J}(P, W)`.
pub fn evaluate_objective_parts(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) -> (f64, f64) {
    let mut ws = IrlsWorkspace::new();
    evaluate_objective_parts_ws(&mut ws, problem, graph, paths, w)
}

/// Workspace-reusing exact `(total_J, nb_deviance_only)` evaluator (uses precomputed `nll_sat`).
pub fn evaluate_objective_parts_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) -> (f64, f64) {
    ws.index_paths(problem, graph, paths);
    evaluate_objective_parts_indexed(ws, problem, paths, w)
}

/// Evaluates per-sample NB deviance into `ws.sample_nb` and returns `(total_J, nb_deviance_only)`
/// using an already-indexed `IrlsWorkspace`.
pub fn evaluate_objective_parts_indexed(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) -> (f64, f64) {
    let k = paths.len();
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    ws.mu.resize(num_rows, 0.0);
    ws.sample_nb.resize(n, 0.0);

    let mut total_nb = 0.0f64;

    for s in 0..n {
        ws.mu.fill(0.0);
        for i in 0..k {
            let wi = w[i][s];
            if wi > 0.0 {
                let rs = ws.row_offsets[i];
                let mid = ws.path_unphased_offsets[i];
                let re = ws.row_offsets[i + 1];
                for &r in &ws.flat_rows[rs..mid] {
                    ws.mu[r] += wi;
                }
                for &r in &ws.flat_rows[mid..re] {
                    ws.mu[r] += wi * problem.row_scale(s, r);
                }
            }
        }

        let sample_nb = evaluate_sample_nb_from_mu(&ws.mu, problem, s);
        ws.sample_nb[s] = sample_nb;
        total_nb += sample_nb;
    }

    let bic_per_active = 0.15 * problem.m_eff.ln();
    let mut total_pen = 0.0f64;
    for i in 0..k {
        let n_active = w[i].iter().filter(|&&v| v > 1e-3).count() as f64;
        let eff_active = n_active.sqrt();
        total_pen += paths[i].pen_end + 0.35 * paths[i].struct_mdl + eff_active * bic_per_active;
    }

    (total_nb + total_pen, total_nb)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn evaluate_row_nb_from_mu(
    mu_r: f64,
    y: f64,
    r: usize,
    phased_row_start: usize,
    alpha: f64,
    inv_alpha: f64,
    mu_floor: f64,
    ln1p0: f64,
    ln_ratio0: f64,
    sat_r: f64,
    omega_r: f64,
) -> f64 {
    if y <= 0.0 && mu_r <= 0.0 {
        return 0.0;
    }
    if r >= phased_row_start && (y <= 0.0 || mu_r >= y) {
        return 0.0;
    }
    let nll_mu = if mu_r <= mu_floor {
        inv_alpha * ln1p0 - if y > 0.0 { y * ln_ratio0 } else { 0.0 }
    } else {
        let am = alpha * mu_r;
        let one_p_am = 1.0 + am;
        let term1 = if y > 0.0 {
            y * (am / one_p_am).ln()
        } else {
            0.0
        };
        inv_alpha * one_p_am.ln() - term1
    };
    omega_r * (nll_mu - sat_r).max(0.0)
}

#[inline]
fn evaluate_sample_nb_from_mu(mu: &[f64], problem: &FlowProblem, s: usize) -> f64 {
    let num_rows = problem.num_rows;
    let alpha = problem.alphas[s].clamp(1e-4, 100.0);
    let inv_alpha = problem.inv_alphas[s];
    let mu_floor = problem.mu_floors[s];
    let ln1p0 = problem.mu_floor_ln1p[s];
    let ln_ratio0 = problem.mu_floor_ln_ratio[s];
    let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
    let sat_s = &problem.nll_sat[s];

    let mut nb_s = 0.0f64;
    let unphased_limit = problem.phased_row_start.min(num_rows);
    for r in 0..unphased_limit {
        let y = target[r];
        let m = mu[r];
        if y <= 0.0 && m <= 0.0 {
            continue;
        }
        let nll_mu = if m <= mu_floor {
            inv_alpha * ln1p0 - if y > 0.0 { y * ln_ratio0 } else { 0.0 }
        } else {
            let am = alpha * m;
            let one_p_am = 1.0 + am;
            let term1 = if y > 0.0 {
                y * (am / one_p_am).ln()
            } else {
                0.0
            };
            inv_alpha * one_p_am.ln() - term1
        };
        nb_s += problem.weights_omega[r] * (nll_mu - sat_s[r]).max(0.0);
    }
    for r in unphased_limit..num_rows {
        let y = target[r];
        let m = mu[r];
        if y <= 0.0 || m >= y {
            continue;
        }
        let nll_mu = if m <= mu_floor {
            inv_alpha * ln1p0 - y * ln_ratio0
        } else {
            let am = alpha * m;
            let one_p_am = 1.0 + am;
            inv_alpha * one_p_am.ln() - y * (am / one_p_am).ln()
        };
        nb_s += problem.weights_omega[r] * (nll_mu - sat_s[r]).max(0.0);
    }
    nb_s
}

/// Fast Leave-One-Out IRLS-NNLS + objective evaluator for `prune`: when `!problem.has_affinity_prior`,
/// samples `s` where `removed_w[s] == 0.0` reuse `sample_nb_cur[s]` and `sub_w_init[*][s]` directly.
pub fn evaluate_loo_subproblem_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    sub_paths: &[FlowPath],
    sub_w_init: &[Vec<f64>],
    removed_w: &[f64],
    sample_nb_cur: &[f64],
) -> f64 {
    if sub_paths.is_empty() {
        return evaluate_objective_parts_ws(ws, problem, graph, &[], &[]).0;
    }
    if problem.has_affinity_prior || sample_nb_cur.len() != problem.n_samples {
        let sw = solve_irls_nnls_ws(ws, problem, graph, sub_paths, Some(sub_w_init));
        return evaluate_objective_parts_indexed(ws, problem, sub_paths, &sw).0;
    }

    let k = sub_paths.len();
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    ws.index_paths(problem, graph, sub_paths);
    ws.mu.resize(num_rows, 0.0);
    ws.irls_wt.resize(num_rows, 0.0);
    ws.gram.resize(k * k, 0.0);
    ws.gram.fill(0.0);
    ws.rhs.resize(k, 0.0);
    ws.w_s.resize(k, 0.0);

    let mut total_nb = 0.0f64;
    let mut w_s_init_buf = vec![0.0f64; k];
    let mut active_cnt = vec![0usize; k];

    for s in 0..n {
        if removed_w.get(s).copied().unwrap_or(0.0) <= 0.0 {
            total_nb += sample_nb_cur[s];
            for i in 0..k {
                if sub_w_init[i][s] > 1e-3 {
                    active_cnt[i] += 1;
                }
            }
        } else {
            for i in 0..k {
                w_s_init_buf[i] = sub_w_init[i][s].max(0.0);
            }
            solve_sample_irls_indexed(ws, problem, k, s, k, &w_s_init_buf);
            ws.mu.fill(0.0);
            for i in 0..k {
                let wi = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
                if wi > 1e-3 {
                    active_cnt[i] += 1;
                }
                if wi > 0.0 {
                    let rs = ws.row_offsets[i];
                    let re = ws.row_offsets[i + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            total_nb += evaluate_sample_nb_from_mu(&ws.mu, problem, s);
        }
    }

    let bic_per_active = 0.15 * problem.m_eff.ln();
    let mut total_pen = 0.0f64;
    for i in 0..k {
        let eff_active = (active_cnt[i] as f64).sqrt();
        total_pen +=
            sub_paths[i].pen_end + 0.35 * sub_paths[i].struct_mdl + eff_active * bic_per_active;
    }
    total_nb + total_pen
}

fn solve_sample_irls_loo_base_gram_iters_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    k: usize,
    s: usize,
    w: &[Vec<f64>],
    rm_idx: usize,
    max_irls_iters: usize,
) {
    let num_rows = problem.num_rows;
    let alpha = problem.alphas[s];
    let mu_bg = problem.mu_bgs[s];
    let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

    for i in 0..k {
        ws.w_s[i] = if i == rm_idx { 0.0 } else { w[i][s].max(0.0) };
    }
    ws.mu[..num_rows].copy_from_slice(&ws.mu_base[s * num_rows..(s + 1) * num_rows]);
    let w_rm = w[rm_idx][s].max(0.0);
    let rm_rs = ws.row_offsets[rm_idx];
    let rm_mid = ws.path_unphased_offsets[rm_idx];
    let rm_re = ws.row_offsets[rm_idx + 1];
    if w_rm > 0.0 {
        for &r in &ws.flat_rows[rm_rs..rm_mid] {
            ws.mu[r] = (ws.mu[r] - w_rm).max(0.0);
        }
        for &r in &ws.flat_rows[rm_mid..rm_re] {
            ws.mu[r] = (ws.mu[r] - w_rm * problem.row_scale(s, r)).max(0.0);
        }
    }

    let mu0 = mu_bg.max(0.25);
    let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
    for irls_iter in 0..max_irls_iters {
        let mut did_inc_gram = false;
        if irls_iter == 0 {
            did_inc_gram = true;
            let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
            let br = &ws.base_rhs[s * k..(s + 1) * k];
            ws.rhs[..k].copy_from_slice(br);
            ws.rhs[rm_idx] = 0.0;
            if k > 16 && ws.nz_offsets.len() > k {
                for pi in 0..k {
                    let dst_row = &mut ws.gram[pi * k..(pi + 1) * k];
                    let c0 = ws.nz_offsets[pi];
                    let c1 = ws.nz_offsets[pi + 1];
                    if pi == rm_idx {
                        dst_row[pi] = 0.0;
                        for &pj in &ws.nz_cols[c0..c1] {
                            dst_row[pj] = 0.0;
                        }
                    } else {
                        let src_row = &bg[pi * k..(pi + 1) * k];
                        dst_row[pi] = src_row[pi];
                        for &pj in &ws.nz_cols[c0..c1] {
                            dst_row[pj] = if pj == rm_idx { 0.0 } else { src_row[pj] };
                        }
                    }
                }
            } else {
                ws.gram[..k * k].copy_from_slice(bg);
                ws.gram[rm_idx * k..(rm_idx + 1) * k].fill(0.0);
                for pi in 0..k {
                    ws.gram[pi * k + rm_idx] = 0.0;
                }
            }
            if w_rm > 0.0 {
                let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                for &r in &ws.flat_rows[rm_rs..rm_re] {
                    let y = target[r];
                    let mu_r = ws.mu[r];
                    let (wta2, wty) = if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                        (0.0, 0.0)
                    } else {
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let a_r = problem.row_scale(s, r);
                        let wta = wt * a_r;
                        (wta * a_r, wta * y)
                    };
                    let d_wta2 = wta2 - bw2[r];
                    let d_wty = wty - bwy[r];
                    if d_wta2 != 0.0 || d_wty != 0.0 {
                        let ps = ws.row_path_offsets[r];
                        let pe = ws.row_path_offsets[r + 1];
                        let plist = &ws.row_paths_flat[ps..pe];
                        for (a_idx, &pi) in plist.iter().enumerate() {
                            if pi == rm_idx {
                                continue;
                            }
                            ws.rhs[pi] += d_wty;
                            ws.gram[pi * k + pi] += d_wta2;
                            for &pj in &plist[a_idx + 1..] {
                                if pj == rm_idx {
                                    continue;
                                }
                                ws.gram[pi * k + pj] += d_wta2;
                                ws.gram[pj * k + pi] += d_wta2;
                            }
                        }
                    }
                }
            }
        } else {
            ws.comp_row_seen.resize(num_rows, 0);
            ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
            if ws.comp_row_stamp == 0 {
                ws.comp_row_seen.fill(0);
                ws.comp_row_stamp = 1;
            }
            let cr_stamp = ws.comp_row_stamp;
            ws.temp_rows.clear();
            let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
            if w_rm > 0.0 {
                for &r in &ws.flat_rows[rm_rs..rm_re] {
                    if ws.comp_row_seen[r] != cr_stamp {
                        ws.comp_row_seen[r] = cr_stamp;
                        ws.temp_rows.push(r);
                        ws.mu[r] = mu_base_s[r];
                    }
                    ws.mu[r] -= w_rm * problem.row_scale(s, r);
                }
            }
            let mut changed_cnt = 0usize;
            for i in 0..k {
                if i == rm_idx {
                    continue;
                }
                let dw = ws.w_s[i] - w[i][s].max(0.0);
                if dw.abs() > 0.0 {
                    changed_cnt += 1;
                    if changed_cnt > 8 {
                        break;
                    }
                    let rs = ws.row_offsets[i];
                    let re = ws.row_offsets[i + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        if ws.comp_row_seen[r] != cr_stamp {
                            ws.comp_row_seen[r] = cr_stamp;
                            ws.temp_rows.push(r);
                            ws.mu[r] = mu_base_s[r];
                        }
                        ws.mu[r] += dw * problem.row_scale(s, r);
                    }
                }
            }
            if changed_cnt <= 8 && ws.temp_rows.len() * 2 <= ws.active_rows.len() {
                did_inc_gram = true;
                let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
                let br = &ws.base_rhs[s * k..(s + 1) * k];
                ws.rhs[..k].copy_from_slice(br);
                ws.rhs[rm_idx] = 0.0;
                if k > 16 && ws.nz_offsets.len() > k {
                    for pi in 0..k {
                        let dst_row = &mut ws.gram[pi * k..(pi + 1) * k];
                        let c0 = ws.nz_offsets[pi];
                        let c1 = ws.nz_offsets[pi + 1];
                        if pi == rm_idx {
                            dst_row[pi] = 0.0;
                            for &pj in &ws.nz_cols[c0..c1] {
                                dst_row[pj] = 0.0;
                            }
                        } else {
                            let src_row = &bg[pi * k..(pi + 1) * k];
                            dst_row[pi] = src_row[pi];
                            for &pj in &ws.nz_cols[c0..c1] {
                                dst_row[pj] = if pj == rm_idx { 0.0 } else { src_row[pj] };
                            }
                        }
                    }
                } else {
                    ws.gram[..k * k].copy_from_slice(bg);
                    ws.gram[rm_idx * k..(rm_idx + 1) * k].fill(0.0);
                    for pi in 0..k {
                        ws.gram[pi * k + rm_idx] = 0.0;
                    }
                }
                let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                for &r in &ws.temp_rows {
                    let y = target[r];
                    let mu_r = ws.mu[r].max(0.0);
                    let (wta2, wty) = if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                        (0.0, 0.0)
                    } else {
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let a_r = problem.row_scale(s, r);
                        let wta = wt * a_r;
                        (wta * a_r, wta * y)
                    };
                    let d_wta2 = wta2 - bw2[r];
                    let d_wty = wty - bwy[r];
                    if d_wta2 != 0.0 || d_wty != 0.0 {
                        let ps = ws.row_path_offsets[r];
                        let pe = ws.row_path_offsets[r + 1];
                        let plist = &ws.row_paths_flat[ps..pe];
                        for (a_idx, &pi) in plist.iter().enumerate() {
                            if pi == rm_idx {
                                continue;
                            }
                            ws.rhs[pi] += d_wty;
                            ws.gram[pi * k + pi] += d_wta2;
                            for &pj in &plist[a_idx + 1..] {
                                if pj == rm_idx {
                                    continue;
                                }
                                ws.gram[pi * k + pj] += d_wta2;
                                ws.gram[pj * k + pi] += d_wta2;
                            }
                        }
                    }
                }
            }
        }
        if !did_inc_gram {
            for &r in &ws.active_rows {
                ws.mu[r] = 0.0;
            }
            for i in 0..k {
                if i == rm_idx {
                    continue;
                }
                let wi = ws.w_s[i];
                if wi > 0.0 {
                    let rs = ws.row_offsets[i];
                    let mid = ws.path_unphased_offsets[i];
                    let re = ws.row_offsets[i + 1];
                    for &r in &ws.flat_rows[rs..mid] {
                        ws.mu[r] += wi;
                    }
                    for &r in &ws.flat_rows[mid..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            zero_gram_rhs(&mut ws.gram, &mut ws.rhs, k, &ws.nz_offsets, &ws.nz_cols);
            assert!(ws.gram.len() >= k * k && ws.rhs.len() >= k);
            let gram_ptr = ws.gram.as_mut_ptr();
            let rhs_ptr = ws.rhs.as_mut_ptr();
            for &r in &ws.active_rows[..ws.active_unphased_end] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let wty = wt * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_masked(gram_ptr, rhs_ptr, k, plist, rm_idx, wt, wty);
                }
            }
            for &r in &ws.active_rows[ws.active_unphased_end..] {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                let y = target[r];
                let mu_r = ws.mu[r];
                if y <= 0.0 || mu_r >= y {
                    continue;
                }
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let a_r = problem.row_scale(s, r);
                let wta = wt * a_r;
                let wta2 = wta * a_r;
                let wty = wta * y;
                // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                unsafe {
                    gram_add_upper_masked(gram_ptr, rhs_ptr, k, plist, rm_idx, wta2, wty);
                }
            }
            if k > 16 && ws.nz_offsets.len() > k {
                for pi in 0..k {
                    if pi == rm_idx {
                        continue;
                    }
                    let row_base = pi * k;
                    let c0 = ws.nz_offsets[pi];
                    let c1 = ws.nz_offsets[pi + 1];
                    for &pj in &ws.nz_cols[c0..c1] {
                        if pj > pi && pj != rm_idx {
                            ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                        }
                    }
                }
            } else {
                for pi in 0..k {
                    if pi == rm_idx {
                        continue;
                    }
                    let row_base = pi * k;
                    for pj in (pi + 1)..k {
                        if pj != rm_idx {
                            ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                        }
                    }
                }
            }
        }

        let outer_change = run_gram_cd(
            &ws.gram,
            &ws.rhs,
            k,
            &mut ws.w_s,
            &mut ws.grad_cd,
            &ws.nz_offsets,
            &ws.nz_cols,
        );
        ws.w_s[rm_idx] = 0.0;
        let conv_tol = if max_irls_iters <= 2 { 1e-4 } else { 1e-7 };
        if irls_iter + 1 < max_irls_iters && outer_change <= conv_tol {
            break;
        }
    }
}

/// Zero-reindex Leave-One-Out evaluator for `prune`: expects `ws` to ALREADY have `paths`
/// indexed (`ws.index_paths(problem, graph, paths)`), masks `rm_idx` directly during IRLS,
/// and skips any sample `s` where `w[rm_idx][s] == 0.0`.
pub fn evaluate_loo_masked_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    rm_idx: usize,
    sample_nb_cur: &[f64],
) -> f64 {
    evaluate_loo_masked_iters_ws(ws, problem, graph, paths, w, rm_idx, sample_nb_cur, 3)
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_loo_masked_iters_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    rm_idx: usize,
    sample_nb_cur: &[f64],
    max_irls_iters: usize,
) -> f64 {
    let k = paths.len();
    if k <= 1 {
        return evaluate_objective_parts_ws(ws, problem, graph, &[], &[]).0;
    }
    if sample_nb_cur.len() != problem.n_samples {
        let mut sub_paths = Vec::with_capacity(k - 1);
        let mut sub_w_init = Vec::with_capacity(k - 1);
        for (idx, p) in paths.iter().enumerate() {
            if idx != rm_idx {
                sub_paths.push(p.clone());
                sub_w_init.push(w[idx].clone());
            }
        }
        let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_paths, Some(&sub_w_init));
        let j = evaluate_objective_parts_indexed(ws, problem, &sub_paths, &sw).0;
        // Restore ws indexing to full `paths` for subsequent masked LOO queries!
        ws.index_paths(problem, graph, paths);
        return j;
    }

    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    let use_base_gram = ws.loo_base_ready && ws.base_gram_k == k && k > 0;
    ws.mu.resize(num_rows, 0.0);
    ws.irls_wt.resize(num_rows, 0.0);
    ws.gram.resize(k * k, 0.0);
    ws.gram.fill(0.0);
    ws.rhs.resize(k, 0.0);
    ws.w_s.resize(k, 0.0);
    ws.loo_w_init.resize(k, 0.0);
    ws.loo_active_cnt.resize(k, 0);
    ws.loo_active_cnt.fill(0);

    let mut total_nb = 0.0f64;

    if !problem.has_affinity_prior {
        for s in 0..n {
            if w[rm_idx].get(s).copied().unwrap_or(0.0) <= 0.0 {
                total_nb += sample_nb_cur[s];
                for i in 0..k {
                    if i != rm_idx && w[i][s] > 1e-3 {
                        ws.loo_active_cnt[i] += 1;
                    }
                }
            } else {
                if use_base_gram {
                    solve_sample_irls_loo_base_gram_iters_ws(
                        ws,
                        problem,
                        k,
                        s,
                        w,
                        rm_idx,
                        max_irls_iters,
                    );
                } else {
                    for i in 0..k {
                        ws.loo_w_init[i] = if i == rm_idx { 0.0 } else { w[i][s].max(0.0) };
                    }
                    let w_ptr = ws.loo_w_init.as_ptr();
                    let w_init_slice = unsafe { std::slice::from_raw_parts(w_ptr, k) };
                    solve_sample_irls_indexed_masked_iters(
                        ws,
                        problem,
                        k,
                        s,
                        k,
                        w_init_slice,
                        rm_idx,
                        max_irls_iters,
                    );
                }
                let mut used_fast_nb = false;
                if use_base_gram && ws.mu_base.len() >= n * num_rows {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let w_rm_s = w[rm_idx][s].max(0.0);
                    if w_rm_s > 0.0 {
                        let rs = ws.row_offsets[rm_idx];
                        let re = ws.row_offsets[rm_idx + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                        }
                    }
                    for i in 0..k {
                        if i == rm_idx {
                            continue;
                        }
                        let wi = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
                        if wi > 1e-3 {
                            ws.loo_active_cnt[i] += 1;
                        }
                        let dw = wi - w[i][s].max(0.0);
                        if dw.abs() > 0.0 {
                            let rs = ws.row_offsets[i];
                            let re = ws.row_offsets[i + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if ws.temp_rows.len() * 2 <= num_rows && ws.base_row_nb.len() >= n * num_rows {
                        used_fast_nb = true;
                        let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
                        let inv_alpha = problem.inv_alphas[s];
                        let mu_floor = problem.mu_floors[s];
                        let ln1p0 = problem.mu_floor_ln1p[s];
                        let ln_ratio0 = problem.mu_floor_ln_ratio[s];
                        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
                        let sat_s = &problem.nll_sat[s];
                        let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                        let mut nb_delta = 0.0f64;
                        for &r in &ws.temp_rows {
                            let mu_b = mu_base_s[r];
                            let mu_a = ws.mu[r].max(0.0);
                            if (mu_a - mu_b).abs() > 0.0 {
                                let nb_b = br_nb[r];
                                let nb_a = evaluate_row_nb_from_mu(
                                    mu_a,
                                    target[r],
                                    r,
                                    problem.phased_row_start,
                                    alpha_eval,
                                    inv_alpha,
                                    mu_floor,
                                    ln1p0,
                                    ln_ratio0,
                                    sat_s[r],
                                    problem.weights_omega[r],
                                );
                                nb_delta += nb_a - nb_b;
                            }
                        }
                        total_nb += (sample_nb_cur[s] + nb_delta).max(0.0);
                    }
                }
                if !used_fast_nb {
                    if !(use_base_gram && ws.mu_base.len() >= n * num_rows) {
                        for i in 0..k {
                            if i == rm_idx {
                                continue;
                            }
                            let wi = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
                            if wi > 1e-3 {
                                ws.loo_active_cnt[i] += 1;
                            }
                        }
                    }
                    ws.mu.fill(0.0);
                    for i in 0..k {
                        if i == rm_idx {
                            continue;
                        }
                        let wi = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
                        if wi > 0.0 {
                            let rs = ws.row_offsets[i];
                            let mid = ws.path_unphased_offsets[i];
                            let re = ws.row_offsets[i + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    total_nb += evaluate_sample_nb_from_mu(&ws.mu, problem, s);
                }
            }
        }
    } else {
        ws.cand_w_flat.resize(n * k, 0.0);
        for s in 0..n {
            if w[rm_idx].get(s).copied().unwrap_or(0.0) <= 0.0 {
                let dst = &mut ws.cand_w_flat[s * k..(s + 1) * k];
                for i in 0..k {
                    dst[i] = if i == rm_idx { 0.0 } else { w[i][s].max(0.0) };
                }
            } else {
                if use_base_gram {
                    solve_sample_irls_loo_base_gram_iters_ws(
                        ws,
                        problem,
                        k,
                        s,
                        w,
                        rm_idx,
                        max_irls_iters,
                    );
                } else {
                    for i in 0..k {
                        ws.loo_w_init[i] = if i == rm_idx { 0.0 } else { w[i][s].max(0.0) };
                    }
                    let w_ptr = ws.loo_w_init.as_ptr();
                    let w_init_slice = unsafe { std::slice::from_raw_parts(w_ptr, k) };
                    solve_sample_irls_indexed_masked_iters(
                        ws,
                        problem,
                        k,
                        s,
                        k,
                        w_init_slice,
                        rm_idx,
                        max_irls_iters,
                    );
                }
                let dst = &mut ws.cand_w_flat[s * k..(s + 1) * k];
                for i in 0..k {
                    dst[i] = if i == rm_idx || ws.w_s[i] < 1e-5 {
                        0.0
                    } else {
                        ws.w_s[i]
                    };
                }
            }
        }

        ws.cand_w_prev_flat.resize(n * k, 0.0);
        ws.cand_w_prev_flat.copy_from_slice(&ws.cand_w_flat);

        for s in 0..n {
            let rm_s = w[rm_idx].get(s).copied().unwrap_or(0.0) > 0.0;
            let rm_nbr = !rm_s
                && problem.aff_neighbors[s].iter().any(|&(sp, _, _)| {
                    (0..k).any(|i| {
                        i != rm_idx
                            && (ws.cand_w_prev_flat[sp * k + i] - w[i][sp].max(0.0)).abs() > 0.0
                    })
                });
            if !rm_s && !rm_nbr {
                total_nb += sample_nb_cur[s];
                for i in 0..k {
                    if i != rm_idx && w[i][s] > 1e-3 {
                        ws.loo_active_cnt[i] += 1;
                    }
                }
                continue;
            }
            if !problem.aff_neighbors[s].is_empty() {
                let alpha = problem.alphas[s];
                let mu_bg = problem.mu_bgs[s];
                let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

                let mut use_inc_gram = false;
                if rm_s && use_base_gram {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let w_rm_s = w[rm_idx][s].max(0.0);
                    if w_rm_s > 0.0 {
                        let rs = ws.row_offsets[rm_idx];
                        let re = ws.row_offsets[rm_idx + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                        }
                    }
                    let mut changed_cnt = 0usize;
                    for i in 0..k {
                        if i == rm_idx {
                            continue;
                        }
                        let dw = ws.cand_w_prev_flat[s * k + i] - w[i][s].max(0.0);
                        if dw.abs() > 0.0 {
                            changed_cnt += 1;
                            if changed_cnt > 8 {
                                break;
                            }
                            let rs = ws.row_offsets[i];
                            let re = ws.row_offsets[i + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if changed_cnt <= 8 && ws.temp_rows.len() * 2 <= ws.active_rows.len() {
                        use_inc_gram = true;
                    }
                }

                if (!rm_s || use_inc_gram) && use_base_gram {
                    for i in 0..k {
                        ws.w_s[i] = if i == rm_idx {
                            0.0
                        } else {
                            ws.cand_w_prev_flat[s * k + i]
                        };
                    }
                    let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
                    let br = &ws.base_rhs[s * k..(s + 1) * k];
                    ws.rhs[..k].copy_from_slice(br);
                    ws.rhs[rm_idx] = 0.0;
                    if k > 16 && ws.nz_offsets.len() > k {
                        for pi in 0..k {
                            let dst_row = &mut ws.gram[pi * k..(pi + 1) * k];
                            let c0 = ws.nz_offsets[pi];
                            let c1 = ws.nz_offsets[pi + 1];
                            if pi == rm_idx {
                                dst_row[pi] = 0.0;
                                for &pj in &ws.nz_cols[c0..c1] {
                                    dst_row[pj] = 0.0;
                                }
                            } else {
                                let src_row = &bg[pi * k..(pi + 1) * k];
                                dst_row[pi] = src_row[pi];
                                for &pj in &ws.nz_cols[c0..c1] {
                                    dst_row[pj] = if pj == rm_idx { 0.0 } else { src_row[pj] };
                                }
                            }
                        }
                    } else {
                        ws.gram[..k * k].copy_from_slice(bg);
                        ws.gram[rm_idx * k..(rm_idx + 1) * k].fill(0.0);
                        for pi in 0..k {
                            ws.gram[pi * k + rm_idx] = 0.0;
                        }
                    }
                    if use_inc_gram {
                        let mu0 = mu_bg.max(0.25);
                        let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
                        let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                        let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.temp_rows {
                            let y = target[r];
                            let mu_r = ws.mu[r].max(0.0);
                            let (wta2, wty) =
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    (0.0, 0.0)
                                } else {
                                    let wt = if mu_r <= mu0 {
                                        problem.weights_omega[r] * inv_var0
                                    } else {
                                        problem.weights_omega[r]
                                            / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                    };
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                let ps = ws.row_path_offsets[r];
                                let pe = ws.row_path_offsets[r + 1];
                                let plist = &ws.row_paths_flat[ps..pe];
                                for (a_idx, &pi) in plist.iter().enumerate() {
                                    if pi == rm_idx {
                                        continue;
                                    }
                                    ws.rhs[pi] += d_wty;
                                    ws.gram[pi * k + pi] += d_wta2;
                                    for &pj in &plist[a_idx + 1..] {
                                        if pj == rm_idx {
                                            continue;
                                        }
                                        ws.gram[pi * k + pj] += d_wta2;
                                        ws.gram[pj * k + pi] += d_wta2;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    ws.mu.fill(0.0);
                    for i in 0..k {
                        if i == rm_idx {
                            ws.w_s[i] = 0.0;
                            continue;
                        }
                        let wi = ws.cand_w_prev_flat[s * k + i];
                        ws.w_s[i] = wi;
                        if wi > 0.0 {
                            let rs = ws.row_offsets[i];
                            let mid = ws.path_unphased_offsets[i];
                            let re = ws.row_offsets[i + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }

                    let mu0 = mu_bg.max(0.25);
                    let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
                    zero_gram_rhs(&mut ws.gram, &mut ws.rhs, k, &ws.nz_offsets, &ws.nz_cols);
                    assert!(ws.gram.len() >= k * k && ws.rhs.len() >= k);
                    let gram_ptr = ws.gram.as_mut_ptr();
                    let rhs_ptr = ws.rhs.as_mut_ptr();
                    for &r in &ws.active_rows {
                        let p_s = ws.row_path_offsets[r];
                        let p_e = ws.row_path_offsets[r + 1];
                        let plist = &ws.row_paths_flat[p_s..p_e];
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                            continue;
                        }
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let (wta2, wty) = if r < problem.phased_row_start {
                            (wt, wt * y)
                        } else {
                            let a_r = problem.row_scale(s, r);
                            let wta = wt * a_r;
                            (wta * a_r, wta * y)
                        };
                        // SAFETY: `ws.gram.len() >= k * k`, `ws.rhs.len() >= k`, and `plist` entries are `< k`.
                        unsafe {
                            gram_add_upper_masked(gram_ptr, rhs_ptr, k, plist, rm_idx, wta2, wty);
                        }
                    }
                    if k > 16 && ws.nz_offsets.len() > k {
                        for pi in 0..k {
                            if pi == rm_idx {
                                continue;
                            }
                            let row_base = pi * k;
                            let c0 = ws.nz_offsets[pi];
                            let c1 = ws.nz_offsets[pi + 1];
                            for &pj in &ws.nz_cols[c0..c1] {
                                if pj > pi && pj != rm_idx {
                                    ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                                }
                            }
                        }
                    } else {
                        for pi in 0..k {
                            if pi == rm_idx {
                                continue;
                            }
                            let row_base = pi * k;
                            for pj in (pi + 1)..k {
                                if pj != rm_idx {
                                    ws.gram[pj * k + pi] = ws.gram[row_base + pj];
                                }
                            }
                        }
                    }
                }

                for i in 0..k {
                    if i == rm_idx {
                        continue;
                    }
                    let w_self = ws.cand_w_prev_flat[s * k + i];
                    let any_aff = problem.aff_neighbors[s].iter().any(|&(sp, _, nf_ratio)| {
                        w_self.max(ws.cand_w_prev_flat[sp * k + i] * nf_ratio) > 1e-4
                    });
                    if !any_aff {
                        continue;
                    }
                    let omega_i = if ws.loo_base_ready && ws.base_omega.len() >= n * k {
                        ws.base_omega[s * k + i]
                    } else {
                        let rs = ws.row_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        let mut om = 0.0f64;
                        for &r in &ws.flat_rows[rs..re] {
                            let a_r = problem.row_scale(s, r);
                            om += problem.weights_omega[r] * a_r * a_r;
                        }
                        om
                    };
                    let omega_eff = omega_i.clamp(1.0, 20.0);
                    for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                        let w_target = ws.cand_w_prev_flat[sp * k + i] * nf_ratio;
                        let w_ref = 0.5 * (w_self + w_target);
                        if w_self.max(w_target) <= 1e-4 {
                            continue;
                        }
                        let m_bar = w_ref.max(mu_bg).max(0.5);
                        let v_prior = m_bar + alpha * m_bar * m_bar;
                        let lam = (2.5 * omega_eff * c_ss) / v_prior.max(1.0);
                        ws.gram[i * k + i] += lam;
                        ws.rhs[i] += lam * w_target;
                    }
                }

                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.nz_offsets,
                    &ws.nz_cols,
                );
                ws.w_s[rm_idx] = 0.0;
                let dst = &mut ws.cand_w_flat[s * k..(s + 1) * k];
                for i in 0..k {
                    dst[i] = if i == rm_idx || ws.w_s[i] < 1e-5 {
                        0.0
                    } else {
                        ws.w_s[i]
                    };
                }
            }

            let mut used_fast_nb = false;
            if use_base_gram
                && ws.mu_base.len() >= n * num_rows
                && ws.base_row_nb.len() >= n * num_rows
            {
                ws.comp_row_seen.resize(num_rows, 0);
                ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                if ws.comp_row_stamp == 0 {
                    ws.comp_row_seen.fill(0);
                    ws.comp_row_stamp = 1;
                }
                let cr_stamp = ws.comp_row_stamp;
                ws.temp_rows2.clear();
                let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                let w_rm_s = w[rm_idx][s].max(0.0);
                if w_rm_s > 0.0 {
                    let rs = ws.row_offsets[rm_idx];
                    let re = ws.row_offsets[rm_idx + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        if ws.comp_row_seen[r] != cr_stamp {
                            ws.comp_row_seen[r] = cr_stamp;
                            ws.temp_rows2.push(r);
                            ws.mu[r] = mu_base_s[r];
                        }
                        ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                    }
                }
                let src = &ws.cand_w_flat[s * k..(s + 1) * k];
                for i in 0..k {
                    if i == rm_idx {
                        continue;
                    }
                    let wi = src[i];
                    if wi > 1e-3 {
                        ws.loo_active_cnt[i] += 1;
                    }
                    let dw = wi - w[i][s].max(0.0);
                    if dw.abs() > 0.0 {
                        let rs = ws.row_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows2.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += dw * problem.row_scale(s, r);
                        }
                    }
                }
                if ws.temp_rows2.len() * 2 <= ws.active_rows.len() {
                    used_fast_nb = true;
                    let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
                    let inv_alpha = problem.inv_alphas[s];
                    let mu_floor = problem.mu_floors[s];
                    let ln1p0 = problem.mu_floor_ln1p[s];
                    let ln_ratio0 = problem.mu_floor_ln_ratio[s];
                    let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
                    let sat_s = &problem.nll_sat[s];
                    let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                    let mut nb_delta = 0.0f64;
                    for &r in &ws.temp_rows2 {
                        let mu_b = mu_base_s[r];
                        let mu_a = ws.mu[r].max(0.0);
                        if (mu_a - mu_b).abs() > 0.0 {
                            let nb_b = br_nb[r];
                            let nb_a = evaluate_row_nb_from_mu(
                                mu_a,
                                target[r],
                                r,
                                problem.phased_row_start,
                                alpha_eval,
                                inv_alpha,
                                mu_floor,
                                ln1p0,
                                ln_ratio0,
                                sat_s[r],
                                problem.weights_omega[r],
                            );
                            nb_delta += nb_a - nb_b;
                        }
                    }
                    total_nb += (sample_nb_cur[s] + nb_delta).max(0.0);
                }
            }
            if !used_fast_nb {
                let count_done = use_base_gram
                    && ws.mu_base.len() >= n * num_rows
                    && ws.base_row_nb.len() >= n * num_rows;
                ws.mu.fill(0.0);
                let src = &ws.cand_w_flat[s * k..(s + 1) * k];
                for i in 0..k {
                    if i == rm_idx {
                        continue;
                    }
                    let wi = src[i];
                    if wi > 1e-3 && !count_done {
                        ws.loo_active_cnt[i] += 1;
                    }
                    if wi > 0.0 {
                        let rs = ws.row_offsets[i];
                        let mid = ws.path_unphased_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        for &r in &ws.flat_rows[rs..mid] {
                            ws.mu[r] += wi;
                        }
                        for &r in &ws.flat_rows[mid..re] {
                            ws.mu[r] += wi * problem.row_scale(s, r);
                        }
                    }
                }
                total_nb += evaluate_sample_nb_from_mu(&ws.mu, problem, s);
            }
        }
    }

    let bic_per_active = 0.15 * problem.m_eff.ln();
    let mut total_pen = 0.0f64;
    for i in 0..k {
        if i == rm_idx {
            continue;
        }
        let eff_active = (ws.loo_active_cnt[i] as f64).sqrt();
        total_pen += paths[i].pen_end + 0.35 * paths[i].struct_mdl + eff_active * bic_per_active;
    }
    total_nb + total_pen
}

/// Precomputes connected-component row slices and per-component sample NB deviance for
/// `evaluate_loo_masked_comp_cached_ws` when `paths` has `> 1` connected components.
/// Expects `ws` to ALREADY have `paths` indexed and `comps` from `compute_path_components_ws`.
/// Returns `true` if `n_comps > 1` and base component caches were populated.
pub fn prepare_loo_base_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    comps: &[usize],
) -> bool {
    let base_k = paths.len();
    let n_comps = comps.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    if base_k <= 1 {
        ws.loo_base_ready = false;
        return false;
    }
    populate_base_components_from_indexed(
        ws,
        problem,
        paths,
        w,
        comps,
        problem.has_affinity_prior,
        true,
    );
    ws.loo_base_ready = true;
    n_comps > 1
}

/// Component-scoped zero-reindex Leave-One-Out evaluator for `prune`.
/// Expects `ws` to ALREADY have `paths` indexed and `comps` from `compute_path_components`.
/// Only paths and rows in `comps[rm_idx]` are touched, preserving bit-exact component math.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_loo_masked_comp_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    rm_idx: usize,
    sample_nb_cur: &[f64],
    comps: &[usize],
) -> f64 {
    evaluate_loo_masked_comp_cached_ws(
        ws,
        problem,
        graph,
        paths,
        w,
        rm_idx,
        sample_nb_cur,
        comps,
        false,
    )
}

/// Component-scoped zero-reindex Leave-One-Out evaluator with optional reuse of
/// `prepare_loo_base_ws` precomputed sorted component rows and `base_comp_sample_nb`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_loo_masked_comp_cached_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    rm_idx: usize,
    sample_nb_cur: &[f64],
    comps: &[usize],
    use_base_cache: bool,
) -> f64 {
    evaluate_loo_masked_comp_cached_iters_ws(
        ws,
        problem,
        graph,
        paths,
        w,
        rm_idx,
        sample_nb_cur,
        comps,
        use_base_cache,
        3,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_loo_masked_comp_cached_iters_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    rm_idx: usize,
    sample_nb_cur: &[f64],
    comps: &[usize],
    use_base_cache: bool,
    max_irls_iters: usize,
) -> f64 {
    let k = paths.len();
    if k <= 1 {
        return evaluate_objective_parts_ws(ws, problem, graph, &[], &[]).0;
    }
    if sample_nb_cur.len() != problem.n_samples || comps.len() != k {
        return evaluate_loo_masked_iters_ws(
            ws,
            problem,
            graph,
            paths,
            w,
            rm_idx,
            sample_nb_cur,
            max_irls_iters,
        );
    }

    let target_comp = comps[rm_idx];
    ws.comp_paths_with_rm.clear();
    ws.comp_paths.clear();
    ws.comp_global_to_local.resize(k, usize::MAX);
    ws.comp_global_to_local.fill(usize::MAX);
    for (idx, &c) in comps.iter().enumerate() {
        if c == target_comp {
            ws.comp_paths_with_rm.push(idx);
            if idx != rm_idx {
                let li = ws.comp_paths.len();
                ws.comp_global_to_local[idx] = li;
                ws.comp_paths.push(idx);
            }
        }
    }

    let sub_k = ws.comp_paths.len();
    if sub_k + 1 >= k {
        // Single component covers all paths — use the full masked evaluator directly.
        return evaluate_loo_masked_iters_ws(
            ws,
            problem,
            graph,
            paths,
            w,
            rm_idx,
            sample_nb_cur,
            max_irls_iters,
        );
    }

    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    let has_cache = use_base_cache
        && target_comp + 1 < ws.base_comp_row_off.len()
        && ws.base_comp_sample_nb.len() >= (target_comp + 1) * n;
    ws.comp_rows.clear();
    if has_cache {
        let rs = ws.base_comp_row_off[target_comp];
        let re = ws.base_comp_row_off[target_comp + 1];
        ws.comp_rows
            .extend_from_slice(&ws.base_comp_rows_flat[rs..re]);
    } else {
        ws.comp_row_seen.resize(num_rows, 0);
        ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
        if ws.comp_row_stamp == 0 {
            ws.comp_row_seen.fill(0);
            ws.comp_row_stamp = 1;
        }
        let r_stamp = ws.comp_row_stamp;
        for idx_pos in 0..ws.comp_paths_with_rm.len() {
            let gp = ws.comp_paths_with_rm[idx_pos];
            let rs = ws.row_offsets[gp];
            let re = ws.row_offsets[gp + 1];
            for r_pos in rs..re {
                let r = ws.flat_rows[r_pos];
                if ws.comp_row_seen[r] != r_stamp {
                    ws.comp_row_seen[r] = r_stamp;
                    ws.comp_rows.push(r);
                }
            }
        }
        ws.comp_rows.sort_unstable();
    }
    let mut local_rows_ready = false;

    let use_base_gram = ws.loo_base_ready && ws.base_gram_k == k && k > 0;
    ws.comp_local_nz_off.clear();
    if sub_k > 16 {
        ws.comp_local_nz_col.clear();
        ws.comp_local_nz_off.push(0);
        if ws.nz_offsets.len() > k {
            for li in 0..sub_k {
                let gp = ws.comp_paths[li];
                let c0 = ws.nz_offsets[gp];
                let c1 = ws.nz_offsets[gp + 1];
                for &gq in &ws.nz_cols[c0..c1] {
                    let lj = ws.comp_global_to_local[gq];
                    if lj < sub_k {
                        ws.comp_local_nz_col.push(lj);
                    }
                }
                ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
            }
        } else {
            ws.comp_adj_stamp.resize(sub_k, 0);
            ws.comp_adj_stamp.fill(0);
            let mut a_stamp = 1u32;
            for li in 0..sub_k {
                let gp = ws.comp_paths[li];
                let rs = ws.row_offsets[gp];
                let re = ws.row_offsets[gp + 1];
                for r_pos in rs..re {
                    let r = ws.flat_rows[r_pos];
                    let ps = ws.row_path_offsets[r];
                    let pe = ws.row_path_offsets[r + 1];
                    for p_pos in ps..pe {
                        let gq = ws.row_paths_flat[p_pos];
                        let lj = ws.comp_global_to_local[gq];
                        if lj < sub_k && lj != li && ws.comp_adj_stamp[lj] != a_stamp {
                            ws.comp_adj_stamp[lj] = a_stamp;
                            ws.comp_local_nz_col.push(lj);
                        }
                    }
                }
                ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
                a_stamp = a_stamp.wrapping_add(1);
                if a_stamp == 0 {
                    ws.comp_adj_stamp.fill(0);
                    a_stamp = 1;
                }
            }
        }
    }

    ws.mu.resize(num_rows, 0.0);
    ws.gram.resize(sub_k * sub_k, 0.0);
    ws.gram.fill(0.0);
    ws.rhs.resize(sub_k, 0.0);
    ws.w_s.resize(sub_k, 0.0);
    ws.w_prev.resize(sub_k, 0.0);
    ws.loo_active_cnt.resize(k, 0);
    ws.loo_active_cnt.fill(0);

    let mut total_nb = 0.0f64;

    if !problem.has_affinity_prior {
        for (i, row_w) in w.iter().enumerate() {
            if comps[i] != target_comp {
                ws.loo_active_cnt[i] = row_w.iter().filter(|&&v| v > 1e-3).count();
            }
        }
        for s in 0..n {
            if w[rm_idx].get(s).copied().unwrap_or(0.0) <= 0.0 {
                total_nb += sample_nb_cur[s];
                for &gp in &ws.comp_paths {
                    if w[gp][s] > 1e-3 {
                        ws.loo_active_cnt[gp] += 1;
                    }
                }
            } else {
                // Compute pre-removal NB contribution of `comp_rows` only
                let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
                let inv_alpha = problem.inv_alphas[s];
                let mu_floor = problem.mu_floors[s];
                let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
                let sat_s = &problem.nll_sat[s];
                let comp_nb_before = if has_cache {
                    ws.base_comp_sample_nb[target_comp * n + s]
                } else {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for idx_pos in 0..ws.comp_paths_with_rm.len() {
                        let gp = ws.comp_paths_with_rm[idx_pos];
                        let wi = w[gp][s];
                        if wi > 0.0 {
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for r_pos in rs..re {
                                let r = ws.flat_rows[r_pos];
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    let mut nb_b = 0.0f64;
                    for &r in &ws.comp_rows {
                        nb_b += evaluate_row_nb_from_mu(
                            ws.mu[r],
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            problem.mu_floor_ln1p[s],
                            problem.mu_floor_ln_ratio[s],
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    nb_b
                };

                // Solve component-scoped IRLS on `comp_paths` & `comp_rows`
                if sub_k > 0 {
                    let alpha = problem.alphas[s];
                    let mu_bg = problem.mu_bgs[s];
                    for li in 0..sub_k {
                        ws.w_s[li] = w[ws.comp_paths[li]][s].max(0.0);
                    }
                    let w_rm_s = w[rm_idx][s].max(0.0);
                    let rm_rs = ws.row_offsets[rm_idx];
                    let rm_re = ws.row_offsets[rm_idx + 1];
                    if use_base_gram {
                        let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.flat_rows[rm_rs..rm_re] {
                            ws.mu[r] = (mu_base_s[r] - w_rm_s * problem.row_scale(s, r)).max(0.0);
                        }
                    } else {
                        for &r in &ws.comp_rows {
                            ws.mu[r] = 0.0;
                        }
                        for li in 0..sub_k {
                            let wi = ws.w_s[li];
                            if wi > 0.0 {
                                let gp = ws.comp_paths[li];
                                let rs = ws.row_offsets[gp];
                                let re = ws.row_offsets[gp + 1];
                                for r_pos in rs..re {
                                    let r = ws.flat_rows[r_pos];
                                    ws.mu[r] += wi * problem.row_scale(s, r);
                                }
                            }
                        }
                    }

                    let mu0 = mu_bg.max(0.25);
                    let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
                    for irls_iter in 0..max_irls_iters {
                        let mut did_inc_gram = false;
                        if use_base_gram {
                            if irls_iter == 0 {
                                did_inc_gram = true;
                                let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
                                let br = &ws.base_rhs[s * k..(s + 1) * k];
                                if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                                    for li in 0..sub_k {
                                        let gpi = ws.comp_paths[li];
                                        ws.rhs[li] = br[gpi];
                                        let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                        let src_row = &bg[gpi * k..(gpi + 1) * k];
                                        dst_row[li] = src_row[gpi];
                                        let c0 = ws.comp_local_nz_off[li];
                                        let c1 = ws.comp_local_nz_off[li + 1];
                                        for &lj in &ws.comp_local_nz_col[c0..c1] {
                                            dst_row[lj] = src_row[ws.comp_paths[lj]];
                                        }
                                    }
                                } else {
                                    for li in 0..sub_k {
                                        let gpi = ws.comp_paths[li];
                                        ws.rhs[li] = br[gpi];
                                        let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                        let src_row = &bg[gpi * k..(gpi + 1) * k];
                                        for lj in 0..sub_k {
                                            dst_row[lj] = src_row[ws.comp_paths[lj]];
                                        }
                                    }
                                }
                                if w_rm_s > 0.0 {
                                    let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                                    let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                                    for &r in &ws.flat_rows[rm_rs..rm_re] {
                                        let y = target[r];
                                        let mu_r = ws.mu[r];
                                        let (wta2, wty) = if r >= problem.phased_row_start
                                            && (y <= 0.0 || mu_r >= y)
                                        {
                                            (0.0, 0.0)
                                        } else {
                                            let wt = if mu_r <= mu0 {
                                                problem.weights_omega[r] * inv_var0
                                            } else {
                                                problem.weights_omega[r]
                                                    / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                            };
                                            let a_r = problem.row_scale(s, r);
                                            let wta = wt * a_r;
                                            (wta * a_r, wta * y)
                                        };
                                        let d_wta2 = wta2 - bw2[r];
                                        let d_wty = wty - bwy[r];
                                        if d_wta2 != 0.0 || d_wty != 0.0 {
                                            let ps = ws.row_path_offsets[r];
                                            let pe = ws.row_path_offsets[r + 1];
                                            let plist = &ws.row_paths_flat[ps..pe];
                                            for (a_idx, &gpi) in plist.iter().enumerate() {
                                                let li = ws.comp_global_to_local[gpi];
                                                if li >= sub_k {
                                                    continue;
                                                }
                                                ws.rhs[li] += d_wty;
                                                ws.gram[li * sub_k + li] += d_wta2;
                                                for &gpj in &plist[a_idx + 1..] {
                                                    let lj = ws.comp_global_to_local[gpj];
                                                    if lj >= sub_k {
                                                        continue;
                                                    }
                                                    ws.gram[li * sub_k + lj] += d_wta2;
                                                    ws.gram[lj * sub_k + li] += d_wta2;
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                ws.comp_row_seen.resize(num_rows, 0);
                                ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                                if ws.comp_row_stamp == 0 {
                                    ws.comp_row_seen.fill(0);
                                    ws.comp_row_stamp = 1;
                                }
                                let cr_stamp = ws.comp_row_stamp;
                                ws.temp_rows2.clear();
                                let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                                if w_rm_s > 0.0 {
                                    for &r in &ws.flat_rows[rm_rs..rm_re] {
                                        if ws.comp_row_seen[r] != cr_stamp {
                                            ws.comp_row_seen[r] = cr_stamp;
                                            ws.temp_rows2.push(r);
                                            ws.mu[r] = mu_base_s[r];
                                        }
                                        ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                                    }
                                }
                                let mut changed_cnt = 0usize;
                                for li in 0..sub_k {
                                    let gp = ws.comp_paths[li];
                                    let dw = ws.w_s[li] - w[gp][s].max(0.0);
                                    if dw.abs() > 0.0 {
                                        changed_cnt += 1;
                                        if changed_cnt > 8 {
                                            break;
                                        }
                                        let rs = ws.row_offsets[gp];
                                        let re = ws.row_offsets[gp + 1];
                                        for &r in &ws.flat_rows[rs..re] {
                                            if ws.comp_row_seen[r] != cr_stamp {
                                                ws.comp_row_seen[r] = cr_stamp;
                                                ws.temp_rows2.push(r);
                                                ws.mu[r] = mu_base_s[r];
                                            }
                                            ws.mu[r] += dw * problem.row_scale(s, r);
                                        }
                                    }
                                }
                                if changed_cnt <= 8 && ws.temp_rows2.len() * 2 <= ws.comp_rows.len()
                                {
                                    did_inc_gram = true;
                                    let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
                                    let br = &ws.base_rhs[s * k..(s + 1) * k];
                                    if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                                        for li in 0..sub_k {
                                            let gpi = ws.comp_paths[li];
                                            ws.rhs[li] = br[gpi];
                                            let dst_row =
                                                &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                            let src_row = &bg[gpi * k..(gpi + 1) * k];
                                            dst_row[li] = src_row[gpi];
                                            let c0 = ws.comp_local_nz_off[li];
                                            let c1 = ws.comp_local_nz_off[li + 1];
                                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                                dst_row[lj] = src_row[ws.comp_paths[lj]];
                                            }
                                        }
                                    } else {
                                        for li in 0..sub_k {
                                            let gpi = ws.comp_paths[li];
                                            ws.rhs[li] = br[gpi];
                                            let dst_row =
                                                &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                            let src_row = &bg[gpi * k..(gpi + 1) * k];
                                            for lj in 0..sub_k {
                                                dst_row[lj] = src_row[ws.comp_paths[lj]];
                                            }
                                        }
                                    }
                                    let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                                    let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                                    for &r in &ws.temp_rows2 {
                                        let y = target[r];
                                        let mu_r = ws.mu[r].max(0.0);
                                        let (wta2, wty) = if r >= problem.phased_row_start
                                            && (y <= 0.0 || mu_r >= y)
                                        {
                                            (0.0, 0.0)
                                        } else {
                                            let wt = if mu_r <= mu0 {
                                                problem.weights_omega[r] * inv_var0
                                            } else {
                                                problem.weights_omega[r]
                                                    / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                            };
                                            let a_r = problem.row_scale(s, r);
                                            let wta = wt * a_r;
                                            (wta * a_r, wta * y)
                                        };
                                        let d_wta2 = wta2 - bw2[r];
                                        let d_wty = wty - bwy[r];
                                        if d_wta2 != 0.0 || d_wty != 0.0 {
                                            let ps = ws.row_path_offsets[r];
                                            let pe = ws.row_path_offsets[r + 1];
                                            let plist = &ws.row_paths_flat[ps..pe];
                                            for (a_idx, &gpi) in plist.iter().enumerate() {
                                                let li = ws.comp_global_to_local[gpi];
                                                if li >= sub_k {
                                                    continue;
                                                }
                                                ws.rhs[li] += d_wty;
                                                ws.gram[li * sub_k + li] += d_wta2;
                                                for &gpj in &plist[a_idx + 1..] {
                                                    let lj = ws.comp_global_to_local[gpj];
                                                    if lj >= sub_k {
                                                        continue;
                                                    }
                                                    ws.gram[li * sub_k + lj] += d_wta2;
                                                    ws.gram[lj * sub_k + li] += d_wta2;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !did_inc_gram {
                            if irls_iter > 0 {
                                for &r in &ws.comp_rows {
                                    ws.mu[r] = 0.0;
                                }
                                for li in 0..sub_k {
                                    let wi = ws.w_s[li];
                                    if wi > 0.0 {
                                        let gp = ws.comp_paths[li];
                                        let rs = ws.row_offsets[gp];
                                        let re = ws.row_offsets[gp + 1];
                                        for r_pos in rs..re {
                                            let r = ws.flat_rows[r_pos];
                                            ws.mu[r] += wi * problem.row_scale(s, r);
                                        }
                                    }
                                }
                            }
                            if !local_rows_ready {
                                ws.comp_local_row_off.clear();
                                ws.comp_local_row_paths.clear();
                                ws.comp_local_row_off.reserve(ws.comp_rows.len() + 1);
                                ws.comp_local_row_off.push(0);
                                for &r in &ws.comp_rows {
                                    let ps = ws.row_path_offsets[r];
                                    let pe = ws.row_path_offsets[r + 1];
                                    for &gpi in &ws.row_paths_flat[ps..pe] {
                                        let li = ws.comp_global_to_local[gpi];
                                        if li < sub_k {
                                            ws.comp_local_row_paths.push(li);
                                        }
                                    }
                                    ws.comp_local_row_off.push(ws.comp_local_row_paths.len());
                                }
                                local_rows_ready = true;
                            }
                            zero_gram_rhs(
                                &mut ws.gram,
                                &mut ws.rhs,
                                sub_k,
                                &ws.comp_local_nz_off,
                                &ws.comp_local_nz_col,
                            );
                            assert!(ws.gram.len() >= sub_k * sub_k && ws.rhs.len() >= sub_k);
                            let gram_ptr = ws.gram.as_mut_ptr();
                            let rhs_ptr = ws.rhs.as_mut_ptr();

                            for r_idx in 0..ws.comp_rows.len() {
                                let r = ws.comp_rows[r_idx];
                                let llist = &ws.comp_local_row_paths[ws.comp_local_row_off[r_idx]
                                    ..ws.comp_local_row_off[r_idx + 1]];
                                if llist.is_empty() {
                                    continue;
                                }
                                let y = target[r];
                                let mu_r = ws.mu[r];
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    continue;
                                }
                                let wt = if mu_r <= mu0 {
                                    problem.weights_omega[r] * inv_var0
                                } else {
                                    problem.weights_omega[r]
                                        / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                };
                                let (wta2, wty) = if r < problem.phased_row_start {
                                    (wt, wt * y)
                                } else {
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                                // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `llist` entries are `< sub_k`.
                                unsafe {
                                    gram_add_upper_local(
                                        gram_ptr, rhs_ptr, sub_k, llist, wta2, wty,
                                    );
                                }
                            }
                            if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                                for li in 0..sub_k {
                                    let row_base = li * sub_k;
                                    let c0 = ws.comp_local_nz_off[li];
                                    let c1 = ws.comp_local_nz_off[li + 1];
                                    for &lj in &ws.comp_local_nz_col[c0..c1] {
                                        if lj > li {
                                            ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                                        }
                                    }
                                }
                            } else {
                                for li in 0..sub_k {
                                    for lj in (li + 1)..sub_k {
                                        ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                                    }
                                }
                            }
                        }

                        ws.w_prev[..sub_k].copy_from_slice(&ws.w_s[..sub_k]);
                        let outer_change = run_gram_cd(
                            &ws.gram,
                            &ws.rhs,
                            sub_k,
                            &mut ws.w_s,
                            &mut ws.grad_cd,
                            &ws.comp_local_nz_off,
                            &ws.comp_local_nz_col,
                        );

                        let conv_tol = if max_irls_iters <= 2 { 1e-4 } else { 1e-7 };
                        if irls_iter + 1 < max_irls_iters && outer_change <= conv_tol {
                            break;
                        }
                    }
                }

                let mut used_fast_nb = false;
                if use_base_gram && has_cache && ws.mu_base.len() >= n * num_rows {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows2.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let w_rm_s = w[rm_idx][s].max(0.0);
                    if w_rm_s > 0.0 {
                        let rs = ws.row_offsets[rm_idx];
                        let re = ws.row_offsets[rm_idx + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows2.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                        }
                    }
                    for li in 0..sub_k {
                        let wi = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                        let gp = ws.comp_paths[li];
                        if wi > 1e-3 {
                            ws.loo_active_cnt[gp] += 1;
                        }
                        let dw = wi - w[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for r_pos in rs..re {
                                let r = ws.flat_rows[r_pos];
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows2.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if ws.temp_rows2.len() * 2 <= ws.comp_rows.len()
                        && ws.base_row_nb.len() >= n * num_rows
                    {
                        used_fast_nb = true;
                        let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                        let mut nb_delta = 0.0f64;
                        for &r in &ws.temp_rows2 {
                            let mu_b = mu_base_s[r];
                            let mu_a = ws.mu[r].max(0.0);
                            if (mu_a - mu_b).abs() > 0.0 {
                                let nb_b = br_nb[r];
                                let nb_a = evaluate_row_nb_from_mu(
                                    mu_a,
                                    target[r],
                                    r,
                                    problem.phased_row_start,
                                    alpha_eval,
                                    inv_alpha,
                                    mu_floor,
                                    problem.mu_floor_ln1p[s],
                                    problem.mu_floor_ln_ratio[s],
                                    sat_s[r],
                                    problem.weights_omega[r],
                                );
                                nb_delta += nb_a - nb_b;
                            }
                        }
                        total_nb += (sample_nb_cur[s] + nb_delta).max(0.0);
                    }
                }
                if !used_fast_nb {
                    if !(use_base_gram && has_cache && ws.mu_base.len() >= n * num_rows) {
                        for li in 0..sub_k {
                            let wi = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                            if wi > 1e-3 {
                                let gp = ws.comp_paths[li];
                                ws.loo_active_cnt[gp] += 1;
                            }
                        }
                    }
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..sub_k {
                        let wi = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for r_pos in rs..re {
                                let r = ws.flat_rows[r_pos];
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    let mut comp_nb_after = 0.0f64;
                    for &r in &ws.comp_rows {
                        comp_nb_after += evaluate_row_nb_from_mu(
                            ws.mu[r],
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            problem.mu_floor_ln1p[s],
                            problem.mu_floor_ln_ratio[s],
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    total_nb += (sample_nb_cur[s] - comp_nb_before + comp_nb_after).max(0.0);
                }
            }
        }
    } else {
        ws.comp_local_row_off.clear();
        ws.comp_local_row_paths.clear();
        ws.comp_local_row_off.reserve(ws.comp_rows.len() + 1);
        ws.comp_local_row_off.push(0);
        for &r in &ws.comp_rows {
            let ps = ws.row_path_offsets[r];
            let pe = ws.row_path_offsets[r + 1];
            for &gpi in &ws.row_paths_flat[ps..pe] {
                let li = ws.comp_global_to_local[gpi];
                if li < sub_k {
                    ws.comp_local_row_paths.push(li);
                }
            }
            ws.comp_local_row_off.push(ws.comp_local_row_paths.len());
        }
        ws.cand_w_flat.resize(n * sub_k, 0.0);
        for s in 0..n {
            if sub_k == 0 {
                continue;
            }
            if w[rm_idx].get(s).copied().unwrap_or(0.0) <= 0.0 {
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..sub_k {
                    dst[li] = w[ws.comp_paths[li]][s].max(0.0);
                }
            } else {
                let alpha = problem.alphas[s];
                let mu_bg = problem.mu_bgs[s];
                let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
                for li in 0..sub_k {
                    ws.w_s[li] = w[ws.comp_paths[li]][s].max(0.0);
                }
                let w_rm_s = w[rm_idx][s].max(0.0);
                let rm_rs = ws.row_offsets[rm_idx];
                let rm_re = ws.row_offsets[rm_idx + 1];
                if use_base_gram {
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    for &r in &ws.flat_rows[rm_rs..rm_re] {
                        ws.mu[r] = (mu_base_s[r] - w_rm_s * problem.row_scale(s, r)).max(0.0);
                    }
                } else {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..sub_k {
                        let wi = ws.w_s[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for r_pos in rs..re {
                                let r = ws.flat_rows[r_pos];
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                }
                let mu0 = mu_bg.max(0.25);
                let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
                for irls_iter in 0..max_irls_iters {
                    ws.w_prev[..sub_k].copy_from_slice(&ws.w_s[..sub_k]);
                    let mut did_inc_gram = false;
                    if use_base_gram {
                        if irls_iter == 0 {
                            did_inc_gram = true;
                            let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
                            let br = &ws.base_rhs[s * k..(s + 1) * k];
                            if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                                for li in 0..sub_k {
                                    let gpi = ws.comp_paths[li];
                                    ws.rhs[li] = br[gpi];
                                    let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                    let src_row = &bg[gpi * k..(gpi + 1) * k];
                                    dst_row[li] = src_row[gpi];
                                    let c0 = ws.comp_local_nz_off[li];
                                    let c1 = ws.comp_local_nz_off[li + 1];
                                    for &lj in &ws.comp_local_nz_col[c0..c1] {
                                        dst_row[lj] = src_row[ws.comp_paths[lj]];
                                    }
                                }
                            } else {
                                for li in 0..sub_k {
                                    let gpi = ws.comp_paths[li];
                                    ws.rhs[li] = br[gpi];
                                    let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                    let src_row = &bg[gpi * k..(gpi + 1) * k];
                                    for lj in 0..sub_k {
                                        dst_row[lj] = src_row[ws.comp_paths[lj]];
                                    }
                                }
                            }
                            if w_rm_s > 0.0 {
                                let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                                let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                                for &r in &ws.flat_rows[rm_rs..rm_re] {
                                    let y = target[r];
                                    let mu_r = ws.mu[r];
                                    let (wta2, wty) = if r >= problem.phased_row_start
                                        && (y <= 0.0 || mu_r >= y)
                                    {
                                        (0.0, 0.0)
                                    } else {
                                        let wt = if mu_r <= mu0 {
                                            problem.weights_omega[r] * inv_var0
                                        } else {
                                            problem.weights_omega[r]
                                                / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                        };
                                        let a_r = problem.row_scale(s, r);
                                        let wta = wt * a_r;
                                        (wta * a_r, wta * y)
                                    };
                                    let d_wta2 = wta2 - bw2[r];
                                    let d_wty = wty - bwy[r];
                                    if d_wta2 != 0.0 || d_wty != 0.0 {
                                        let ps = ws.row_path_offsets[r];
                                        let pe = ws.row_path_offsets[r + 1];
                                        let plist = &ws.row_paths_flat[ps..pe];
                                        for (a_idx, &gpi) in plist.iter().enumerate() {
                                            let li = ws.comp_global_to_local[gpi];
                                            if li >= sub_k {
                                                continue;
                                            }
                                            ws.rhs[li] += d_wty;
                                            ws.gram[li * sub_k + li] += d_wta2;
                                            for &gpj in &plist[a_idx + 1..] {
                                                let lj = ws.comp_global_to_local[gpj];
                                                if lj >= sub_k {
                                                    continue;
                                                }
                                                ws.gram[li * sub_k + lj] += d_wta2;
                                                ws.gram[lj * sub_k + li] += d_wta2;
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            ws.comp_row_seen.resize(num_rows, 0);
                            ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                            if ws.comp_row_stamp == 0 {
                                ws.comp_row_seen.fill(0);
                                ws.comp_row_stamp = 1;
                            }
                            let cr_stamp = ws.comp_row_stamp;
                            ws.temp_rows2.clear();
                            let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                            if w_rm_s > 0.0 {
                                for &r in &ws.flat_rows[rm_rs..rm_re] {
                                    if ws.comp_row_seen[r] != cr_stamp {
                                        ws.comp_row_seen[r] = cr_stamp;
                                        ws.temp_rows2.push(r);
                                        ws.mu[r] = mu_base_s[r];
                                    }
                                    ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                                }
                            }
                            let mut changed_cnt = 0usize;
                            for li in 0..sub_k {
                                let gp = ws.comp_paths[li];
                                let dw = ws.w_s[li] - w[gp][s].max(0.0);
                                if dw.abs() > 0.0 {
                                    changed_cnt += 1;
                                    if changed_cnt > 8 {
                                        break;
                                    }
                                    let rs = ws.row_offsets[gp];
                                    let re = ws.row_offsets[gp + 1];
                                    for &r in &ws.flat_rows[rs..re] {
                                        if ws.comp_row_seen[r] != cr_stamp {
                                            ws.comp_row_seen[r] = cr_stamp;
                                            ws.temp_rows2.push(r);
                                            ws.mu[r] = mu_base_s[r];
                                        }
                                        ws.mu[r] += dw * problem.row_scale(s, r);
                                    }
                                }
                            }
                            if changed_cnt <= 8 && ws.temp_rows2.len() * 2 <= ws.comp_rows.len() {
                                did_inc_gram = true;
                                let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
                                let br = &ws.base_rhs[s * k..(s + 1) * k];
                                if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                                    for li in 0..sub_k {
                                        let gpi = ws.comp_paths[li];
                                        ws.rhs[li] = br[gpi];
                                        let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                        let src_row = &bg[gpi * k..(gpi + 1) * k];
                                        dst_row[li] = src_row[gpi];
                                        let c0 = ws.comp_local_nz_off[li];
                                        let c1 = ws.comp_local_nz_off[li + 1];
                                        for &lj in &ws.comp_local_nz_col[c0..c1] {
                                            dst_row[lj] = src_row[ws.comp_paths[lj]];
                                        }
                                    }
                                } else {
                                    for li in 0..sub_k {
                                        let gpi = ws.comp_paths[li];
                                        ws.rhs[li] = br[gpi];
                                        let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                        let src_row = &bg[gpi * k..(gpi + 1) * k];
                                        for lj in 0..sub_k {
                                            dst_row[lj] = src_row[ws.comp_paths[lj]];
                                        }
                                    }
                                }
                                let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                                let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                                for &r in &ws.temp_rows2 {
                                    let y = target[r];
                                    let mu_r = ws.mu[r].max(0.0);
                                    let (wta2, wty) = if r >= problem.phased_row_start
                                        && (y <= 0.0 || mu_r >= y)
                                    {
                                        (0.0, 0.0)
                                    } else {
                                        let wt = if mu_r <= mu0 {
                                            problem.weights_omega[r] * inv_var0
                                        } else {
                                            problem.weights_omega[r]
                                                / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                        };
                                        let a_r = problem.row_scale(s, r);
                                        let wta = wt * a_r;
                                        (wta * a_r, wta * y)
                                    };
                                    let d_wta2 = wta2 - bw2[r];
                                    let d_wty = wty - bwy[r];
                                    if d_wta2 != 0.0 || d_wty != 0.0 {
                                        let ps = ws.row_path_offsets[r];
                                        let pe = ws.row_path_offsets[r + 1];
                                        let plist = &ws.row_paths_flat[ps..pe];
                                        for (a_idx, &gpi) in plist.iter().enumerate() {
                                            let li = ws.comp_global_to_local[gpi];
                                            if li >= sub_k {
                                                continue;
                                            }
                                            ws.rhs[li] += d_wty;
                                            ws.gram[li * sub_k + li] += d_wta2;
                                            for &gpj in &plist[a_idx + 1..] {
                                                let lj = ws.comp_global_to_local[gpj];
                                                if lj >= sub_k {
                                                    continue;
                                                }
                                                ws.gram[li * sub_k + lj] += d_wta2;
                                                ws.gram[lj * sub_k + li] += d_wta2;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !did_inc_gram {
                        if irls_iter > 0 {
                            for &r in &ws.comp_rows {
                                ws.mu[r] = 0.0;
                            }
                            for li in 0..sub_k {
                                let wi = ws.w_s[li];
                                if wi > 0.0 {
                                    let gp = ws.comp_paths[li];
                                    let rs = ws.row_offsets[gp];
                                    let mid = ws.path_unphased_offsets[gp];
                                    let re = ws.row_offsets[gp + 1];
                                    for &r in &ws.flat_rows[rs..mid] {
                                        ws.mu[r] += wi;
                                    }
                                    for &r in &ws.flat_rows[mid..re] {
                                        ws.mu[r] += wi * problem.row_scale(s, r);
                                    }
                                }
                            }
                        }
                        zero_gram_rhs(
                            &mut ws.gram,
                            &mut ws.rhs,
                            sub_k,
                            &ws.comp_local_nz_off,
                            &ws.comp_local_nz_col,
                        );
                        assert!(ws.gram.len() >= sub_k * sub_k && ws.rhs.len() >= sub_k);
                        let gram_ptr = ws.gram.as_mut_ptr();
                        let rhs_ptr = ws.rhs.as_mut_ptr();
                        for r_idx in 0..ws.comp_rows.len() {
                            let r = ws.comp_rows[r_idx];
                            let llist = &ws.comp_local_row_paths
                                [ws.comp_local_row_off[r_idx]..ws.comp_local_row_off[r_idx + 1]];
                            if llist.is_empty() {
                                continue;
                            }
                            let y = target[r];
                            let mu_r = ws.mu[r];
                            if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                continue;
                            }
                            let wt = if mu_r <= mu0 {
                                problem.weights_omega[r] * inv_var0
                            } else {
                                problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                            };
                            let (wta2, wty) = if r < problem.phased_row_start {
                                (wt, wt * y)
                            } else {
                                let a_r = problem.row_scale(s, r);
                                let wta = wt * a_r;
                                (wta * a_r, wta * y)
                            };
                            // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `llist` entries are `< sub_k`.
                            unsafe {
                                gram_add_upper_local(gram_ptr, rhs_ptr, sub_k, llist, wta2, wty);
                            }
                        }
                        if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                            for li in 0..sub_k {
                                let row_base = li * sub_k;
                                let c0 = ws.comp_local_nz_off[li];
                                let c1 = ws.comp_local_nz_off[li + 1];
                                for &lj in &ws.comp_local_nz_col[c0..c1] {
                                    if lj > li {
                                        ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                                    }
                                }
                            }
                        } else {
                            for li in 0..sub_k {
                                for lj in (li + 1)..sub_k {
                                    ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                                }
                            }
                        }
                    }
                    run_gram_cd(
                        &ws.gram,
                        &ws.rhs,
                        sub_k,
                        &mut ws.w_s,
                        &mut ws.grad_cd,
                        &ws.comp_local_nz_off,
                        &ws.comp_local_nz_col,
                    );
                    let conv_tol = if max_irls_iters <= 2 { 1e-4 } else { 1e-6 };
                    if irls_iter + 1 < max_irls_iters {
                        let mut max_outer_delta = 0.0f64;
                        for li in 0..sub_k {
                            let d = (ws.w_s[li] - ws.w_prev[li]).abs();
                            if d > max_outer_delta {
                                max_outer_delta = d;
                            }
                        }
                        if max_outer_delta < conv_tol {
                            break;
                        }
                    }
                }
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..sub_k {
                    dst[li] = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                }
            }
        }

        ws.cand_w_prev_flat.resize(n * sub_k, 0.0);
        ws.cand_w_prev_flat.copy_from_slice(&ws.cand_w_flat);

        for (i, row_w) in w.iter().enumerate() {
            if comps[i] != target_comp {
                ws.loo_active_cnt[i] = row_w.iter().filter(|&&v| v > 1e-3).count();
            }
        }

        for s in 0..n {
            let rm_s = w[rm_idx].get(s).copied().unwrap_or(0.0) > 0.0;
            let rm_nbr = !rm_s
                && problem.aff_neighbors[s].iter().any(|&(sp, _, _)| {
                    (0..sub_k).any(|li| {
                        (ws.cand_w_prev_flat[sp * sub_k + li] - w[ws.comp_paths[li]][sp].max(0.0))
                            .abs()
                            > 0.0
                    })
                });
            if !rm_s && !rm_nbr {
                total_nb += sample_nb_cur[s];
                for &gp in &ws.comp_paths {
                    if w[gp][s] > 1e-3 {
                        ws.loo_active_cnt[gp] += 1;
                    }
                }
                continue;
            }

            let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
            let inv_alpha = problem.inv_alphas[s];
            let mu_floor = problem.mu_floors[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let sat_s = &problem.nll_sat[s];
            let comp_nb_before = if has_cache {
                ws.base_comp_sample_nb[target_comp * n + s]
            } else {
                for &r in &ws.comp_rows {
                    ws.mu[r] = 0.0;
                }
                for idx_pos in 0..ws.comp_paths_with_rm.len() {
                    let gp = ws.comp_paths_with_rm[idx_pos];
                    let wi = w[gp][s];
                    if wi > 0.0 {
                        let rs = ws.row_offsets[gp];
                        let re = ws.row_offsets[gp + 1];
                        for r_pos in rs..re {
                            let r = ws.flat_rows[r_pos];
                            ws.mu[r] += wi * problem.row_scale(s, r);
                        }
                    }
                }
                let mut nb_b = 0.0f64;
                for &r in &ws.comp_rows {
                    nb_b += evaluate_row_nb_from_mu(
                        ws.mu[r],
                        target[r],
                        r,
                        problem.phased_row_start,
                        alpha_eval,
                        inv_alpha,
                        mu_floor,
                        problem.mu_floor_ln1p[s],
                        problem.mu_floor_ln_ratio[s],
                        sat_s[r],
                        problem.weights_omega[r],
                    );
                }
                nb_b
            };

            if sub_k > 0 && !problem.aff_neighbors[s].is_empty() {
                let alpha = problem.alphas[s];
                let mu_bg = problem.mu_bgs[s];
                let mut use_inc_gram = false;
                if rm_s && use_base_gram {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let w_rm_s = w[rm_idx][s].max(0.0);
                    if w_rm_s > 0.0 {
                        let rs = ws.row_offsets[rm_idx];
                        let re = ws.row_offsets[rm_idx + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                        }
                    }
                    let mut changed_cnt = 0usize;
                    for li in 0..sub_k {
                        let gp = ws.comp_paths[li];
                        let dw = ws.cand_w_prev_flat[s * sub_k + li] - w[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            changed_cnt += 1;
                            if changed_cnt > 8 {
                                break;
                            }
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if changed_cnt <= 8 && ws.temp_rows.len() * 2 <= ws.comp_rows.len() {
                        use_inc_gram = true;
                    }
                }

                if (!rm_s || use_inc_gram) && use_base_gram {
                    for li in 0..sub_k {
                        ws.w_s[li] = ws.cand_w_prev_flat[s * sub_k + li];
                    }
                    let bg = &ws.base_gram[s * k * k..(s + 1) * k * k];
                    let br = &ws.base_rhs[s * k..(s + 1) * k];
                    if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                        for li in 0..sub_k {
                            let gpi = ws.comp_paths[li];
                            ws.rhs[li] = br[gpi];
                            let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                            let src_row = &bg[gpi * k..(gpi + 1) * k];
                            dst_row[li] = src_row[gpi];
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                dst_row[lj] = src_row[ws.comp_paths[lj]];
                            }
                        }
                    } else {
                        for li in 0..sub_k {
                            let gpi = ws.comp_paths[li];
                            ws.rhs[li] = br[gpi];
                            let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                            let src_row = &bg[gpi * k..(gpi + 1) * k];
                            for lj in 0..sub_k {
                                dst_row[lj] = src_row[ws.comp_paths[lj]];
                            }
                        }
                    }
                    if use_inc_gram {
                        let mu0 = mu_bg.max(0.25);
                        let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
                        let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                        let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.temp_rows {
                            let y = target[r];
                            let mu_r = ws.mu[r].max(0.0);
                            let (wta2, wty) =
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    (0.0, 0.0)
                                } else {
                                    let wt = if mu_r <= mu0 {
                                        problem.weights_omega[r] * inv_var0
                                    } else {
                                        problem.weights_omega[r]
                                            / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                    };
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                let ps = ws.row_path_offsets[r];
                                let pe = ws.row_path_offsets[r + 1];
                                let plist = &ws.row_paths_flat[ps..pe];
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= sub_k {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= sub_k {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..sub_k {
                        let wi = ws.cand_w_prev_flat[s * sub_k + li];
                        ws.w_s[li] = wi;
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let mid = ws.path_unphased_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }

                    let mu0 = mu_bg.max(0.25);
                    let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
                    zero_gram_rhs(
                        &mut ws.gram,
                        &mut ws.rhs,
                        sub_k,
                        &ws.comp_local_nz_off,
                        &ws.comp_local_nz_col,
                    );
                    assert!(ws.gram.len() >= sub_k * sub_k && ws.rhs.len() >= sub_k);
                    let gram_ptr = ws.gram.as_mut_ptr();
                    let rhs_ptr = ws.rhs.as_mut_ptr();
                    for r_idx in 0..ws.comp_rows.len() {
                        let r = ws.comp_rows[r_idx];
                        let llist = &ws.comp_local_row_paths
                            [ws.comp_local_row_off[r_idx]..ws.comp_local_row_off[r_idx + 1]];
                        if llist.is_empty() {
                            continue;
                        }
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                            continue;
                        }
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let (wta2, wty) = if r < problem.phased_row_start {
                            (wt, wt * y)
                        } else {
                            let a_r = problem.row_scale(s, r);
                            let wta = wt * a_r;
                            (wta * a_r, wta * y)
                        };
                        // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `llist` entries are `< sub_k`.
                        unsafe {
                            gram_add_upper_local(gram_ptr, rhs_ptr, sub_k, llist, wta2, wty);
                        }
                    }
                    if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                        for li in 0..sub_k {
                            let row_base = li * sub_k;
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                if lj > li {
                                    ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                                }
                            }
                        }
                    } else {
                        for li in 0..sub_k {
                            for lj in (li + 1)..sub_k {
                                ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                            }
                        }
                    }
                }

                for li in 0..sub_k {
                    let w_self = ws.cand_w_prev_flat[s * sub_k + li];
                    let any_aff = problem.aff_neighbors[s].iter().any(|&(sp, _, nf_ratio)| {
                        w_self.max(ws.cand_w_prev_flat[sp * sub_k + li] * nf_ratio) > 1e-4
                    });
                    if !any_aff {
                        continue;
                    }
                    let gp = ws.comp_paths[li];
                    let omega_i = if use_base_gram && ws.base_omega.len() >= n * k {
                        ws.base_omega[s * k + gp]
                    } else {
                        let rs = ws.row_offsets[gp];
                        let re = ws.row_offsets[gp + 1];
                        let mut om = 0.0f64;
                        for &r in &ws.flat_rows[rs..re] {
                            let a_r = problem.row_scale(s, r);
                            om += problem.weights_omega[r] * a_r * a_r;
                        }
                        om
                    };
                    let omega_eff = omega_i.clamp(1.0, 20.0);
                    for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                        let w_target = ws.cand_w_prev_flat[sp * sub_k + li] * nf_ratio;
                        let w_ref = 0.5 * (w_self + w_target);
                        if w_self.max(w_target) <= 1e-4 {
                            continue;
                        }
                        let m_bar = w_ref.max(mu_bg).max(0.5);
                        let v_prior = m_bar + alpha * m_bar * m_bar;
                        let lam = (2.5 * omega_eff * c_ss) / v_prior.max(1.0);
                        ws.gram[li * sub_k + li] += lam;
                        ws.rhs[li] += lam * w_target;
                    }
                }

                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                for li in 0..sub_k {
                    ws.cand_w_flat[s * sub_k + li] =
                        if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                }
            }

            let mut used_fast_nb = false;
            if use_base_gram && has_cache && ws.mu_base.len() >= n * num_rows {
                ws.comp_row_seen.resize(num_rows, 0);
                ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                if ws.comp_row_stamp == 0 {
                    ws.comp_row_seen.fill(0);
                    ws.comp_row_stamp = 1;
                }
                let cr_stamp = ws.comp_row_stamp;
                ws.temp_rows2.clear();
                let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                let w_rm_s = w[rm_idx][s].max(0.0);
                if w_rm_s > 0.0 {
                    let rs = ws.row_offsets[rm_idx];
                    let re = ws.row_offsets[rm_idx + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        if ws.comp_row_seen[r] != cr_stamp {
                            ws.comp_row_seen[r] = cr_stamp;
                            ws.temp_rows2.push(r);
                            ws.mu[r] = mu_base_s[r];
                        }
                        ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                    }
                }
                for li in 0..sub_k {
                    let wi = ws.cand_w_flat[s * sub_k + li];
                    let gp = ws.comp_paths[li];
                    if wi > 1e-3 {
                        ws.loo_active_cnt[gp] += 1;
                    }
                    let dw = wi - w[gp][s].max(0.0);
                    if dw.abs() > 0.0 {
                        let rs = ws.row_offsets[gp];
                        let re = ws.row_offsets[gp + 1];
                        for r_pos in rs..re {
                            let r = ws.flat_rows[r_pos];
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows2.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += dw * problem.row_scale(s, r);
                        }
                    }
                }
                if ws.temp_rows2.len() * 2 <= ws.comp_rows.len()
                    && ws.base_row_nb.len() >= n * num_rows
                {
                    used_fast_nb = true;
                    let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                    let mut nb_delta = 0.0f64;
                    for &r in &ws.temp_rows2 {
                        let mu_b = mu_base_s[r];
                        let mu_a = ws.mu[r].max(0.0);
                        if (mu_a - mu_b).abs() > 0.0 {
                            let nb_b = br_nb[r];
                            let nb_a = evaluate_row_nb_from_mu(
                                mu_a,
                                target[r],
                                r,
                                problem.phased_row_start,
                                alpha_eval,
                                inv_alpha,
                                mu_floor,
                                problem.mu_floor_ln1p[s],
                                problem.mu_floor_ln_ratio[s],
                                sat_s[r],
                                problem.weights_omega[r],
                            );
                            nb_delta += nb_a - nb_b;
                        }
                    }
                    total_nb += (sample_nb_cur[s] + nb_delta).max(0.0);
                }
            }
            if !used_fast_nb {
                if !(use_base_gram && has_cache && ws.mu_base.len() >= n * num_rows) {
                    for li in 0..sub_k {
                        let wi = ws.cand_w_flat[s * sub_k + li];
                        if wi > 1e-3 {
                            let gp = ws.comp_paths[li];
                            ws.loo_active_cnt[gp] += 1;
                        }
                    }
                }
                for &r in &ws.comp_rows {
                    ws.mu[r] = 0.0;
                }
                for li in 0..sub_k {
                    let wi = ws.cand_w_flat[s * sub_k + li];
                    if wi > 0.0 {
                        let gp = ws.comp_paths[li];
                        let rs = ws.row_offsets[gp];
                        let re = ws.row_offsets[gp + 1];
                        for r_pos in rs..re {
                            let r = ws.flat_rows[r_pos];
                            ws.mu[r] += wi * problem.row_scale(s, r);
                        }
                    }
                }
                let mut comp_nb_after = 0.0f64;
                for &r in &ws.comp_rows {
                    comp_nb_after += evaluate_row_nb_from_mu(
                        ws.mu[r],
                        target[r],
                        r,
                        problem.phased_row_start,
                        alpha_eval,
                        inv_alpha,
                        mu_floor,
                        problem.mu_floor_ln1p[s],
                        problem.mu_floor_ln_ratio[s],
                        sat_s[r],
                        problem.weights_omega[r],
                    );
                }
                total_nb += (sample_nb_cur[s] - comp_nb_before + comp_nb_after).max(0.0);
            }
        }
    }

    let bic_per_active = 0.15 * problem.m_eff.ln();
    let mut total_pen = 0.0f64;
    for i in 0..k {
        if i == rm_idx {
            continue;
        }
        let eff_active = (ws.loo_active_cnt[i] as f64).sqrt();
        total_pen += paths[i].pen_end + 0.35 * paths[i].struct_mdl + eff_active * bic_per_active;
    }
    total_nb + total_pen
}

/// Pre-indexes `paths` (`0..base_k`) and caches per-sample `mu_base`, `base_sample_nb`, and
/// `base_active_cnt` inside `ws` so `evaluate_insert_candidate_ws` evaluates `P U {cand}`
/// without re-indexing `0..base_k` or allocating `Vec<Vec<f64>>` on rejected candidates.
pub fn prepare_insert_base_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) {
    populate_base_components_and_nb(
        ws,
        problem,
        graph,
        paths,
        w,
        problem.has_affinity_prior,
        true,
    );
}

/// Evaluates `P U {cand}` without re-indexing `0..base_k` or allocating `Vec<Vec<f64>>`,
/// scoped strictly to the connected component(s) touched by `cand`.
/// Call `prepare_insert_base_ws` once before the candidate loop. If it returns an improved
/// `trial_j`, call `materialize_insert_w(ws, w, base_k, n)` to build `trial_w`.
pub fn evaluate_insert_candidate_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    cand: &FlowPath,
) -> (f64, f64) {
    let base_k = paths.len();
    let k = base_k + 1;
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    let n_comps = ws.base_comp_path_off.len().saturating_sub(1);

    problem.path_rows_into(graph, cand, &mut ws.cand_rows);

    let mut first_active_s = 0usize;
    if ws.mu_base.len() >= n * num_rows && ws.base_sample_nb.len() >= n {
        let mut any_sample_active = false;
        for s in 0..n {
            let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
            let alpha = problem.alphas[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let mut min_res = f64::INFINITY;
            let mut grad0 = 0.0f64;
            let mut all_target_nonpos = true;
            for &r in &ws.cand_rows {
                let y = target[r];
                if y > 0.0 {
                    all_target_nonpos = false;
                }
                let a_r = problem.row_scale(s, r);
                let m0 = mu_base_s[r];
                if a_r > 1e-6 {
                    let res = (y - m0).max(0.0) / a_r;
                    min_res = min_res.min(res);
                }
                if !(r >= problem.phased_row_start && (y <= 0.0 || m0 >= y)) {
                    let m_tilde = m0.max(mu_bg).max(0.25);
                    let var = m_tilde + alpha * m_tilde * m_tilde;
                    let wt = problem.weights_omega[r] / var.max(1e-6);
                    grad0 += wt * a_r * (y - m0);
                }
            }
            let skip = if !problem.has_affinity_prior {
                !(min_res.is_finite() && min_res > 0.0) && grad0 <= -1e-6
            } else {
                (!(min_res.is_finite() && min_res > 0.0) && grad0 <= -0.5) || all_target_nonpos
            };
            if !skip {
                any_sample_active = true;
                first_active_s = s;
                break;
            }
        }
        if !any_sample_active {
            let base_nb: f64 = ws.base_sample_nb.iter().sum();
            return (f64::INFINITY, base_nb);
        }
    }

    ws.cand_row_stamp = ws.cand_row_stamp.wrapping_add(1);
    if ws.cand_row_stamp == 0 {
        ws.row_in_cand.fill(0);
        ws.cand_row_stamp = 1;
    }
    let stamp = ws.cand_row_stamp;
    ws.row_in_cand.resize(num_rows, 0);

    ws.cand_comp_stamp_val = ws.cand_comp_stamp_val.wrapping_add(1);
    if ws.cand_comp_stamp_val == 0 {
        ws.cand_comp_stamp.fill(0);
        ws.cand_comp_stamp_val = 1;
    }
    let c_stamp = ws.cand_comp_stamp_val;
    ws.cand_comp_stamp.resize(n_comps, 0);
    ws.cand_touched_comps.clear();
    ws.temp_rows2.clear();

    for &r in &ws.cand_rows {
        ws.row_in_cand[r] = stamp;
        let c = ws.base_row_comp[r];
        if c < n_comps {
            if ws.cand_comp_stamp[c] != c_stamp {
                ws.cand_comp_stamp[c] = c_stamp;
                ws.cand_touched_comps.push(c);
            }
        } else {
            ws.temp_rows2.push(r);
        }
    }

    ws.comp_global_to_local.resize(k, usize::MAX);
    ws.comp_global_to_local.fill(usize::MAX);
    ws.comp_paths.clear();
    for &c in &ws.cand_touched_comps {
        let ps = ws.base_comp_path_off[c];
        let pe = ws.base_comp_path_off[c + 1];
        for &gp in &ws.base_comp_paths_flat[ps..pe] {
            let li = ws.comp_paths.len();
            ws.comp_global_to_local[gp] = li;
            ws.comp_paths.push(gp);
        }
    }
    let cand_li = ws.comp_paths.len();
    ws.comp_global_to_local[base_k] = cand_li;
    ws.comp_paths.push(base_k);
    let sub_k = ws.comp_paths.len();

    ws.comp_rows.clear();
    for &c in &ws.cand_touched_comps {
        let rs = ws.base_comp_row_off[c];
        let re = ws.base_comp_row_off[c + 1];
        ws.comp_rows
            .extend_from_slice(&ws.base_comp_rows_flat[rs..re]);
    }
    ws.comp_rows.extend_from_slice(&ws.temp_rows2);

    let single_full_comp = cand_li == base_k && n_comps == 1;
    let mut local_rows_ready = single_full_comp;

    ws.comp_local_nz_off.clear();
    if sub_k > 16 {
        ws.comp_local_nz_col.clear();
        ws.comp_local_nz_off.push(0);
        ws.comp_adj_stamp.resize(sub_k, 0);
        ws.comp_adj_stamp.fill(0);
        if ws.nz_offsets.len() > base_k {
            ws.swap_cand_nbrs.clear();
            for &r in &ws.cand_rows {
                let ps = ws.row_path_offsets[r];
                let pe = ws.row_path_offsets[r + 1];
                for &gq in &ws.row_paths_flat[ps..pe] {
                    let li = ws.comp_global_to_local[gq];
                    if li < cand_li && ws.comp_adj_stamp[li] != 1 {
                        ws.comp_adj_stamp[li] = 1;
                        ws.swap_cand_nbrs.push(li);
                    }
                }
            }
            for li in 0..cand_li {
                let gp = ws.comp_paths[li];
                let c0 = ws.nz_offsets[gp];
                let c1 = ws.nz_offsets[gp + 1];
                for &gq in &ws.nz_cols[c0..c1] {
                    let lj = ws.comp_global_to_local[gq];
                    if lj < cand_li {
                        ws.comp_local_nz_col.push(lj);
                    }
                }
                if ws.comp_adj_stamp[li] == 1 {
                    ws.comp_local_nz_col.push(cand_li);
                }
                ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
            }
            ws.comp_local_nz_col.extend_from_slice(&ws.swap_cand_nbrs);
            ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
        } else {
            let mut a_stamp = 1u32;
            for li in 0..sub_k {
                let r_slice: &[usize] = if li < cand_li {
                    let gp = ws.comp_paths[li];
                    &ws.flat_rows[ws.row_offsets[gp]..ws.row_offsets[gp + 1]]
                } else {
                    &ws.cand_rows
                };
                for &r in r_slice {
                    let ps = ws.row_path_offsets[r];
                    let pe = ws.row_path_offsets[r + 1];
                    for &gq in &ws.row_paths_flat[ps..pe] {
                        let lj = ws.comp_global_to_local[gq];
                        if lj < sub_k && lj != li && ws.comp_adj_stamp[lj] != a_stamp {
                            ws.comp_adj_stamp[lj] = a_stamp;
                            ws.comp_local_nz_col.push(lj);
                        }
                    }
                    if li < cand_li
                        && ws.row_in_cand[r] == stamp
                        && ws.comp_adj_stamp[cand_li] != a_stamp
                    {
                        ws.comp_adj_stamp[cand_li] = a_stamp;
                        ws.comp_local_nz_col.push(cand_li);
                    }
                }
                ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
                a_stamp = a_stamp.wrapping_add(1);
                if a_stamp == 0 {
                    ws.comp_adj_stamp.fill(0);
                    a_stamp = 1;
                }
            }
        }
    }

    ws.mu.resize(num_rows, 0.0);
    ws.gram.resize(sub_k * sub_k, 0.0);
    ws.gram.fill(0.0);
    ws.rhs.resize(sub_k, 0.0);
    ws.w_s.resize(sub_k, 0.0);
    ws.w_prev.resize(sub_k, 0.0);
    ws.cand_active_cnt.resize(sub_k, 0);
    for li in 0..cand_li {
        ws.cand_active_cnt[li] = ws.base_active_cnt[ws.comp_paths[li]];
    }
    ws.cand_active_cnt[cand_li] = 0;
    ws.cand_w_flat.resize(n * sub_k, 0.0);
    ws.cand_w_solved.resize(n, false);

    let mut total_nb = 0.0f64;

    for s in 0..n {
        if s < first_active_s {
            ws.cand_w_solved[s] = false;
            if !problem.has_affinity_prior {
                total_nb += ws.base_sample_nb[s];
            } else {
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..cand_li {
                    dst[li] = w[ws.comp_paths[li]][s].max(0.0);
                }
                dst[cand_li] = 0.0;
            }
            continue;
        }
        let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
        let alpha = problem.alphas[s];
        let mu_bg = problem.mu_bgs[s];
        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

        let mut min_res = f64::INFINITY;
        let mut grad0 = 0.0f64;
        for &r in &ws.cand_rows {
            let a_r = problem.row_scale(s, r);
            let y = target[r];
            let m0 = mu_base_s[r];
            if a_r > 1e-6 {
                let res = (y - m0).max(0.0) / a_r;
                min_res = min_res.min(res);
            }
            if !(r >= problem.phased_row_start && (y <= 0.0 || m0 >= y)) {
                let m_tilde = m0.max(mu_bg).max(0.25);
                let var = m_tilde + alpha * m_tilde * m_tilde;
                let wt = problem.weights_omega[r] / var.max(1e-6);
                grad0 += wt * a_r * (y - m0);
            }
        }

        if !problem.has_affinity_prior {
            if !(min_res.is_finite() && min_res > 0.0) && grad0 <= -1e-6 {
                ws.cand_w_solved[s] = false;
                total_nb += ws.base_sample_nb[s];
                continue;
            }
        } else if (!(min_res.is_finite() && min_res > 0.0) && grad0 <= -0.5)
            || ws.cand_rows.iter().all(|&r| target[r] <= 0.0)
        {
            ws.cand_w_solved[s] = false;
            let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            for li in 0..cand_li {
                dst[li] = w[ws.comp_paths[li]][s].max(0.0);
            }
            dst[cand_li] = 0.0;
            continue;
        }

        ws.cand_w_solved[s] = true;
        for li in 0..cand_li {
            let gp = ws.comp_paths[li];
            ws.w_s[li] = w[gp][s].max(0.0);
        }
        ws.w_s[cand_li] = 0.0;
        let init_mu_unchanged = !(min_res.is_finite() && min_res > 0.0);
        if ws.base_gram_k == base_k && base_k > 0 {
            if !init_mu_unchanged {
                ws.w_s[cand_li] = min_res;
                for &r in &ws.cand_rows {
                    ws.mu[r] = mu_base_s[r] + min_res * problem.row_scale(s, r);
                }
            } else {
                for &r in &ws.cand_rows {
                    ws.mu[r] = mu_base_s[r];
                }
            }
        } else if init_mu_unchanged {
            for &r in &ws.comp_rows {
                ws.mu[r] = mu_base_s[r];
            }
        } else {
            ws.w_s[cand_li] = min_res;
            for &r in &ws.comp_rows {
                ws.mu[r] = mu_base_s[r];
            }
            for &r in &ws.cand_rows {
                ws.mu[r] += min_res * problem.row_scale(s, r);
            }
        }

        let mu0 = mu_bg.max(0.25);
        let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
        let use_base_gram_ins = ws.base_gram_k == base_k && base_k > 0;
        for irls_iter in 0..3 {
            let mut did_inc_gram = false;
            if use_base_gram_ins {
                if irls_iter == 0 {
                    did_inc_gram = true;
                    let bg = &ws.base_gram[s * base_k * base_k..(s + 1) * base_k * base_k];
                    let br = &ws.base_rhs[s * base_k..(s + 1) * base_k];
                    if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                        ws.rhs[cand_li] = 0.0;
                        if sub_k == k && n_comps == 1 {
                            ws.rhs[..base_k].copy_from_slice(br);
                            for li in 0..base_k {
                                let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                let src_row = &bg[li * base_k..(li + 1) * base_k];
                                dst_row[li] = src_row[li];
                                let c0 = ws.comp_local_nz_off[li];
                                let c1 = ws.comp_local_nz_off[li + 1];
                                for &lj in &ws.comp_local_nz_col[c0..c1] {
                                    dst_row[lj] = if lj == cand_li { 0.0 } else { src_row[lj] };
                                }
                            }
                        } else {
                            for li in 0..cand_li {
                                let gpi = ws.comp_paths[li];
                                ws.rhs[li] = br[gpi];
                                let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                                dst_row[li] = src_row[gpi];
                                let c0 = ws.comp_local_nz_off[li];
                                let c1 = ws.comp_local_nz_off[li + 1];
                                for &lj in &ws.comp_local_nz_col[c0..c1] {
                                    dst_row[lj] = if lj == cand_li {
                                        0.0
                                    } else {
                                        src_row[ws.comp_paths[lj]]
                                    };
                                }
                            }
                        }
                        let c0 = ws.comp_local_nz_off[cand_li];
                        let c1 = ws.comp_local_nz_off[cand_li + 1];
                        ws.gram[cand_li * sub_k + cand_li] = 0.0;
                        for &lj in &ws.comp_local_nz_col[c0..c1] {
                            ws.gram[cand_li * sub_k + lj] = 0.0;
                        }
                    } else {
                        zero_gram_rhs(
                            &mut ws.gram,
                            &mut ws.rhs,
                            sub_k,
                            &ws.comp_local_nz_off,
                            &ws.comp_local_nz_col,
                        );
                        if sub_k == k && n_comps == 1 {
                            for i in 0..base_k {
                                ws.rhs[i] = br[i];
                                ws.gram[i * sub_k..i * sub_k + base_k]
                                    .copy_from_slice(&bg[i * base_k..(i + 1) * base_k]);
                            }
                        } else {
                            for li in 0..cand_li {
                                let gpi = ws.comp_paths[li];
                                ws.rhs[li] = br[gpi];
                                let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                                for lj in 0..cand_li {
                                    dst_row[lj] = src_row[ws.comp_paths[lj]];
                                }
                            }
                        }
                    }
                    let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                    let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                    for &r in &ws.cand_rows {
                        let ps = ws.row_path_offsets[r];
                        let pe = ws.row_path_offsets[r + 1];
                        let plist = &ws.row_paths_flat[ps..pe];
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        let (wta2, wty) = if r >= problem.phased_row_start
                            && (y <= 0.0 || mu_r >= y)
                        {
                            (0.0, 0.0)
                        } else {
                            let wt = if mu_r <= mu0 {
                                problem.weights_omega[r] * inv_var0
                            } else {
                                problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                            };
                            let a_r = problem.row_scale(s, r);
                            let wta = wt * a_r;
                            (wta * a_r, wta * y)
                        };
                        if !init_mu_unchanged {
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                        }
                        if wta2 != 0.0 || wty != 0.0 {
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                            for &gpi in plist {
                                let li = ws.comp_global_to_local[gpi];
                                if li < cand_li {
                                    ws.gram[li * sub_k + cand_li] += wta2;
                                    ws.gram[cand_li * sub_k + li] += wta2;
                                }
                            }
                        }
                    }
                } else {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let wc = ws.w_s[cand_li];
                    for &r in &ws.cand_rows {
                        if ws.comp_row_seen[r] != cr_stamp {
                            ws.comp_row_seen[r] = cr_stamp;
                            ws.temp_rows.push(r);
                            ws.mu[r] = mu_base_s[r] + wc * problem.row_scale(s, r);
                        }
                    }
                    let mut changed_cnt = 0usize;
                    for li in 0..cand_li {
                        let gp = ws.comp_paths[li];
                        let dw = ws.w_s[li] - w[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            changed_cnt += 1;
                            if changed_cnt > 8 {
                                break;
                            }
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if changed_cnt <= 8 && ws.temp_rows.len() * 2 <= ws.comp_rows.len() {
                        did_inc_gram = true;
                        let bg = &ws.base_gram[s * base_k * base_k..(s + 1) * base_k * base_k];
                        let br = &ws.base_rhs[s * base_k..(s + 1) * base_k];
                        if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                            ws.rhs[cand_li] = 0.0;
                            if sub_k == k && n_comps == 1 {
                                ws.rhs[..base_k].copy_from_slice(br);
                                for li in 0..base_k {
                                    let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                    let src_row = &bg[li * base_k..(li + 1) * base_k];
                                    dst_row[li] = src_row[li];
                                    let c0 = ws.comp_local_nz_off[li];
                                    let c1 = ws.comp_local_nz_off[li + 1];
                                    for &lj in &ws.comp_local_nz_col[c0..c1] {
                                        dst_row[lj] = if lj == cand_li { 0.0 } else { src_row[lj] };
                                    }
                                }
                            } else {
                                for li in 0..cand_li {
                                    let gpi = ws.comp_paths[li];
                                    ws.rhs[li] = br[gpi];
                                    let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                    let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                                    dst_row[li] = src_row[gpi];
                                    let c0 = ws.comp_local_nz_off[li];
                                    let c1 = ws.comp_local_nz_off[li + 1];
                                    for &lj in &ws.comp_local_nz_col[c0..c1] {
                                        dst_row[lj] = if lj == cand_li {
                                            0.0
                                        } else {
                                            src_row[ws.comp_paths[lj]]
                                        };
                                    }
                                }
                            }
                            let c0 = ws.comp_local_nz_off[cand_li];
                            let c1 = ws.comp_local_nz_off[cand_li + 1];
                            ws.gram[cand_li * sub_k + cand_li] = 0.0;
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                ws.gram[cand_li * sub_k + lj] = 0.0;
                            }
                        } else {
                            zero_gram_rhs(
                                &mut ws.gram,
                                &mut ws.rhs,
                                sub_k,
                                &ws.comp_local_nz_off,
                                &ws.comp_local_nz_col,
                            );
                            if sub_k == k && n_comps == 1 {
                                for i in 0..base_k {
                                    ws.rhs[i] = br[i];
                                    ws.gram[i * sub_k..i * sub_k + base_k]
                                        .copy_from_slice(&bg[i * base_k..(i + 1) * base_k]);
                                }
                            } else {
                                for li in 0..cand_li {
                                    let gpi = ws.comp_paths[li];
                                    ws.rhs[li] = br[gpi];
                                    let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                    let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                                    for lj in 0..cand_li {
                                        dst_row[lj] = src_row[ws.comp_paths[lj]];
                                    }
                                }
                            }
                        }
                        let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                        let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.temp_rows {
                            let ps = ws.row_path_offsets[r];
                            let pe = ws.row_path_offsets[r + 1];
                            let plist = &ws.row_paths_flat[ps..pe];
                            let y = target[r];
                            let mu_r = ws.mu[r].max(0.0);
                            let (wta2, wty) =
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    (0.0, 0.0)
                                } else {
                                    let wt = if mu_r <= mu0 {
                                        problem.weights_omega[r] * inv_var0
                                    } else {
                                        problem.weights_omega[r]
                                            / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                    };
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                            if ws.row_in_cand[r] == stamp && (wta2 != 0.0 || wty != 0.0) {
                                ws.rhs[cand_li] += wty;
                                ws.gram[cand_li * sub_k + cand_li] += wta2;
                                for &gpi in plist {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li < cand_li {
                                        ws.gram[li * sub_k + cand_li] += wta2;
                                        ws.gram[cand_li * sub_k + li] += wta2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !did_inc_gram {
                if irls_iter > 0 {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = ws.w_s[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let mid = ws.path_unphased_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    let wc = ws.w_s[cand_li];
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                }
                if !local_rows_ready {
                    ws.comp_local_row_off.clear();
                    ws.comp_local_row_off.reserve(ws.comp_rows.len() + 1);
                    ws.comp_local_row_off.push(0);
                    ws.comp_local_row_paths.clear();
                    for &r in &ws.comp_rows {
                        let ps = ws.row_path_offsets[r];
                        let pe = ws.row_path_offsets[r + 1];
                        let start = ws.comp_local_row_paths.len();
                        for &gpi in &ws.row_paths_flat[ps..pe] {
                            let li = ws.comp_global_to_local[gpi];
                            if li < cand_li {
                                ws.comp_local_row_paths.push(li);
                            }
                        }
                        if !ws.comp_local_row_paths[start..].is_sorted() {
                            ws.comp_local_row_paths[start..].sort_unstable();
                        }
                        ws.comp_local_row_off.push(ws.comp_local_row_paths.len());
                    }
                    local_rows_ready = true;
                }
                zero_gram_rhs(
                    &mut ws.gram,
                    &mut ws.rhs,
                    sub_k,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                    let plist = if single_full_comp {
                        let ps = ws.row_path_offsets[r];
                        let pe = ws.row_path_offsets[r + 1];
                        &ws.row_paths_flat[ps..pe]
                    } else {
                        let l0 = ws.comp_local_row_off[r_idx];
                        let l1 = ws.comp_local_row_off[r_idx + 1];
                        &ws.comp_local_row_paths[l0..l1]
                    };
                    let in_cand = ws.row_in_cand[r] == stamp;
                    if plist.is_empty() && !in_cand {
                        continue;
                    }
                    let y = target[r];
                    let mu_r = ws.mu[r];
                    if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                        continue;
                    }
                    let wt = if mu_r <= mu0 {
                        problem.weights_omega[r] * inv_var0
                    } else {
                        problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                    };
                    let a_r = problem.row_scale(s, r);
                    let wta = wt * a_r;
                    let wta2 = wta * a_r;
                    let wty = wta * y;

                    // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries + `cand_li` are `< sub_k`.
                    unsafe {
                        let gram_ptr = ws.gram.as_mut_ptr();
                        let rhs_ptr = ws.rhs.as_mut_ptr();
                        gram_add_upper_local(gram_ptr, rhs_ptr, sub_k, plist, wta2, wty);
                        if in_cand {
                            let cand_row = gram_ptr.add(cand_li * sub_k);
                            for &li in plist {
                                debug_assert!(li < cand_li);
                                *gram_ptr.add(li * sub_k + cand_li) += wta2;
                                *cand_row.add(li) += wta2;
                            }
                        }
                    }
                    if in_cand {
                        ws.rhs[cand_li] += wty;
                        ws.gram[cand_li * sub_k + cand_li] += wta2;
                    }
                }
                if sub_k > 16 && ws.comp_local_nz_off.len() > cand_li {
                    for li in 0..cand_li {
                        let row_base = li * sub_k;
                        let c0 = ws.comp_local_nz_off[li];
                        let c1 = ws.comp_local_nz_off[li + 1];
                        for &lj in &ws.comp_local_nz_col[c0..c1] {
                            if lj > li && lj < cand_li {
                                ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                            }
                        }
                    }
                } else {
                    for li in 0..cand_li {
                        for lj in (li + 1)..cand_li {
                            ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                        }
                    }
                }
            }

            ws.w_prev[..sub_k].copy_from_slice(&ws.w_s[..sub_k]);
            let outer_change = run_gram_cd(
                &ws.gram,
                &ws.rhs,
                sub_k,
                &mut ws.w_s,
                &mut ws.grad_cd,
                &ws.comp_local_nz_off,
                &ws.comp_local_nz_col,
            );

            if irls_iter < 2
                && (outer_change <= 1e-5
                    || (irls_iter == 1 && outer_change <= 1e-3)
                    || (irls_iter == 0 && ws.w_s[cand_li] < 1e-5 && outer_change < 1e-2))
            {
                break;
            }
        }

        if problem.has_affinity_prior {
            let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            for li in 0..sub_k {
                dst[li] = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
            }
        } else {
            let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            let mut any_changed = false;
            for li in 0..cand_li {
                let gp = ws.comp_paths[li];
                let wi = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                dst[li] = wi;
                let was_act = w[gp][s] > 1e-3;
                let is_act = wi > 1e-3;
                if is_act && !was_act {
                    ws.cand_active_cnt[li] += 1;
                } else if !is_act && was_act {
                    ws.cand_active_cnt[li] -= 1;
                }
                if (wi - w[gp][s].max(0.0)).abs() > 0.0 {
                    any_changed = true;
                }
            }
            let wc = if ws.w_s[cand_li] < 1e-5 {
                0.0
            } else {
                ws.w_s[cand_li]
            };
            dst[cand_li] = wc;
            if wc > 1e-3 {
                ws.cand_active_cnt[cand_li] += 1;
            }
            if wc > 0.0 {
                any_changed = true;
            }

            if !any_changed {
                total_nb += ws.base_sample_nb[s];
            } else {
                let mut used_fast_nb = false;
                if ws.mu_base.len() >= n * num_rows {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let mut changed_cnt = 0usize;
                    for li in 0..cand_li {
                        let gp = ws.comp_paths[li];
                        let dw = dst[li] - w[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            changed_cnt += 1;
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if wc > 0.0 {
                        changed_cnt += 1;
                        for &r in &ws.cand_rows {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    if changed_cnt > 0
                        && ws.temp_rows.len() * 2 <= ws.comp_rows.len()
                        && ws.base_row_nb.len() >= n * num_rows
                    {
                        used_fast_nb = true;
                        let alpha_eval = alpha.clamp(1e-4, 100.0);
                        let inv_alpha = problem.inv_alphas[s];
                        let mu_floor = problem.mu_floors[s];
                        let ln1p0 = problem.mu_floor_ln1p[s];
                        let ln_ratio0 = problem.mu_floor_ln_ratio[s];
                        let sat_s = &problem.nll_sat[s];
                        let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                        let mut nb_delta = 0.0f64;
                        for &r in &ws.temp_rows {
                            let mu_b = mu_base_s[r];
                            let mu_a = ws.mu[r].max(0.0);
                            if (mu_a - mu_b).abs() > 0.0 {
                                let nb_b = br_nb[r];
                                let nb_a = evaluate_row_nb_from_mu(
                                    mu_a,
                                    target[r],
                                    r,
                                    problem.phased_row_start,
                                    alpha_eval,
                                    inv_alpha,
                                    mu_floor,
                                    ln1p0,
                                    ln_ratio0,
                                    sat_s[r],
                                    problem.weights_omega[r],
                                );
                                nb_delta += nb_a - nb_b;
                            }
                        }
                        total_nb += (ws.base_sample_nb[s] + nb_delta).max(0.0);
                    }
                }
                if !used_fast_nb {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = dst[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    let alpha_eval = alpha.clamp(1e-4, 100.0);
                    let inv_alpha = problem.inv_alphas[s];
                    let mu_floor = problem.mu_floors[s];
                    let ln1p0 = problem.mu_floor_ln1p[s];
                    let ln_ratio0 = problem.mu_floor_ln_ratio[s];
                    let sat_s = &problem.nll_sat[s];
                    let mut comp_nb_before = 0.0f64;
                    for &c in &ws.cand_touched_comps {
                        comp_nb_before += ws.base_comp_sample_nb[c * n + s];
                    }
                    for &r in &ws.temp_rows2 {
                        comp_nb_before += evaluate_row_nb_from_mu(
                            0.0,
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            ln1p0,
                            ln_ratio0,
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    let mut comp_nb_after = 0.0f64;
                    for &r in &ws.comp_rows {
                        comp_nb_after += evaluate_row_nb_from_mu(
                            ws.mu[r],
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            ln1p0,
                            ln_ratio0,
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    total_nb += (ws.base_sample_nb[s] - comp_nb_before + comp_nb_after).max(0.0);
                }
            }
        }
    }

    if problem.has_affinity_prior {
        if !ws.cand_w_solved.iter().any(|&b| b) {
            let base_nb: f64 = ws.base_sample_nb.iter().sum();
            return (f64::INFINITY, base_nb);
        }
        if !local_rows_ready {
            ws.comp_local_row_off.clear();
            ws.comp_local_row_off.reserve(ws.comp_rows.len() + 1);
            ws.comp_local_row_off.push(0);
            ws.comp_local_row_paths.clear();
            for &r in &ws.comp_rows {
                let ps = ws.row_path_offsets[r];
                let pe = ws.row_path_offsets[r + 1];
                let start = ws.comp_local_row_paths.len();
                for &gpi in &ws.row_paths_flat[ps..pe] {
                    let li = ws.comp_global_to_local[gpi];
                    if li < cand_li {
                        ws.comp_local_row_paths.push(li);
                    }
                }
                if !ws.comp_local_row_paths[start..].is_sorted() {
                    ws.comp_local_row_paths[start..].sort_unstable();
                }
                ws.comp_local_row_off.push(ws.comp_local_row_paths.len());
            }
        }
        ws.cand_w_prev_flat.resize(n * sub_k, 0.0);
        ws.cand_w_prev_flat.copy_from_slice(&ws.cand_w_flat);
        ws.cand_active_cnt[..sub_k].fill(0);
        total_nb = 0.0;

        for s in 0..n {
            let cand_s = ws.cand_w_prev_flat[s * sub_k + cand_li] > 0.0;
            let cand_nbr = problem.aff_neighbors[s]
                .iter()
                .any(|&(sp, _, _)| ws.cand_w_prev_flat[sp * sub_k + cand_li] > 0.0);
            if !cand_s && !cand_nbr {
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..cand_li {
                    let wi = w[ws.comp_paths[li]][s].max(0.0);
                    dst[li] = wi;
                    if wi > 1e-3 {
                        ws.cand_active_cnt[li] += 1;
                    }
                }
                dst[cand_li] = 0.0;
                ws.cand_w_solved[s] = false;
                total_nb += ws.base_sample_nb[s];
                continue;
            }
            if !problem.aff_neighbors[s].is_empty() {
                let was_solved = ws.cand_w_solved[s];
                ws.cand_w_solved[s] = true;
                let alpha = problem.alphas[s];
                let mu_bg = problem.mu_bgs[s];
                let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

                let mu0 = mu_bg.max(0.25);
                let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);

                let mut use_inc_gram = false;
                if was_solved && ws.base_gram_k == base_k && base_k > 0 {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let mut changed_cnt = 0usize;
                    for li in 0..cand_li {
                        let gp = ws.comp_paths[li];
                        let dw = ws.cand_w_prev_flat[s * sub_k + li] - w[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            changed_cnt += 1;
                            if changed_cnt > 8 {
                                break;
                            }
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    let wc_prev = ws.cand_w_prev_flat[s * sub_k + cand_li];
                    if changed_cnt <= 8 {
                        for &r in &ws.cand_rows {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            if wc_prev > 0.0 {
                                ws.mu[r] += wc_prev * problem.row_scale(s, r);
                            }
                        }
                        if ws.temp_rows.len() * 2 <= ws.comp_rows.len() {
                            use_inc_gram = true;
                        }
                    }
                }

                if (!was_solved || use_inc_gram) && ws.base_gram_k == base_k && base_k > 0 {
                    for li in 0..sub_k {
                        ws.w_s[li] = ws.cand_w_prev_flat[s * sub_k + li];
                    }
                    let bg = &ws.base_gram[s * base_k * base_k..(s + 1) * base_k * base_k];
                    let br = &ws.base_rhs[s * base_k..(s + 1) * base_k];
                    if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                        ws.rhs[cand_li] = 0.0;
                        if sub_k == k && n_comps == 1 {
                            ws.rhs[..base_k].copy_from_slice(br);
                            for li in 0..base_k {
                                let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                let src_row = &bg[li * base_k..(li + 1) * base_k];
                                dst_row[li] = src_row[li];
                                let c0 = ws.comp_local_nz_off[li];
                                let c1 = ws.comp_local_nz_off[li + 1];
                                for &lj in &ws.comp_local_nz_col[c0..c1] {
                                    dst_row[lj] = if lj == cand_li { 0.0 } else { src_row[lj] };
                                }
                            }
                        } else {
                            for li in 0..cand_li {
                                let gpi = ws.comp_paths[li];
                                ws.rhs[li] = br[gpi];
                                let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                                dst_row[li] = src_row[gpi];
                                let c0 = ws.comp_local_nz_off[li];
                                let c1 = ws.comp_local_nz_off[li + 1];
                                for &lj in &ws.comp_local_nz_col[c0..c1] {
                                    dst_row[lj] = if lj == cand_li {
                                        0.0
                                    } else {
                                        src_row[ws.comp_paths[lj]]
                                    };
                                }
                            }
                        }
                        let c0 = ws.comp_local_nz_off[cand_li];
                        let c1 = ws.comp_local_nz_off[cand_li + 1];
                        ws.gram[cand_li * sub_k + cand_li] = 0.0;
                        for &lj in &ws.comp_local_nz_col[c0..c1] {
                            ws.gram[cand_li * sub_k + lj] = 0.0;
                        }
                    } else {
                        if sub_k == k && n_comps == 1 {
                            for i in 0..base_k {
                                ws.rhs[i] = br[i];
                                let dst_row = &mut ws.gram[i * sub_k..(i + 1) * sub_k];
                                dst_row[..base_k]
                                    .copy_from_slice(&bg[i * base_k..(i + 1) * base_k]);
                                dst_row[cand_li] = 0.0;
                            }
                        } else {
                            for li in 0..cand_li {
                                let gpi = ws.comp_paths[li];
                                ws.rhs[li] = br[gpi];
                                let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                                let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                                for lj in 0..cand_li {
                                    dst_row[lj] = src_row[ws.comp_paths[lj]];
                                }
                                dst_row[cand_li] = 0.0;
                            }
                        }
                        ws.rhs[cand_li] = 0.0;
                        ws.gram[cand_li * sub_k..(cand_li + 1) * sub_k].fill(0.0);
                    }

                    if !was_solved {
                        let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.cand_rows {
                            let y = target[r];
                            let mu_r = mu_base_s[r];
                            if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                continue;
                            }
                            let wt = if mu_r <= mu0 {
                                problem.weights_omega[r] * inv_var0
                            } else {
                                problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                            };
                            let a_r = problem.row_scale(s, r);
                            let wta = wt * a_r;
                            let wta2 = wta * a_r;
                            let wty = wta * y;
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                            let ps = ws.row_path_offsets[r];
                            let pe = ws.row_path_offsets[r + 1];
                            for &gpi in &ws.row_paths_flat[ps..pe] {
                                let li = ws.comp_global_to_local[gpi];
                                if li < cand_li {
                                    ws.gram[li * sub_k + cand_li] += wta2;
                                    ws.gram[cand_li * sub_k + li] += wta2;
                                }
                            }
                        }
                    } else {
                        let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                        let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.temp_rows {
                            let ps = ws.row_path_offsets[r];
                            let pe = ws.row_path_offsets[r + 1];
                            let plist = &ws.row_paths_flat[ps..pe];
                            let in_cand = ws.row_in_cand[r] == stamp;
                            let y = target[r];
                            let mu_r = ws.mu[r].max(0.0);
                            let (wta2, wty) =
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    (0.0, 0.0)
                                } else {
                                    let wt = if mu_r <= mu0 {
                                        problem.weights_omega[r] * inv_var0
                                    } else {
                                        problem.weights_omega[r]
                                            / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                    };
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                            if in_cand && (wta2 != 0.0 || wty != 0.0) {
                                ws.rhs[cand_li] += wty;
                                ws.gram[cand_li * sub_k + cand_li] += wta2;
                                for &gpi in plist {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li < cand_li {
                                        ws.gram[li * sub_k + cand_li] += wta2;
                                        ws.gram[cand_li * sub_k + li] += wta2;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = ws.cand_w_prev_flat[s * sub_k + li];
                        ws.w_s[li] = wi;
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let mid = ws.path_unphased_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    let wc_prev = ws.cand_w_prev_flat[s * sub_k + cand_li];
                    ws.w_s[cand_li] = wc_prev;
                    if wc_prev > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc_prev * problem.row_scale(s, r);
                        }
                    }

                    zero_gram_rhs(
                        &mut ws.gram,
                        &mut ws.rhs,
                        sub_k,
                        &ws.comp_local_nz_off,
                        &ws.comp_local_nz_col,
                    );
                    let single_full_comp = cand_li == base_k && n_comps == 1;
                    for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                        let plist = if single_full_comp {
                            let p_s = ws.row_path_offsets[r];
                            let p_e = ws.row_path_offsets[r + 1];
                            &ws.row_paths_flat[p_s..p_e]
                        } else {
                            let l0 = ws.comp_local_row_off[r_idx];
                            let l1 = ws.comp_local_row_off[r_idx + 1];
                            &ws.comp_local_row_paths[l0..l1]
                        };
                        let in_cand = ws.row_in_cand[r] == stamp;
                        if plist.is_empty() && !in_cand {
                            continue;
                        }
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                            continue;
                        }
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let a_r = problem.row_scale(s, r);
                        let wta = wt * a_r;
                        let wta2 = wta * a_r;
                        let wty = wta * y;
                        // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries + `cand_li` are `< sub_k`.
                        unsafe {
                            let gram_ptr = ws.gram.as_mut_ptr();
                            let rhs_ptr = ws.rhs.as_mut_ptr();
                            gram_add_upper_local(gram_ptr, rhs_ptr, sub_k, plist, wta2, wty);
                            if in_cand {
                                let cand_row = gram_ptr.add(cand_li * sub_k);
                                for &li in plist {
                                    debug_assert!(li < cand_li);
                                    *gram_ptr.add(li * sub_k + cand_li) += wta2;
                                    *cand_row.add(li) += wta2;
                                }
                            }
                        }
                        if in_cand {
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                        }
                    }
                    if sub_k > 16 && ws.comp_local_nz_off.len() > cand_li {
                        for li in 0..cand_li {
                            let row_base = li * sub_k;
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                if lj > li && lj < cand_li {
                                    ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                                }
                            }
                        }
                    } else {
                        for li in 0..cand_li {
                            for lj in (li + 1)..cand_li {
                                ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                            }
                        }
                    }
                }

                for li in 0..cand_li {
                    let w_self = ws.cand_w_prev_flat[s * sub_k + li];
                    let any_aff = problem.aff_neighbors[s].iter().any(|&(sp, _, nf_ratio)| {
                        w_self.max(ws.cand_w_prev_flat[sp * sub_k + li] * nf_ratio) > 1e-4
                    });
                    if !any_aff {
                        continue;
                    }
                    let gp = ws.comp_paths[li];
                    let omega_eff = ws.base_omega[s * base_k + gp].clamp(1.0, 20.0);
                    for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                        let w_target = ws.cand_w_prev_flat[sp * sub_k + li] * nf_ratio;
                        let w_ref = 0.5 * (w_self + w_target);
                        if w_self.max(w_target) <= 1e-4 {
                            continue;
                        }
                        let m_bar = w_ref.max(mu_bg).max(0.5);
                        let v_prior = m_bar + alpha * m_bar * m_bar;
                        let lam = (2.5 * omega_eff * c_ss) / v_prior.max(1.0);
                        ws.gram[li * sub_k + li] += lam;
                        ws.rhs[li] += lam * w_target;
                    }
                }
                {
                    let w_self = ws.cand_w_prev_flat[s * sub_k + cand_li];
                    let any_aff = problem.aff_neighbors[s].iter().any(|&(sp, _, nf_ratio)| {
                        w_self.max(ws.cand_w_prev_flat[sp * sub_k + cand_li] * nf_ratio) > 1e-4
                    });
                    if any_aff {
                        let mut omega_c = 0.0f64;
                        for &r in &ws.cand_rows {
                            let a_r = problem.row_scale(s, r);
                            omega_c += problem.weights_omega[r] * a_r * a_r;
                        }
                        let omega_eff = omega_c.clamp(1.0, 20.0);
                        for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                            let w_target = ws.cand_w_prev_flat[sp * sub_k + cand_li] * nf_ratio;
                            let w_ref = 0.5 * (w_self + w_target);
                            if w_self.max(w_target) <= 1e-4 {
                                continue;
                            }
                            let m_bar = w_ref.max(mu_bg).max(0.5);
                            let v_prior = m_bar + alpha * m_bar * m_bar;
                            let lam = (2.5 * omega_eff * c_ss) / v_prior.max(1.0);
                            ws.gram[cand_li * sub_k + cand_li] += lam;
                            ws.rhs[cand_li] += lam * w_target;
                        }
                    }
                }

                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );

                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..sub_k {
                    dst[li] = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                }
            }

            let src = &ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            let mut any_changed = false;
            for li in 0..cand_li {
                let wi = src[li];
                let gp = ws.comp_paths[li];
                if wi > 1e-3 {
                    ws.cand_active_cnt[li] += 1;
                }
                if (wi - w[gp][s].max(0.0)).abs() > 0.0 {
                    any_changed = true;
                }
            }
            let wc = src[cand_li];
            if wc > 1e-3 {
                ws.cand_active_cnt[cand_li] += 1;
            }
            if wc > 0.0 {
                any_changed = true;
            }

            if !any_changed {
                total_nb += ws.base_sample_nb[s];
            } else {
                let mut used_fast_nb = false;
                if ws.mu_base.len() >= n * num_rows {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    for li in 0..cand_li {
                        let gp = ws.comp_paths[li];
                        let dw = src[li] - w[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    if ws.temp_rows.len() * 2 <= ws.comp_rows.len()
                        && ws.base_row_nb.len() >= n * num_rows
                    {
                        used_fast_nb = true;
                        let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
                        let inv_alpha = problem.inv_alphas[s];
                        let mu_floor = problem.mu_floors[s];
                        let ln1p0 = problem.mu_floor_ln1p[s];
                        let ln_ratio0 = problem.mu_floor_ln_ratio[s];
                        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
                        let sat_s = &problem.nll_sat[s];
                        let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                        let mut nb_delta = 0.0f64;
                        for &r in &ws.temp_rows {
                            let mu_b = mu_base_s[r];
                            let mu_a = ws.mu[r].max(0.0);
                            if (mu_a - mu_b).abs() > 0.0 {
                                let nb_b = br_nb[r];
                                let nb_a = evaluate_row_nb_from_mu(
                                    mu_a,
                                    target[r],
                                    r,
                                    problem.phased_row_start,
                                    alpha_eval,
                                    inv_alpha,
                                    mu_floor,
                                    ln1p0,
                                    ln_ratio0,
                                    sat_s[r],
                                    problem.weights_omega[r],
                                );
                                nb_delta += nb_a - nb_b;
                            }
                        }
                        total_nb += (ws.base_sample_nb[s] + nb_delta).max(0.0);
                    }
                }
                if !used_fast_nb {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = src[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
                    let inv_alpha = problem.inv_alphas[s];
                    let mu_floor = problem.mu_floors[s];
                    let ln1p0 = problem.mu_floor_ln1p[s];
                    let ln_ratio0 = problem.mu_floor_ln_ratio[s];
                    let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
                    let sat_s = &problem.nll_sat[s];
                    let mut comp_nb_before = 0.0f64;
                    for &c in &ws.cand_touched_comps {
                        comp_nb_before += ws.base_comp_sample_nb[c * n + s];
                    }
                    for &r in &ws.temp_rows2 {
                        comp_nb_before += evaluate_row_nb_from_mu(
                            0.0,
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            ln1p0,
                            ln_ratio0,
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    let mut comp_nb_after = 0.0f64;
                    for &r in &ws.comp_rows {
                        comp_nb_after += evaluate_row_nb_from_mu(
                            ws.mu[r],
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            ln1p0,
                            ln_ratio0,
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    total_nb += (ws.base_sample_nb[s] - comp_nb_before + comp_nb_after).max(0.0);
                }
            }
        }
    }

    let bic_per_active = 0.15 * problem.m_eff.ln();
    let mut total_pen = cand.pen_end
        + 0.35 * cand.struct_mdl
        + (ws.cand_active_cnt[cand_li] as f64).sqrt() * bic_per_active;
    for (i, p) in paths.iter().enumerate() {
        let li = ws.comp_global_to_local[i];
        let act = if li < cand_li {
            ws.cand_active_cnt[li]
        } else {
            ws.base_active_cnt[i]
        };
        total_pen += p.pen_end + 0.35 * p.struct_mdl + (act as f64).sqrt() * bic_per_active;
    }

    (total_nb + total_pen, total_nb)
}

/// Materializes `Vec<Vec<f64>>` weights for a winning candidate evaluated by
/// `evaluate_insert_candidate_ws`.
pub fn materialize_insert_w(
    ws: &IrlsWorkspace,
    w: &[Vec<f64>],
    base_k: usize,
    n: usize,
) -> Vec<Vec<f64>> {
    let k = base_k + 1;
    let sub_k = ws.comp_paths.len();
    let cand_li = sub_k - 1;
    let mut out = vec![vec![0.0f64; n]; k];
    for (i, out_row) in out.iter_mut().enumerate().take(base_k) {
        let li = ws.comp_global_to_local[i];
        if li < cand_li {
            for (s, dst) in out_row.iter_mut().enumerate().take(n) {
                *dst = if ws.cand_w_solved[s] {
                    ws.cand_w_flat[s * sub_k + li]
                } else {
                    w[i][s].max(0.0)
                };
            }
        } else {
            for (s, dst) in out_row.iter_mut().enumerate().take(n) {
                *dst = w[i][s].max(0.0);
            }
        }
    }
    for (s, dst) in out[base_k].iter_mut().enumerate().take(n) {
        *dst = if ws.cand_w_solved[s] {
            ws.cand_w_flat[s * sub_k + cand_li]
        } else {
            0.0
        };
    }
    out
}

/// Materializes `(Vec<FlowPath>, Vec<Vec<f64>>)` for a winning `swap1` candidate evaluated by
/// `evaluate_swap1_rm_comp_ws`.
pub fn materialize_swap1_w(
    ws: &IrlsWorkspace,
    cand_paths: &[FlowPath],
    w_base: &[Vec<f64>],
    rm_idx: usize,
    n: usize,
) -> (Vec<FlowPath>, Vec<Vec<f64>>) {
    let k_all = cand_paths.len();
    let base_k = k_all - 1;
    let sub_k = ws.comp_paths.len();
    let mut out_paths = Vec::with_capacity(base_k);
    let mut out_w = Vec::with_capacity(base_k);
    for (gp, p) in cand_paths.iter().enumerate() {
        if gp == rm_idx {
            continue;
        }
        out_paths.push(p.clone());
        let li = ws.comp_global_to_local[gp];
        if li < sub_k {
            let mut row = Vec::with_capacity(n);
            for s in 0..n {
                row.push(ws.cand_w_flat[s * sub_k + li]);
            }
            out_w.push(row);
        } else {
            out_w.push(w_base[gp].clone());
        }
    }
    (out_paths, out_w)
}

/// Prepares per-candidate row/component touch metadata for `evaluate_swap1_rm_fast_ws`
/// assuming `ws` already has `base_*` populated on `(&paths, &w_base)` (via `prepare_insert_base_ws`).
pub fn prepare_swap1_cand_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    cand: &FlowPath,
) {
    let num_rows = problem.num_rows;
    let n_comps = ws.base_comp_path_off.len().saturating_sub(1);
    problem.path_rows_into(graph, cand, &mut ws.cand_rows);
    ws.cand_row_stamp = ws.cand_row_stamp.wrapping_add(1);
    if ws.cand_row_stamp == 0 {
        ws.row_in_cand.fill(0);
        ws.cand_row_stamp = 1;
    }
    let stamp = ws.cand_row_stamp;
    ws.row_in_cand.resize(num_rows, 0);

    ws.cand_comp_stamp_val = ws.cand_comp_stamp_val.wrapping_add(1);
    if ws.cand_comp_stamp_val == 0 {
        ws.cand_comp_stamp.fill(0);
        ws.cand_comp_stamp_val = 1;
    }
    let c_stamp = ws.cand_comp_stamp_val;
    ws.cand_comp_stamp.resize(n_comps, 0);
    ws.cand_touched_comps.clear();
    ws.temp_rows2.clear();

    let base_k = ws.row_offsets.len().saturating_sub(1);
    ws.swap_cand_stamp_val = ws.swap_cand_stamp_val.wrapping_add(1);
    if ws.swap_cand_stamp_val == 0 {
        ws.swap_cand_adj_stamp.fill(0);
        ws.swap_cand_stamp_val = 1;
    }
    let s_stamp = ws.swap_cand_stamp_val;
    ws.swap_cand_adj_stamp.resize(base_k, 0);
    ws.swap_cand_nbrs.clear();

    for &r in &ws.cand_rows {
        ws.row_in_cand[r] = stamp;
        let c = ws.base_row_comp[r];
        if c < n_comps {
            if ws.cand_comp_stamp[c] != c_stamp {
                ws.cand_comp_stamp[c] = c_stamp;
                ws.cand_touched_comps.push(c);
            }
        } else {
            ws.temp_rows2.push(r);
        }
        let ps = ws.row_path_offsets[r];
        let pe = ws.row_path_offsets[r + 1];
        for &gp in &ws.row_paths_flat[ps..pe] {
            if ws.swap_cand_adj_stamp[gp] != s_stamp {
                ws.swap_cand_adj_stamp[gp] = s_stamp;
                ws.swap_cand_nbrs.push(gp);
            }
        }
    }
}

/// Evaluates `paths \ {rm_idx} U {cand}` without cloning `cand_paths_buf`, re-indexing `paths`,
/// or recomputing connected components and `comp_nb_before`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_swap1_rm_fast_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    paths: &[FlowPath],
    w_base: &[Vec<f64>],
    cand: &FlowPath,
    rm_idx: usize,
) -> (f64, f64) {
    let base_k = paths.len();
    let k_all = base_k + 1;
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    let n_comps = ws.base_comp_path_off.len().saturating_sub(1);
    let comp_rm = ws.base_comps[rm_idx];
    let c_stamp = ws.cand_comp_stamp_val;
    let stamp = ws.cand_row_stamp;
    let include_rm_comp = comp_rm < n_comps && ws.cand_comp_stamp[comp_rm] != c_stamp;

    ws.comp_global_to_local.resize(k_all, usize::MAX);
    ws.comp_global_to_local.fill(usize::MAX);
    ws.comp_paths.clear();
    ws.comp_rows.clear();

    for &c in &ws.cand_touched_comps {
        let ps = ws.base_comp_path_off[c];
        let pe = ws.base_comp_path_off[c + 1];
        for &gp in &ws.base_comp_paths_flat[ps..pe] {
            if gp != rm_idx {
                let li = ws.comp_paths.len();
                ws.comp_global_to_local[gp] = li;
                ws.comp_paths.push(gp);
            }
        }
        let rs = ws.base_comp_row_off[c];
        let re = ws.base_comp_row_off[c + 1];
        ws.comp_rows
            .extend_from_slice(&ws.base_comp_rows_flat[rs..re]);
    }
    if include_rm_comp {
        let ps = ws.base_comp_path_off[comp_rm];
        let pe = ws.base_comp_path_off[comp_rm + 1];
        for &gp in &ws.base_comp_paths_flat[ps..pe] {
            if gp != rm_idx {
                let li = ws.comp_paths.len();
                ws.comp_global_to_local[gp] = li;
                ws.comp_paths.push(gp);
            }
        }
        let rs = ws.base_comp_row_off[comp_rm];
        let re = ws.base_comp_row_off[comp_rm + 1];
        ws.comp_rows
            .extend_from_slice(&ws.base_comp_rows_flat[rs..re]);
    }

    let cand_li = ws.comp_paths.len();
    ws.comp_global_to_local[base_k] = cand_li;
    ws.comp_paths.push(base_k);
    let sub_k = ws.comp_paths.len();
    ws.comp_rows.extend_from_slice(&ws.temp_rows2);

    ws.comp_local_row_off.clear();
    ws.comp_local_row_off.reserve(ws.comp_rows.len() + 1);
    ws.comp_local_row_off.push(0);
    ws.comp_local_row_paths.clear();
    for &r in &ws.comp_rows {
        let ps = ws.row_path_offsets[r];
        let pe = ws.row_path_offsets[r + 1];
        let start = ws.comp_local_row_paths.len();
        for &gpi in &ws.row_paths_flat[ps..pe] {
            let li = ws.comp_global_to_local[gpi];
            if li < cand_li {
                ws.comp_local_row_paths.push(li);
            }
        }
        if !ws.comp_local_row_paths[start..].is_sorted() {
            ws.comp_local_row_paths[start..].sort_unstable();
        }
        ws.comp_local_row_off.push(ws.comp_local_row_paths.len());
    }

    let s_stamp = ws.swap_cand_stamp_val;
    ws.comp_local_nz_off.clear();
    if sub_k > 16 {
        ws.comp_local_nz_col.clear();
        ws.comp_local_nz_off.reserve(sub_k + 1);
        ws.comp_local_nz_off.push(0);
        if ws.nz_offsets.len() > base_k {
            for li in 0..cand_li {
                let gp = ws.comp_paths[li];
                let c0 = ws.nz_offsets[gp];
                let c1 = ws.nz_offsets[gp + 1];
                for &gq in &ws.nz_cols[c0..c1] {
                    let lj = ws.comp_global_to_local[gq];
                    if lj < cand_li {
                        ws.comp_local_nz_col.push(lj);
                    }
                }
                if gp < ws.swap_cand_adj_stamp.len() && ws.swap_cand_adj_stamp[gp] == s_stamp {
                    ws.comp_local_nz_col.push(cand_li);
                }
                ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
            }
            for &gp in &ws.swap_cand_nbrs {
                let lj = ws.comp_global_to_local[gp];
                if lj < cand_li {
                    ws.comp_local_nz_col.push(lj);
                }
            }
            ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
        } else {
            ws.comp_adj_stamp.resize(sub_k, 0);
            ws.comp_adj_stamp.fill(0);
            let mut a_stamp = 1u32;
            for li in 0..sub_k {
                let r_slice: &[usize] = if li < cand_li {
                    let gp = ws.comp_paths[li];
                    &ws.flat_rows[ws.row_offsets[gp]..ws.row_offsets[gp + 1]]
                } else {
                    &ws.cand_rows
                };
                for &r in r_slice {
                    let ps = ws.row_path_offsets[r];
                    let pe = ws.row_path_offsets[r + 1];
                    for &gpj in &ws.row_paths_flat[ps..pe] {
                        let lj = ws.comp_global_to_local[gpj];
                        if lj < cand_li && lj != li && ws.comp_adj_stamp[lj] != a_stamp {
                            ws.comp_adj_stamp[lj] = a_stamp;
                            ws.comp_local_nz_col.push(lj);
                        }
                    }
                    if li < cand_li
                        && ws.row_in_cand[r] == stamp
                        && ws.comp_adj_stamp[cand_li] != a_stamp
                    {
                        ws.comp_adj_stamp[cand_li] = a_stamp;
                        ws.comp_local_nz_col.push(cand_li);
                    }
                }
                ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
                a_stamp = a_stamp.wrapping_add(1);
                if a_stamp == 0 {
                    ws.comp_adj_stamp.fill(0);
                    a_stamp = 1;
                }
            }
        }
    }

    let has_base_gram = ws.base_gram_k == base_k && base_k > 0;

    ws.mu.resize(num_rows, 0.0);
    ws.gram.resize(sub_k * sub_k, 0.0);
    ws.gram.fill(0.0);
    ws.rhs.resize(sub_k, 0.0);
    ws.w_s.resize(sub_k, 0.0);
    ws.w_prev.resize(sub_k, 0.0);
    ws.loo_active_cnt.resize(k_all, 0);
    ws.loo_active_cnt[..base_k].copy_from_slice(&ws.base_active_cnt[..base_k]);
    ws.loo_active_cnt[rm_idx] = 0;
    ws.loo_active_cnt[base_k] = 0;
    for &gp in &ws.comp_paths[..cand_li] {
        ws.loo_active_cnt[gp] = 0;
    }
    ws.cand_w_flat.resize(n * sub_k, 0.0);

    let rm_rs = ws.row_offsets[rm_idx];
    let rm_re = ws.row_offsets[rm_idx + 1];

    let mut total_nb = 0.0f64;

    if !problem.has_affinity_prior {
        for s in 0..n {
            let alpha = problem.alphas[s];
            let alpha_eval = alpha.clamp(1e-4, 100.0);
            let inv_alpha = problem.inv_alphas[s];
            let mu_floor = problem.mu_floors[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let sat_s = &problem.nll_sat[s];

            for li in 0..cand_li {
                let gp = ws.comp_paths[li];
                ws.w_s[li] = w_base[gp][s].max(0.0);
            }
            ws.w_s[cand_li] = 0.0;

            let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
            let w_rm_s = w_base[rm_idx][s].max(0.0);
            if has_base_gram {
                for &r in &ws.cand_rows {
                    ws.mu[r] = mu_base_s[r];
                }
                if w_rm_s > 0.0 {
                    for &r in &ws.flat_rows[rm_rs..rm_re] {
                        ws.mu[r] = (mu_base_s[r] - w_rm_s * problem.row_scale(s, r)).max(0.0);
                    }
                }
            } else {
                for &r in &ws.comp_rows {
                    ws.mu[r] = mu_base_s[r];
                }
                if w_rm_s > 0.0 {
                    for &r in &ws.flat_rows[rm_rs..rm_re] {
                        ws.mu[r] = (ws.mu[r] - w_rm_s * problem.row_scale(s, r)).max(0.0);
                    }
                }
            }

            let mut min_res = f64::INFINITY;
            for &r in &ws.cand_rows {
                let a_r = problem.row_scale(s, r);
                if a_r > 1e-6 {
                    let res = (target[r] - ws.mu[r]).max(0.0) / a_r;
                    min_res = min_res.min(res);
                }
            }

            let init_mu_unchanged = !(min_res.is_finite() && min_res > 0.0);
            if !init_mu_unchanged {
                ws.w_s[cand_li] = min_res;
                for &r in &ws.cand_rows {
                    ws.mu[r] += min_res * problem.row_scale(s, r);
                }
            }

            let mu0 = mu_bg.max(0.25);
            let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
            for irls_iter in 0..3 {
                ws.w_prev[..sub_k].copy_from_slice(&ws.w_s[..sub_k]);
                if irls_iter == 0 && has_base_gram {
                    let bg = &ws.base_gram[s * base_k * base_k..(s + 1) * base_k * base_k];
                    let br = &ws.base_rhs[s * base_k..(s + 1) * base_k];
                    if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                        for li in 0..cand_li {
                            let gpi = ws.comp_paths[li];
                            ws.rhs[li] = br[gpi];
                            let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                            let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                            dst_row[li] = src_row[gpi];
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                dst_row[lj] = if lj == cand_li {
                                    0.0
                                } else {
                                    src_row[ws.comp_paths[lj]]
                                };
                            }
                        }
                        ws.rhs[cand_li] = 0.0;
                        let c0 = ws.comp_local_nz_off[cand_li];
                        let c1 = ws.comp_local_nz_off[cand_li + 1];
                        ws.gram[cand_li * sub_k + cand_li] = 0.0;
                        for &lj in &ws.comp_local_nz_col[c0..c1] {
                            ws.gram[cand_li * sub_k + lj] = 0.0;
                        }
                    } else {
                        for li in 0..cand_li {
                            let gpi = ws.comp_paths[li];
                            ws.rhs[li] = br[gpi];
                            let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                            let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                            for lj in 0..cand_li {
                                dst_row[lj] = src_row[ws.comp_paths[lj]];
                            }
                            dst_row[cand_li] = 0.0;
                        }
                        ws.rhs[cand_li] = 0.0;
                        ws.gram[cand_li * sub_k..(cand_li + 1) * sub_k].fill(0.0);
                    }

                    let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                    let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                    if w_rm_s > 0.0 {
                        for &r in &ws.flat_rows[rm_rs..rm_re] {
                            if ws.row_in_cand[r] == stamp {
                                continue;
                            }
                            let y = target[r];
                            let mu_r = ws.mu[r];
                            let (wta2, wty) =
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    (0.0, 0.0)
                                } else {
                                    let wt = if mu_r <= mu0 {
                                        problem.weights_omega[r] * inv_var0
                                    } else {
                                        problem.weights_omega[r]
                                            / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                    };
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                let ps = ws.row_path_offsets[r];
                                let pe = ws.row_path_offsets[r + 1];
                                let plist = &ws.row_paths_flat[ps..pe];
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                        }
                    }
                    for &r in &ws.cand_rows {
                        let ps = ws.row_path_offsets[r];
                        let pe = ws.row_path_offsets[r + 1];
                        let plist = &ws.row_paths_flat[ps..pe];
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        let (wta2, wty) = if r >= problem.phased_row_start
                            && (y <= 0.0 || mu_r >= y)
                        {
                            (0.0, 0.0)
                        } else {
                            let wt = if mu_r <= mu0 {
                                problem.weights_omega[r] * inv_var0
                            } else {
                                problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                            };
                            let a_r = problem.row_scale(s, r);
                            let wta = wt * a_r;
                            (wta * a_r, wta * y)
                        };
                        if w_rm_s > 0.0 || !init_mu_unchanged {
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                        }
                        if wta2 != 0.0 || wty != 0.0 {
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                            for &gpi in plist {
                                let li = ws.comp_global_to_local[gpi];
                                if li < cand_li {
                                    ws.gram[li * sub_k + cand_li] += wta2;
                                    ws.gram[cand_li * sub_k + li] += wta2;
                                }
                            }
                        }
                    }
                } else {
                    zero_gram_rhs(
                        &mut ws.gram,
                        &mut ws.rhs,
                        sub_k,
                        &ws.comp_local_nz_off,
                        &ws.comp_local_nz_col,
                    );
                    for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                        let l0 = ws.comp_local_row_off[r_idx];
                        let l1 = ws.comp_local_row_off[r_idx + 1];
                        let plist = &ws.comp_local_row_paths[l0..l1];
                        let in_cand = ws.row_in_cand[r] == stamp;
                        if plist.is_empty() && !in_cand {
                            continue;
                        }
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                            continue;
                        }
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let a_r = problem.row_scale(s, r);
                        let wta = wt * a_r;
                        let wta2 = wta * a_r;
                        let wty = wta * y;
                        // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries + `cand_li` are `< sub_k`.
                        unsafe {
                            let gram_ptr = ws.gram.as_mut_ptr();
                            let rhs_ptr = ws.rhs.as_mut_ptr();
                            gram_add_upper_local(gram_ptr, rhs_ptr, sub_k, plist, wta2, wty);
                            if in_cand {
                                let cand_row = gram_ptr.add(cand_li * sub_k);
                                for &li in plist {
                                    debug_assert!(li < cand_li);
                                    *gram_ptr.add(li * sub_k + cand_li) += wta2;
                                    *cand_row.add(li) += wta2;
                                }
                            }
                        }
                        if in_cand {
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                        }
                    }
                    if sub_k > 16 && ws.comp_local_nz_off.len() > cand_li {
                        for li in 0..cand_li {
                            let row_base = li * sub_k;
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                if lj > li && lj < cand_li {
                                    ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                                }
                            }
                        }
                    } else {
                        for li in 0..cand_li {
                            for lj in (li + 1)..cand_li {
                                ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                            }
                        }
                    }
                }
                let outer_change = run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                if irls_iter < 2 {
                    if outer_change <= 1e-7 {
                        break;
                    }
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = ws.w_s[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let mid = ws.path_unphased_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    let wc = ws.w_s[cand_li];
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                }
            }

            let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            let mut any_changed = w_rm_s > 0.0;
            for li in 0..cand_li {
                let wi = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                dst[li] = wi;
                let gp = ws.comp_paths[li];
                if wi > 1e-3 {
                    ws.loo_active_cnt[gp] += 1;
                }
                if (wi - w_base[gp][s].max(0.0)).abs() > 0.0 {
                    any_changed = true;
                }
            }
            let wc = if ws.w_s[cand_li] < 1e-5 {
                0.0
            } else {
                ws.w_s[cand_li]
            };
            dst[cand_li] = wc;
            if wc > 1e-3 {
                ws.loo_active_cnt[base_k] += 1;
            }
            if wc > 0.0 {
                any_changed = true;
            }

            if !any_changed {
                total_nb += ws.base_sample_nb[s];
            } else {
                let mut used_fast_nb = false;
                if ws.mu_base.len() >= n * num_rows {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    for li in 0..cand_li {
                        let gp = ws.comp_paths[li];
                        let dw = dst[li] - w_base[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if w_rm_s > 0.0 {
                        for &r in &ws.flat_rows[rm_rs..rm_re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                        }
                    }
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    if ws.temp_rows.len() * 2 <= ws.comp_rows.len()
                        && ws.base_row_nb.len() >= n * num_rows
                    {
                        used_fast_nb = true;
                        let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                        let mut nb_delta = 0.0f64;
                        for &r in &ws.temp_rows {
                            let mu_b = mu_base_s[r];
                            let mu_a = ws.mu[r].max(0.0);
                            if (mu_a - mu_b).abs() > 0.0 {
                                let nb_b = br_nb[r];
                                let nb_a = evaluate_row_nb_from_mu(
                                    mu_a,
                                    target[r],
                                    r,
                                    problem.phased_row_start,
                                    alpha_eval,
                                    inv_alpha,
                                    mu_floor,
                                    problem.mu_floor_ln1p[s],
                                    problem.mu_floor_ln_ratio[s],
                                    sat_s[r],
                                    problem.weights_omega[r],
                                );
                                nb_delta += nb_a - nb_b;
                            }
                        }
                        total_nb += (ws.base_sample_nb[s] + nb_delta).max(0.0);
                    }
                }
                if !used_fast_nb {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = dst[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    let mut comp_nb_before = 0.0f64;
                    for &c in &ws.cand_touched_comps {
                        comp_nb_before += ws.base_comp_sample_nb[c * n + s];
                    }
                    if include_rm_comp {
                        comp_nb_before += ws.base_comp_sample_nb[comp_rm * n + s];
                    }
                    for &r in &ws.temp_rows2 {
                        comp_nb_before += evaluate_row_nb_from_mu(
                            0.0,
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            problem.mu_floor_ln1p[s],
                            problem.mu_floor_ln_ratio[s],
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    let mut comp_nb_after = 0.0f64;
                    for &r in &ws.comp_rows {
                        comp_nb_after += evaluate_row_nb_from_mu(
                            ws.mu[r],
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            problem.mu_floor_ln1p[s],
                            problem.mu_floor_ln_ratio[s],
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    total_nb += (ws.base_sample_nb[s] - comp_nb_before + comp_nb_after).max(0.0);
                }
            }
        }
    } else {
        for s in 0..n {
            let alpha = problem.alphas[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

            if w_base[rm_idx][s] <= 0.0 && ws.cand_rows.iter().all(|&r| target[r] <= 0.0) {
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..cand_li {
                    dst[li] = w_base[ws.comp_paths[li]][s].max(0.0);
                }
                dst[cand_li] = 0.0;
                continue;
            }

            for li in 0..cand_li {
                let gp = ws.comp_paths[li];
                ws.w_s[li] = w_base[gp][s].max(0.0);
            }
            ws.w_s[cand_li] = 0.0;

            let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
            let w_rm_s = w_base[rm_idx][s].max(0.0);
            if has_base_gram {
                for &r in &ws.cand_rows {
                    ws.mu[r] = mu_base_s[r];
                }
                if w_rm_s > 0.0 {
                    for &r in &ws.flat_rows[rm_rs..rm_re] {
                        ws.mu[r] = (mu_base_s[r] - w_rm_s * problem.row_scale(s, r)).max(0.0);
                    }
                }
            } else {
                for &r in &ws.comp_rows {
                    ws.mu[r] = mu_base_s[r];
                }
                if w_rm_s > 0.0 {
                    for &r in &ws.flat_rows[rm_rs..rm_re] {
                        ws.mu[r] = (ws.mu[r] - w_rm_s * problem.row_scale(s, r)).max(0.0);
                    }
                }
            }
            let mut min_res = f64::INFINITY;
            for &r in &ws.cand_rows {
                let a_r = problem.row_scale(s, r);
                if a_r > 1e-6 {
                    let res = (target[r] - ws.mu[r]).max(0.0) / a_r;
                    min_res = min_res.min(res);
                }
            }
            let init_mu_unchanged = !(min_res.is_finite() && min_res > 0.0);
            if !init_mu_unchanged {
                ws.w_s[cand_li] = min_res;
                for &r in &ws.cand_rows {
                    ws.mu[r] += min_res * problem.row_scale(s, r);
                }
            }

            let mu0 = mu_bg.max(0.25);
            let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
            for irls_iter in 0..3 {
                ws.w_prev[..sub_k].copy_from_slice(&ws.w_s[..sub_k]);
                if irls_iter == 0 && has_base_gram {
                    let bg = &ws.base_gram[s * base_k * base_k..(s + 1) * base_k * base_k];
                    let br = &ws.base_rhs[s * base_k..(s + 1) * base_k];
                    if sub_k > 16 && ws.comp_local_nz_off.len() > sub_k {
                        for li in 0..cand_li {
                            let gpi = ws.comp_paths[li];
                            ws.rhs[li] = br[gpi];
                            let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                            let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                            dst_row[li] = src_row[gpi];
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                dst_row[lj] = if lj == cand_li {
                                    0.0
                                } else {
                                    src_row[ws.comp_paths[lj]]
                                };
                            }
                        }
                        ws.rhs[cand_li] = 0.0;
                        let c0 = ws.comp_local_nz_off[cand_li];
                        let c1 = ws.comp_local_nz_off[cand_li + 1];
                        ws.gram[cand_li * sub_k + cand_li] = 0.0;
                        for &lj in &ws.comp_local_nz_col[c0..c1] {
                            ws.gram[cand_li * sub_k + lj] = 0.0;
                        }
                    } else {
                        for li in 0..cand_li {
                            let gpi = ws.comp_paths[li];
                            ws.rhs[li] = br[gpi];
                            let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                            let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                            for lj in 0..cand_li {
                                dst_row[lj] = src_row[ws.comp_paths[lj]];
                            }
                            dst_row[cand_li] = 0.0;
                        }
                        ws.rhs[cand_li] = 0.0;
                        ws.gram[cand_li * sub_k..(cand_li + 1) * sub_k].fill(0.0);
                    }

                    let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                    let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                    if w_rm_s > 0.0 {
                        for &r in &ws.flat_rows[rm_rs..rm_re] {
                            if ws.row_in_cand[r] == stamp {
                                continue;
                            }
                            let y = target[r];
                            let mu_r = ws.mu[r];
                            let (wta2, wty) =
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    (0.0, 0.0)
                                } else {
                                    let wt = if mu_r <= mu0 {
                                        problem.weights_omega[r] * inv_var0
                                    } else {
                                        problem.weights_omega[r]
                                            / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                    };
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                let ps = ws.row_path_offsets[r];
                                let pe = ws.row_path_offsets[r + 1];
                                let plist = &ws.row_paths_flat[ps..pe];
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                        }
                    }
                    for &r in &ws.cand_rows {
                        let ps = ws.row_path_offsets[r];
                        let pe = ws.row_path_offsets[r + 1];
                        let plist = &ws.row_paths_flat[ps..pe];
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        let (wta2, wty) = if r >= problem.phased_row_start
                            && (y <= 0.0 || mu_r >= y)
                        {
                            (0.0, 0.0)
                        } else {
                            let wt = if mu_r <= mu0 {
                                problem.weights_omega[r] * inv_var0
                            } else {
                                problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                            };
                            let a_r = problem.row_scale(s, r);
                            let wta = wt * a_r;
                            (wta * a_r, wta * y)
                        };
                        if w_rm_s > 0.0 || !init_mu_unchanged {
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                        }
                        if wta2 != 0.0 || wty != 0.0 {
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                            for &gpi in plist {
                                let li = ws.comp_global_to_local[gpi];
                                if li < cand_li {
                                    ws.gram[li * sub_k + cand_li] += wta2;
                                    ws.gram[cand_li * sub_k + li] += wta2;
                                }
                            }
                        }
                    }
                } else {
                    zero_gram_rhs(
                        &mut ws.gram,
                        &mut ws.rhs,
                        sub_k,
                        &ws.comp_local_nz_off,
                        &ws.comp_local_nz_col,
                    );
                    for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                        let l0 = ws.comp_local_row_off[r_idx];
                        let l1 = ws.comp_local_row_off[r_idx + 1];
                        let plist = &ws.comp_local_row_paths[l0..l1];
                        let in_cand = ws.row_in_cand[r] == stamp;
                        if plist.is_empty() && !in_cand {
                            continue;
                        }
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                            continue;
                        }
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let a_r = problem.row_scale(s, r);
                        let wta = wt * a_r;
                        let wta2 = wta * a_r;
                        let wty = wta * y;
                        // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries + `cand_li` are `< sub_k`.
                        unsafe {
                            let gram_ptr = ws.gram.as_mut_ptr();
                            let rhs_ptr = ws.rhs.as_mut_ptr();
                            gram_add_upper_local(gram_ptr, rhs_ptr, sub_k, plist, wta2, wty);
                            if in_cand {
                                let cand_row = gram_ptr.add(cand_li * sub_k);
                                for &li in plist {
                                    debug_assert!(li < cand_li);
                                    *gram_ptr.add(li * sub_k + cand_li) += wta2;
                                    *cand_row.add(li) += wta2;
                                }
                            }
                        }
                        if in_cand {
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                        }
                    }
                    if sub_k > 16 && ws.comp_local_nz_off.len() > cand_li {
                        for li in 0..cand_li {
                            let row_base = li * sub_k;
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                if lj > li && lj < cand_li {
                                    ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                                }
                            }
                        }
                    } else {
                        for li in 0..cand_li {
                            for lj in (li + 1)..cand_li {
                                ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                            }
                        }
                    }
                }
                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                if irls_iter < 2 {
                    let mut max_outer_delta = 0.0f64;
                    for li in 0..sub_k {
                        let d = (ws.w_s[li] - ws.w_prev[li]).abs();
                        if d > max_outer_delta {
                            max_outer_delta = d;
                        }
                    }
                    if max_outer_delta < 1e-6 {
                        break;
                    }
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = ws.w_s[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let mid = ws.path_unphased_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    let wc = ws.w_s[cand_li];
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                }
            }
            let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            for li in 0..sub_k {
                dst[li] = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
            }
        }

        ws.cand_w_prev_flat.resize(n * sub_k, 0.0);
        ws.cand_w_prev_flat.copy_from_slice(&ws.cand_w_flat);

        for s in 0..n {
            let rm_s = w_base[rm_idx][s] > 0.0;
            let cand_s = ws.cand_w_prev_flat[s * sub_k + cand_li] > 0.0;
            let nbr_active = problem.aff_neighbors[s].iter().any(|&(sp, _, _)| {
                w_base[rm_idx][sp] > 0.0 || ws.cand_w_prev_flat[sp * sub_k + cand_li] > 0.0
            });
            if !rm_s && !cand_s && !nbr_active {
                total_nb += ws.base_sample_nb[s];
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..cand_li {
                    let gp = ws.comp_paths[li];
                    let wi = w_base[gp][s].max(0.0);
                    dst[li] = wi;
                    if wi > 1e-3 {
                        ws.loo_active_cnt[gp] += 1;
                    }
                }
                dst[cand_li] = 0.0;
                continue;
            }

            let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
            let inv_alpha = problem.inv_alphas[s];
            let mu_floor = problem.mu_floors[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let sat_s = &problem.nll_sat[s];

            if !problem.aff_neighbors[s].is_empty() {
                let alpha = problem.alphas[s];
                let mu_bg = problem.mu_bgs[s];
                let wc_prev = ws.cand_w_prev_flat[s * sub_k + cand_li];
                let mu0 = mu_bg.max(0.25);
                let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);

                let same_as_base = !rm_s
                    && wc_prev == 0.0
                    && ws.base_gram_k == base_k
                    && base_k > 0
                    && (0..cand_li).all(|li| {
                        ws.cand_w_prev_flat[s * sub_k + li] == w_base[ws.comp_paths[li]][s].max(0.0)
                    });

                let mut use_inc_gram = false;
                if !same_as_base && has_base_gram {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let w_rm_s = w_base[rm_idx][s].max(0.0);
                    if w_rm_s > 0.0 {
                        for &r in &ws.flat_rows[rm_rs..rm_re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                        }
                    }
                    let mut changed_cnt = 0usize;
                    for li in 0..cand_li {
                        let gp = ws.comp_paths[li];
                        let dw = ws.cand_w_prev_flat[s * sub_k + li] - w_base[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            changed_cnt += 1;
                            if changed_cnt > 8 {
                                break;
                            }
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if changed_cnt <= 8 {
                        for &r in &ws.cand_rows {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            if wc_prev > 0.0 {
                                ws.mu[r] += wc_prev * problem.row_scale(s, r);
                            }
                        }
                        if ws.temp_rows.len() * 2 <= ws.comp_rows.len() {
                            use_inc_gram = true;
                        }
                    }
                }

                if (same_as_base || use_inc_gram) && has_base_gram {
                    for li in 0..sub_k {
                        ws.w_s[li] = ws.cand_w_prev_flat[s * sub_k + li];
                    }
                    let bg = &ws.base_gram[s * base_k * base_k..(s + 1) * base_k * base_k];
                    let br = &ws.base_rhs[s * base_k..(s + 1) * base_k];
                    for li in 0..cand_li {
                        let gpi = ws.comp_paths[li];
                        ws.rhs[li] = br[gpi];
                        let dst_row = &mut ws.gram[li * sub_k..(li + 1) * sub_k];
                        let src_row = &bg[gpi * base_k..(gpi + 1) * base_k];
                        for lj in 0..cand_li {
                            dst_row[lj] = src_row[ws.comp_paths[lj]];
                        }
                        dst_row[cand_li] = 0.0;
                    }
                    ws.rhs[cand_li] = 0.0;
                    ws.gram[cand_li * sub_k..(cand_li + 1) * sub_k].fill(0.0);

                    if same_as_base {
                        let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.cand_rows {
                            let y = target[r];
                            let mu_r = mu_base_s[r];
                            if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                continue;
                            }
                            let wt = if mu_r <= mu0 {
                                problem.weights_omega[r] * inv_var0
                            } else {
                                problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                            };
                            let a_r = problem.row_scale(s, r);
                            let wta = wt * a_r;
                            let wta2 = wta * a_r;
                            let wty = wta * y;
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                            let ps = ws.row_path_offsets[r];
                            let pe = ws.row_path_offsets[r + 1];
                            for &gpi in &ws.row_paths_flat[ps..pe] {
                                let li = ws.comp_global_to_local[gpi];
                                if li < cand_li {
                                    ws.gram[li * sub_k + cand_li] += wta2;
                                    ws.gram[cand_li * sub_k + li] += wta2;
                                }
                            }
                        }
                    } else {
                        let bw2 = &ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
                        let bwy = &ws.base_row_wty[s * num_rows..(s + 1) * num_rows];
                        for &r in &ws.temp_rows {
                            let ps = ws.row_path_offsets[r];
                            let pe = ws.row_path_offsets[r + 1];
                            let plist = &ws.row_paths_flat[ps..pe];
                            let in_cand = ws.row_in_cand[r] == stamp;
                            let y = target[r];
                            let mu_r = ws.mu[r].max(0.0);
                            let (wta2, wty) =
                                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                                    (0.0, 0.0)
                                } else {
                                    let wt = if mu_r <= mu0 {
                                        problem.weights_omega[r] * inv_var0
                                    } else {
                                        problem.weights_omega[r]
                                            / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                                    };
                                    let a_r = problem.row_scale(s, r);
                                    let wta = wt * a_r;
                                    (wta * a_r, wta * y)
                                };
                            let d_wta2 = wta2 - bw2[r];
                            let d_wty = wty - bwy[r];
                            if d_wta2 != 0.0 || d_wty != 0.0 {
                                for (a_idx, &gpi) in plist.iter().enumerate() {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li >= cand_li {
                                        continue;
                                    }
                                    ws.rhs[li] += d_wty;
                                    ws.gram[li * sub_k + li] += d_wta2;
                                    for &gpj in &plist[a_idx + 1..] {
                                        let lj = ws.comp_global_to_local[gpj];
                                        if lj >= cand_li {
                                            continue;
                                        }
                                        ws.gram[li * sub_k + lj] += d_wta2;
                                        ws.gram[lj * sub_k + li] += d_wta2;
                                    }
                                }
                            }
                            if in_cand && (wta2 != 0.0 || wty != 0.0) {
                                ws.rhs[cand_li] += wty;
                                ws.gram[cand_li * sub_k + cand_li] += wta2;
                                for &gpi in plist {
                                    let li = ws.comp_global_to_local[gpi];
                                    if li < cand_li {
                                        ws.gram[li * sub_k + cand_li] += wta2;
                                        ws.gram[cand_li * sub_k + li] += wta2;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = ws.cand_w_prev_flat[s * sub_k + li];
                        ws.w_s[li] = wi;
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let mid = ws.path_unphased_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..mid] {
                                ws.mu[r] += wi;
                            }
                            for &r in &ws.flat_rows[mid..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    ws.w_s[cand_li] = wc_prev;
                    if wc_prev > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc_prev * problem.row_scale(s, r);
                        }
                    }
                    zero_gram_rhs(
                        &mut ws.gram,
                        &mut ws.rhs,
                        sub_k,
                        &ws.comp_local_nz_off,
                        &ws.comp_local_nz_col,
                    );
                    for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                        let l0 = ws.comp_local_row_off[r_idx];
                        let l1 = ws.comp_local_row_off[r_idx + 1];
                        let plist = &ws.comp_local_row_paths[l0..l1];
                        let in_cand = ws.row_in_cand[r] == stamp;
                        if plist.is_empty() && !in_cand {
                            continue;
                        }
                        let y = target[r];
                        let mu_r = ws.mu[r];
                        if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                            continue;
                        }
                        let wt = if mu_r <= mu0 {
                            problem.weights_omega[r] * inv_var0
                        } else {
                            problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                        };
                        let a_r = problem.row_scale(s, r);
                        let wta = wt * a_r;
                        let wta2 = wta * a_r;
                        let wty = wta * y;
                        // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries + `cand_li` are `< sub_k`.
                        unsafe {
                            let gram_ptr = ws.gram.as_mut_ptr();
                            let rhs_ptr = ws.rhs.as_mut_ptr();
                            gram_add_upper_local(gram_ptr, rhs_ptr, sub_k, plist, wta2, wty);
                            if in_cand {
                                let cand_row = gram_ptr.add(cand_li * sub_k);
                                for &li in plist {
                                    debug_assert!(li < cand_li);
                                    *gram_ptr.add(li * sub_k + cand_li) += wta2;
                                    *cand_row.add(li) += wta2;
                                }
                            }
                        }
                        if in_cand {
                            ws.rhs[cand_li] += wty;
                            ws.gram[cand_li * sub_k + cand_li] += wta2;
                        }
                    }
                    if sub_k > 16 && ws.comp_local_nz_off.len() > cand_li {
                        for li in 0..cand_li {
                            let row_base = li * sub_k;
                            let c0 = ws.comp_local_nz_off[li];
                            let c1 = ws.comp_local_nz_off[li + 1];
                            for &lj in &ws.comp_local_nz_col[c0..c1] {
                                if lj > li && lj < cand_li {
                                    ws.gram[lj * sub_k + li] = ws.gram[row_base + lj];
                                }
                            }
                        }
                    } else {
                        for li in 0..cand_li {
                            for lj in (li + 1)..cand_li {
                                ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                            }
                        }
                    }
                }
                for li in 0..sub_k {
                    let w_self = ws.cand_w_prev_flat[s * sub_k + li];
                    let any_aff = problem.aff_neighbors[s].iter().any(|&(sp, _, nf_ratio)| {
                        w_self.max(ws.cand_w_prev_flat[sp * sub_k + li] * nf_ratio) > 1e-4
                    });
                    if !any_aff {
                        continue;
                    }
                    let omega_i = if li < cand_li {
                        ws.base_omega[s * base_k + ws.comp_paths[li]]
                    } else {
                        let mut om = 0.0f64;
                        for &r in &ws.cand_rows {
                            let a_r = problem.row_scale(s, r);
                            om += problem.weights_omega[r] * a_r * a_r;
                        }
                        om
                    };
                    let omega_eff = omega_i.clamp(1.0, 20.0);
                    for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                        let w_target = ws.cand_w_prev_flat[sp * sub_k + li] * nf_ratio;
                        let w_ref = 0.5 * (w_self + w_target);
                        if w_self.max(w_target) <= 1e-4 {
                            continue;
                        }
                        let m_bar = w_ref.max(mu_bg).max(0.5);
                        let v_prior = m_bar + alpha * m_bar * m_bar;
                        let lam = (2.5 * omega_eff * c_ss) / v_prior.max(1.0);
                        ws.gram[li * sub_k + li] += lam;
                        ws.rhs[li] += lam * w_target;
                    }
                }
                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                for li in 0..sub_k {
                    ws.cand_w_flat[s * sub_k + li] =
                        if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                }
            }

            let mut any_changed = w_base[rm_idx][s] > 0.0;
            for li in 0..cand_li {
                let wi = ws.cand_w_flat[s * sub_k + li];
                let gp = ws.comp_paths[li];
                if wi > 1e-3 {
                    ws.loo_active_cnt[gp] += 1;
                }
                if (wi - w_base[gp][s].max(0.0)).abs() > 0.0 {
                    any_changed = true;
                }
            }
            let wc = ws.cand_w_flat[s * sub_k + cand_li];
            if wc > 1e-3 {
                ws.loo_active_cnt[base_k] += 1;
            }
            if wc > 0.0 {
                any_changed = true;
            }

            if !any_changed {
                total_nb += ws.base_sample_nb[s];
            } else {
                let mut used_fast_nb = false;
                if ws.mu_base.len() >= n * num_rows {
                    ws.comp_row_seen.resize(num_rows, 0);
                    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                    if ws.comp_row_stamp == 0 {
                        ws.comp_row_seen.fill(0);
                        ws.comp_row_stamp = 1;
                    }
                    let cr_stamp = ws.comp_row_stamp;
                    ws.temp_rows.clear();
                    let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                    let w_rm_s = w_base[rm_idx][s].max(0.0);
                    for li in 0..cand_li {
                        let gp = ws.comp_paths[li];
                        let dw = ws.cand_w_flat[s * sub_k + li] - w_base[gp][s].max(0.0);
                        if dw.abs() > 0.0 {
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                if ws.comp_row_seen[r] != cr_stamp {
                                    ws.comp_row_seen[r] = cr_stamp;
                                    ws.temp_rows.push(r);
                                    ws.mu[r] = mu_base_s[r];
                                }
                                ws.mu[r] += dw * problem.row_scale(s, r);
                            }
                        }
                    }
                    if w_rm_s > 0.0 {
                        for &r in &ws.flat_rows[rm_rs..rm_re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] -= w_rm_s * problem.row_scale(s, r);
                        }
                    }
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    if ws.temp_rows.len() * 2 <= ws.comp_rows.len()
                        && ws.base_row_nb.len() >= n * num_rows
                    {
                        used_fast_nb = true;
                        let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                        let mut nb_delta = 0.0f64;
                        for &r in &ws.temp_rows {
                            let mu_b = mu_base_s[r];
                            let mu_a = ws.mu[r].max(0.0);
                            if (mu_a - mu_b).abs() > 0.0 {
                                let nb_b = br_nb[r];
                                let nb_a = evaluate_row_nb_from_mu(
                                    mu_a,
                                    target[r],
                                    r,
                                    problem.phased_row_start,
                                    alpha_eval,
                                    inv_alpha,
                                    mu_floor,
                                    problem.mu_floor_ln1p[s],
                                    problem.mu_floor_ln_ratio[s],
                                    sat_s[r],
                                    problem.weights_omega[r],
                                );
                                nb_delta += nb_a - nb_b;
                            }
                        }
                        total_nb += (ws.base_sample_nb[s] + nb_delta).max(0.0);
                    }
                }
                if !used_fast_nb {
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..cand_li {
                        let wi = ws.cand_w_flat[s * sub_k + li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                    if wc > 0.0 {
                        for &r in &ws.cand_rows {
                            ws.mu[r] += wc * problem.row_scale(s, r);
                        }
                    }
                    let mut comp_nb_before = 0.0f64;
                    for &c in &ws.cand_touched_comps {
                        comp_nb_before += ws.base_comp_sample_nb[c * n + s];
                    }
                    if include_rm_comp {
                        comp_nb_before += ws.base_comp_sample_nb[comp_rm * n + s];
                    }
                    for &r in &ws.temp_rows2 {
                        comp_nb_before += evaluate_row_nb_from_mu(
                            0.0,
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            problem.mu_floor_ln1p[s],
                            problem.mu_floor_ln_ratio[s],
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    let mut comp_nb_after = 0.0f64;
                    for &r in &ws.comp_rows {
                        comp_nb_after += evaluate_row_nb_from_mu(
                            ws.mu[r],
                            target[r],
                            r,
                            problem.phased_row_start,
                            alpha_eval,
                            inv_alpha,
                            mu_floor,
                            problem.mu_floor_ln1p[s],
                            problem.mu_floor_ln_ratio[s],
                            sat_s[r],
                            problem.weights_omega[r],
                        );
                    }
                    total_nb += (ws.base_sample_nb[s] - comp_nb_before + comp_nb_after).max(0.0);
                }
            }
        }
    }

    let bic_per_active = 0.15 * problem.m_eff.ln();
    let mut total_pen = 0.0f64;
    for (i, p) in paths.iter().enumerate() {
        if i == rm_idx {
            continue;
        }
        let eff_active = (ws.loo_active_cnt[i] as f64).sqrt();
        total_pen += p.pen_end + 0.35 * p.struct_mdl + eff_active * bic_per_active;
    }
    let eff_active_cand = (ws.loo_active_cnt[base_k] as f64).sqrt();
    total_pen += cand.pen_end + 0.35 * cand.struct_mdl + eff_active_cand * bic_per_active;
    (total_nb + total_pen, total_nb)
}

/// Materializes `(Vec<FlowPath>, Vec<Vec<f64>>)` for a winning `swap1` candidate evaluated by
/// `evaluate_swap1_rm_fast_ws`.
pub fn materialize_swap1_fast_w(
    ws: &IrlsWorkspace,
    paths: &[FlowPath],
    w_base: &[Vec<f64>],
    cand: &FlowPath,
    rm_idx: usize,
    n: usize,
) -> (Vec<FlowPath>, Vec<Vec<f64>>) {
    let base_k = paths.len();
    let sub_k = ws.comp_paths.len();
    let cand_li = sub_k - 1;
    let mut out_paths = Vec::with_capacity(base_k);
    let mut out_w = Vec::with_capacity(base_k);
    for (gp, p) in paths.iter().enumerate() {
        if gp == rm_idx {
            continue;
        }
        out_paths.push(p.clone());
        let li = ws.comp_global_to_local[gp];
        if li < cand_li {
            let mut row = Vec::with_capacity(n);
            for s in 0..n {
                row.push(ws.cand_w_flat[s * sub_k + li]);
            }
            out_w.push(row);
        } else {
            out_w.push(w_base[gp].clone());
        }
    }
    out_paths.push(cand.clone());
    let mut cand_row = Vec::with_capacity(n);
    for s in 0..n {
        cand_row.push(ws.cand_w_flat[s * sub_k + cand_li]);
    }
    out_w.push(cand_row);
    (out_paths, out_w)
}

/// Computes connected-component IDs for `0..k` inside `IrlsWorkspace` (already indexed).
pub fn compute_path_components_ws(ws: &IrlsWorkspace, k: usize, num_rows: usize) -> Vec<usize> {
    let mut comp = vec![usize::MAX; k];
    let mut queue = Vec::with_capacity(k);
    let mut row_seen = vec![false; num_rows];
    let mut cur_comp = 0usize;
    for start in 0..k {
        if comp[start] != usize::MAX {
            continue;
        }
        comp[start] = cur_comp;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let p = queue[head];
            head += 1;
            let rs = ws.row_offsets[p];
            let re = ws.row_offsets[p + 1];
            for &r in &ws.flat_rows[rs..re] {
                if row_seen[r] {
                    continue;
                }
                row_seen[r] = true;
                let ps = ws.row_path_offsets[r];
                let pe = ws.row_path_offsets[r + 1];
                for &q in &ws.row_paths_flat[ps..pe] {
                    if comp[q] == usize::MAX {
                        comp[q] = cur_comp;
                        queue.push(q);
                    }
                }
            }
        }
        cur_comp += 1;
    }
    comp
}

/// Zero-reindex component-masked `swap1` evaluator: expects `ws` to ALREADY have `cand_paths`
/// (`paths` at `0..base_k`, `cand` at `base_k`) indexed, and solves `(cand_paths \ {rm_idx})`
/// solving ONLY the union of connected components containing `rm_idx` and `cand`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_swap1_rm_comp_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    cand_paths: &[FlowPath],
    w_base: &[Vec<f64>],
    rm_idx: usize,
    sample_nb_base: &[f64],
    comps: &[usize],
) -> (f64, f64) {
    let k_all = cand_paths.len();
    let base_k = k_all - 1;
    let n = problem.n_samples;
    let num_rows = problem.num_rows;

    let comp_rm = comps[rm_idx];
    let comp_cand = comps[base_k];

    ws.comp_paths.clear();
    ws.comp_paths_with_rm.clear();
    ws.comp_global_to_local.resize(k_all, usize::MAX);
    ws.comp_global_to_local.fill(usize::MAX);
    for (i, &c) in comps.iter().enumerate().take(k_all) {
        if c == comp_rm || c == comp_cand {
            ws.comp_paths_with_rm.push(i);
            if i != rm_idx {
                let li = ws.comp_paths.len();
                ws.comp_global_to_local[i] = li;
                ws.comp_paths.push(i);
            }
        }
    }

    let sub_k = ws.comp_paths.len();
    if sub_k == 0 {
        return evaluate_objective_parts_indexed(ws, problem, cand_paths, w_base);
    }
    let cand_li = sub_k - 1;

    ws.comp_rows.clear();
    ws.adj_stamp.resize(k_all, 0);
    ws.cand_row_stamp = ws.cand_row_stamp.wrapping_add(1).max(1);
    let r_stamp = ws.cand_row_stamp;
    ws.row_in_cand.resize(num_rows, 0);
    for &gp in &ws.comp_paths_with_rm {
        let rs = ws.row_offsets[gp];
        let re = ws.row_offsets[gp + 1];
        for &r in &ws.flat_rows[rs..re] {
            if ws.row_in_cand[r] != r_stamp {
                ws.row_in_cand[r] = r_stamp;
                ws.comp_rows.push(r);
            }
        }
    }
    if ws.comp_rows.is_empty() {
        return evaluate_objective_parts_indexed(ws, problem, cand_paths, w_base);
    }

    ws.comp_local_row_off.clear();
    ws.comp_local_row_off.reserve(ws.comp_rows.len() + 1);
    ws.comp_local_row_off.push(0);
    ws.comp_local_row_paths.clear();
    for &r in &ws.comp_rows {
        let ps = ws.row_path_offsets[r];
        let pe = ws.row_path_offsets[r + 1];
        let start = ws.comp_local_row_paths.len();
        for &gpi in &ws.row_paths_flat[ps..pe] {
            let li = ws.comp_global_to_local[gpi];
            if li < sub_k {
                ws.comp_local_row_paths.push(li);
            }
        }
        if !ws.comp_local_row_paths[start..].is_sorted() {
            ws.comp_local_row_paths[start..].sort_unstable();
        }
        ws.comp_local_row_off.push(ws.comp_local_row_paths.len());
    }

    ws.comp_local_nz_off.clear();
    if sub_k > 16 {
        ws.comp_local_nz_col.clear();
        ws.comp_local_nz_off.reserve(sub_k + 1);
        ws.comp_local_nz_off.push(0);
        let mut adj_stamp = 0u32;
        for li in 0..sub_k {
            let gpi = ws.comp_paths[li];
            adj_stamp = adj_stamp.wrapping_add(1).max(1);
            ws.adj_stamp[li] = adj_stamp;
            let rs = ws.row_offsets[gpi];
            let re = ws.row_offsets[gpi + 1];
            for &r in &ws.flat_rows[rs..re] {
                let ps = ws.row_path_offsets[r];
                let pe = ws.row_path_offsets[r + 1];
                for &gpj in &ws.row_paths_flat[ps..pe] {
                    let lj = ws.comp_global_to_local[gpj];
                    if lj < sub_k && ws.adj_stamp[lj] != adj_stamp {
                        ws.adj_stamp[lj] = adj_stamp;
                        ws.comp_local_nz_col.push(lj);
                    }
                }
            }
            ws.comp_local_nz_off.push(ws.comp_local_nz_col.len());
        }
    }

    ws.mu.resize(num_rows, 0.0);
    ws.gram.resize(sub_k * sub_k, 0.0);
    ws.gram.fill(0.0);
    ws.rhs.resize(sub_k, 0.0);
    ws.w_s.resize(sub_k, 0.0);
    ws.w_prev.resize(sub_k, 0.0);
    ws.loo_active_cnt.resize(k_all, 0);
    ws.loo_active_cnt.fill(0);
    ws.cand_w_flat.resize(n * sub_k, 0.0);

    let cand_rs = ws.row_offsets[base_k];
    let cand_re = ws.row_offsets[base_k + 1];

    let mut total_nb = 0.0f64;

    if !problem.has_affinity_prior {
        for s in 0..n {
            let alpha = problem.alphas[s];
            let alpha_eval = alpha.clamp(1e-4, 100.0);
            let inv_alpha = problem.inv_alphas[s];
            let mu_floor = problem.mu_floors[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let sat_s = &problem.nll_sat[s];

            for &r in &ws.comp_rows {
                ws.mu[r] = 0.0;
            }
            for &gp in &ws.comp_paths_with_rm {
                let wi = if gp < base_k { w_base[gp][s] } else { 0.0 };
                if wi > 0.0 {
                    let rs = ws.row_offsets[gp];
                    let re = ws.row_offsets[gp + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            let mut comp_nb_before = 0.0f64;
            for &r in &ws.comp_rows {
                comp_nb_before += evaluate_row_nb_from_mu(
                    ws.mu[r],
                    target[r],
                    r,
                    problem.phased_row_start,
                    alpha_eval,
                    inv_alpha,
                    mu_floor,
                    problem.mu_floor_ln1p[s],
                    problem.mu_floor_ln_ratio[s],
                    sat_s[r],
                    problem.weights_omega[r],
                );
            }

            for li in 0..cand_li {
                let gp = ws.comp_paths[li];
                ws.w_s[li] = w_base[gp][s].max(0.0);
            }
            ws.w_s[cand_li] = 0.0;
            for &r in &ws.comp_rows {
                ws.mu[r] = 0.0;
            }
            for li in 0..cand_li {
                let wi = ws.w_s[li];
                if wi > 0.0 {
                    let gp = ws.comp_paths[li];
                    let rs = ws.row_offsets[gp];
                    let re = ws.row_offsets[gp + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            let mut min_res = f64::INFINITY;
            for &r in &ws.flat_rows[cand_rs..cand_re] {
                let a_r = problem.row_scale(s, r);
                if a_r > 1e-6 {
                    let res = (target[r] - ws.mu[r]).max(0.0) / a_r;
                    min_res = min_res.min(res);
                }
            }
            if min_res.is_finite() && min_res > 0.0 {
                ws.w_s[cand_li] = min_res;
                for &r in &ws.flat_rows[cand_rs..cand_re] {
                    ws.mu[r] += min_res * problem.row_scale(s, r);
                }
            }

            for irls_iter in 0..3 {
                ws.w_prev[..sub_k].copy_from_slice(&ws.w_s[..sub_k]);
                ws.gram.fill(0.0);
                ws.rhs.fill(0.0);
                for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                    let l0 = ws.comp_local_row_off[r_idx];
                    let l1 = ws.comp_local_row_off[r_idx + 1];
                    let plist = &ws.comp_local_row_paths[l0..l1];
                    if plist.is_empty() {
                        continue;
                    }
                    let y = target[r];
                    if r >= problem.phased_row_start && (y <= 0.0 || ws.mu[r] >= y) {
                        continue;
                    }
                    let m_tilde = ws.mu[r].max(mu_bg).max(0.25);
                    let var = m_tilde + alpha * m_tilde * m_tilde;
                    let wt = problem.weights_omega[r] / var.max(1e-6);
                    let a_r = problem.row_scale(s, r);
                    let wta = wt * a_r;
                    let wta2 = wta * a_r;
                    let wty = wta * y;
                    // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries are `< sub_k`.
                    unsafe {
                        gram_add_upper_local(
                            ws.gram.as_mut_ptr(),
                            ws.rhs.as_mut_ptr(),
                            sub_k,
                            plist,
                            wta2,
                            wty,
                        );
                    }
                }
                for li in 0..sub_k {
                    for lj in (li + 1)..sub_k {
                        ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                    }
                }
                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                if irls_iter < 2 {
                    let mut max_outer_delta = 0.0f64;
                    for li in 0..sub_k {
                        let d = (ws.w_s[li] - ws.w_prev[li]).abs();
                        if d > max_outer_delta {
                            max_outer_delta = d;
                        }
                    }
                    if max_outer_delta < 1e-6 {
                        break;
                    }
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..sub_k {
                        let wi = ws.w_s[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                }
            }

            for i in 0..base_k {
                if comps[i] != comp_rm && comps[i] != comp_cand && w_base[i][s] > 1e-3 {
                    ws.loo_active_cnt[i] += 1;
                }
            }
            for &r in &ws.comp_rows {
                ws.mu[r] = 0.0;
            }
            let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            for li in 0..sub_k {
                let wi = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                dst[li] = wi;
                let gp = ws.comp_paths[li];
                if wi > 1e-3 {
                    ws.loo_active_cnt[gp] += 1;
                }
                if wi > 0.0 {
                    let rs = ws.row_offsets[gp];
                    let re = ws.row_offsets[gp + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            let mut comp_nb_after = 0.0f64;
            for &r in &ws.comp_rows {
                comp_nb_after += evaluate_row_nb_from_mu(
                    ws.mu[r],
                    target[r],
                    r,
                    problem.phased_row_start,
                    alpha_eval,
                    inv_alpha,
                    mu_floor,
                    problem.mu_floor_ln1p[s],
                    problem.mu_floor_ln_ratio[s],
                    sat_s[r],
                    problem.weights_omega[r],
                );
            }
            total_nb += (sample_nb_base[s] - comp_nb_before + comp_nb_after).max(0.0);
        }
    } else {
        for s in 0..n {
            let alpha = problem.alphas[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

            if w_base[rm_idx][s] <= 0.0
                && ws.flat_rows[cand_rs..cand_re]
                    .iter()
                    .all(|&r| target[r] <= 0.0)
            {
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..cand_li {
                    dst[li] = w_base[ws.comp_paths[li]][s].max(0.0);
                }
                dst[cand_li] = 0.0;
                continue;
            }

            for li in 0..cand_li {
                let gp = ws.comp_paths[li];
                ws.w_s[li] = w_base[gp][s].max(0.0);
            }
            ws.w_s[cand_li] = 0.0;
            for &r in &ws.comp_rows {
                ws.mu[r] = 0.0;
            }
            for li in 0..cand_li {
                let wi = ws.w_s[li];
                if wi > 0.0 {
                    let gp = ws.comp_paths[li];
                    let rs = ws.row_offsets[gp];
                    let re = ws.row_offsets[gp + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            let mut min_res = f64::INFINITY;
            for &r in &ws.flat_rows[cand_rs..cand_re] {
                let a_r = problem.row_scale(s, r);
                if a_r > 1e-6 {
                    let res = (target[r] - ws.mu[r]).max(0.0) / a_r;
                    min_res = min_res.min(res);
                }
            }
            if min_res.is_finite() && min_res > 0.0 {
                ws.w_s[cand_li] = min_res;
                for &r in &ws.flat_rows[cand_rs..cand_re] {
                    ws.mu[r] += min_res * problem.row_scale(s, r);
                }
            }

            for irls_iter in 0..3 {
                ws.w_prev[..sub_k].copy_from_slice(&ws.w_s[..sub_k]);
                ws.gram.fill(0.0);
                ws.rhs.fill(0.0);
                for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                    let l0 = ws.comp_local_row_off[r_idx];
                    let l1 = ws.comp_local_row_off[r_idx + 1];
                    let plist = &ws.comp_local_row_paths[l0..l1];
                    if plist.is_empty() {
                        continue;
                    }
                    let y = target[r];
                    if r >= problem.phased_row_start && (y <= 0.0 || ws.mu[r] >= y) {
                        continue;
                    }
                    let m_tilde = ws.mu[r].max(mu_bg).max(0.25);
                    let var = m_tilde + alpha * m_tilde * m_tilde;
                    let wt = problem.weights_omega[r] / var.max(1e-6);
                    let a_r = problem.row_scale(s, r);
                    let wta = wt * a_r;
                    let wta2 = wta * a_r;
                    let wty = wta * y;
                    // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries are `< sub_k`.
                    unsafe {
                        gram_add_upper_local(
                            ws.gram.as_mut_ptr(),
                            ws.rhs.as_mut_ptr(),
                            sub_k,
                            plist,
                            wta2,
                            wty,
                        );
                    }
                }
                for li in 0..sub_k {
                    for lj in (li + 1)..sub_k {
                        ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                    }
                }
                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                if irls_iter < 2 {
                    let mut max_outer_delta = 0.0f64;
                    for li in 0..sub_k {
                        let d = (ws.w_s[li] - ws.w_prev[li]).abs();
                        if d > max_outer_delta {
                            max_outer_delta = d;
                        }
                    }
                    if max_outer_delta < 1e-6 {
                        break;
                    }
                    for &r in &ws.comp_rows {
                        ws.mu[r] = 0.0;
                    }
                    for li in 0..sub_k {
                        let wi = ws.w_s[li];
                        if wi > 0.0 {
                            let gp = ws.comp_paths[li];
                            let rs = ws.row_offsets[gp];
                            let re = ws.row_offsets[gp + 1];
                            for &r in &ws.flat_rows[rs..re] {
                                ws.mu[r] += wi * problem.row_scale(s, r);
                            }
                        }
                    }
                }
            }
            let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            for li in 0..sub_k {
                dst[li] = if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
            }
        }

        ws.cand_w_prev_flat.resize(n * sub_k, 0.0);
        ws.cand_w_prev_flat.copy_from_slice(&ws.cand_w_flat);

        for s in 0..n {
            let rm_s = w_base[rm_idx][s] > 0.0;
            let cand_s = ws.cand_w_prev_flat[s * sub_k + cand_li] > 0.0;
            let nbr_active = problem.aff_neighbors[s].iter().any(|&(sp, _, _)| {
                w_base[rm_idx][sp] > 0.0 || ws.cand_w_prev_flat[sp * sub_k + cand_li] > 0.0
            });
            if !rm_s && !cand_s && !nbr_active {
                total_nb += sample_nb_base[s];
                for i in 0..base_k {
                    if i != rm_idx && w_base[i][s] > 1e-3 {
                        ws.loo_active_cnt[i] += 1;
                    }
                }
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for li in 0..cand_li {
                    dst[li] = w_base[ws.comp_paths[li]][s].max(0.0);
                }
                dst[cand_li] = 0.0;
                continue;
            }

            for i in 0..base_k {
                if comps[i] != comp_rm && comps[i] != comp_cand && w_base[i][s] > 1e-3 {
                    ws.loo_active_cnt[i] += 1;
                }
            }

            let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
            let inv_alpha = problem.inv_alphas[s];
            let mu_floor = problem.mu_floors[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let sat_s = &problem.nll_sat[s];
            for &r in &ws.comp_rows {
                ws.mu[r] = 0.0;
            }
            for &gp in &ws.comp_paths_with_rm {
                let wi = if gp < base_k { w_base[gp][s] } else { 0.0 };
                if wi > 0.0 {
                    let rs = ws.row_offsets[gp];
                    let re = ws.row_offsets[gp + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            let mut comp_nb_before = 0.0f64;
            for &r in &ws.comp_rows {
                comp_nb_before += evaluate_row_nb_from_mu(
                    ws.mu[r],
                    target[r],
                    r,
                    problem.phased_row_start,
                    alpha_eval,
                    inv_alpha,
                    mu_floor,
                    problem.mu_floor_ln1p[s],
                    problem.mu_floor_ln_ratio[s],
                    sat_s[r],
                    problem.weights_omega[r],
                );
            }

            if !problem.aff_neighbors[s].is_empty() {
                let alpha = problem.alphas[s];
                let mu_bg = problem.mu_bgs[s];
                for &r in &ws.comp_rows {
                    ws.mu[r] = 0.0;
                }
                for li in 0..sub_k {
                    let wi = ws.cand_w_prev_flat[s * sub_k + li];
                    ws.w_s[li] = wi;
                    if wi > 0.0 {
                        let gp = ws.comp_paths[li];
                        let rs = ws.row_offsets[gp];
                        let re = ws.row_offsets[gp + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            ws.mu[r] += wi * problem.row_scale(s, r);
                        }
                    }
                }
                ws.gram.fill(0.0);
                ws.rhs.fill(0.0);
                for (r_idx, &r) in ws.comp_rows.iter().enumerate() {
                    let l0 = ws.comp_local_row_off[r_idx];
                    let l1 = ws.comp_local_row_off[r_idx + 1];
                    let plist = &ws.comp_local_row_paths[l0..l1];
                    if plist.is_empty() {
                        continue;
                    }
                    let y = target[r];
                    if r >= problem.phased_row_start && (y <= 0.0 || ws.mu[r] >= y) {
                        continue;
                    }
                    let m_tilde = ws.mu[r].max(mu_bg).max(0.25);
                    let var = m_tilde + alpha * m_tilde * m_tilde;
                    let wt = problem.weights_omega[r] / var.max(1e-6);
                    let a_r = problem.row_scale(s, r);
                    let wta = wt * a_r;
                    let wta2 = wta * a_r;
                    let wty = wta * y;
                    // SAFETY: `ws.gram.len() >= sub_k * sub_k`, `ws.rhs.len() >= sub_k`, and `plist` entries are `< sub_k`.
                    unsafe {
                        gram_add_upper_local(
                            ws.gram.as_mut_ptr(),
                            ws.rhs.as_mut_ptr(),
                            sub_k,
                            plist,
                            wta2,
                            wty,
                        );
                    }
                }
                for li in 0..sub_k {
                    for lj in (li + 1)..sub_k {
                        ws.gram[lj * sub_k + li] = ws.gram[li * sub_k + lj];
                    }
                }
                for li in 0..sub_k {
                    let gp = ws.comp_paths[li];
                    let rs = ws.row_offsets[gp];
                    let re = ws.row_offsets[gp + 1];
                    let mut omega_i = 0.0f64;
                    for &r in &ws.flat_rows[rs..re] {
                        let a_r = problem.row_scale(s, r);
                        omega_i += problem.weights_omega[r] * a_r * a_r;
                    }
                    let omega_eff = omega_i.clamp(1.0, 20.0);
                    let w_self = ws.cand_w_prev_flat[s * sub_k + li];
                    for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                        let w_target = ws.cand_w_prev_flat[sp * sub_k + li] * nf_ratio;
                        let w_ref = 0.5 * (w_self + w_target);
                        if w_self.max(w_target) <= 1e-4 {
                            continue;
                        }
                        let m_bar = w_ref.max(mu_bg).max(0.5);
                        let v_prior = m_bar + alpha * m_bar * m_bar;
                        let lam = (2.5 * omega_eff * c_ss) / v_prior.max(1.0);
                        ws.gram[li * sub_k + li] += lam;
                        ws.rhs[li] += lam * w_target;
                    }
                }
                run_gram_cd(
                    &ws.gram,
                    &ws.rhs,
                    sub_k,
                    &mut ws.w_s,
                    &mut ws.grad_cd,
                    &ws.comp_local_nz_off,
                    &ws.comp_local_nz_col,
                );
                for li in 0..sub_k {
                    ws.cand_w_flat[s * sub_k + li] =
                        if ws.w_s[li] < 1e-5 { 0.0 } else { ws.w_s[li] };
                }
            }

            for &r in &ws.comp_rows {
                ws.mu[r] = 0.0;
            }
            for li in 0..sub_k {
                let wi = ws.cand_w_flat[s * sub_k + li];
                if wi > 1e-3 {
                    let gp = ws.comp_paths[li];
                    ws.loo_active_cnt[gp] += 1;
                }
                if wi > 0.0 {
                    let gp = ws.comp_paths[li];
                    let rs = ws.row_offsets[gp];
                    let re = ws.row_offsets[gp + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
            let mut comp_nb_after = 0.0f64;
            for &r in &ws.comp_rows {
                comp_nb_after += evaluate_row_nb_from_mu(
                    ws.mu[r],
                    target[r],
                    r,
                    problem.phased_row_start,
                    alpha_eval,
                    inv_alpha,
                    mu_floor,
                    problem.mu_floor_ln1p[s],
                    problem.mu_floor_ln_ratio[s],
                    sat_s[r],
                    problem.weights_omega[r],
                );
            }
            total_nb += (sample_nb_base[s] - comp_nb_before + comp_nb_after).max(0.0);
        }
    }

    let bic_per_active = 0.15 * problem.m_eff.ln();
    let mut total_pen = 0.0f64;
    for (i, p) in cand_paths.iter().enumerate() {
        if i == rm_idx {
            continue;
        }
        let eff_active = (ws.loo_active_cnt[i] as f64).sqrt();
        total_pen += p.pen_end + 0.35 * p.struct_mdl + eff_active * bic_per_active;
    }
    (total_nb + total_pen, total_nb)
}

/// Precomputes connected components, per-component path/row lists, and per-component sample NB
/// deviance inside `ws` for both `prepare_insert_base_ws` and `prepare_cert_base_ws`.
fn populate_base_components_and_nb(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    compute_omega: bool,
    cache_gram: bool,
) {
    let base_k = paths.len();
    let num_rows = problem.num_rows;
    ws.index_paths(problem, graph, paths);
    let comps = compute_path_components_ws(ws, base_k, num_rows);
    populate_base_components_from_indexed(ws, problem, paths, w, &comps, compute_omega, cache_gram);
    ws.base_comps = comps;
}

fn populate_base_components_from_indexed(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    comps: &[usize],
    compute_omega: bool,
    cache_gram: bool,
) {
    let base_k = paths.len();
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    let n_comps = comps.iter().copied().max().map(|m| m + 1).unwrap_or(0);

    ws.base_row_comp.resize(num_rows, usize::MAX);
    ws.base_row_comp.fill(usize::MAX);
    for (i, &c) in comps.iter().enumerate().take(base_k) {
        let rs = ws.row_offsets[i];
        let re = ws.row_offsets[i + 1];
        for &r in &ws.flat_rows[rs..re] {
            ws.base_row_comp[r] = c;
        }
    }

    // Build base_comp_paths_flat CSR
    let mut path_cnt = vec![0usize; n_comps];
    for &c in comps {
        if c < n_comps {
            path_cnt[c] += 1;
        }
    }
    ws.base_comp_path_off.resize(n_comps + 1, 0);
    let mut acc = 0usize;
    for c in 0..n_comps {
        ws.base_comp_path_off[c] = acc;
        acc += path_cnt[c];
    }
    ws.base_comp_path_off[n_comps] = acc;
    ws.base_comp_paths_flat.resize(acc, 0);
    let mut p_cur = ws.base_comp_path_off[..n_comps].to_vec();
    for (i, &c) in comps.iter().enumerate().take(base_k) {
        if c < n_comps {
            ws.base_comp_paths_flat[p_cur[c]] = i;
            p_cur[c] += 1;
        }
    }

    // Build base_comp_rows_flat CSR
    let mut row_cnt = vec![0usize; n_comps];
    for &c in &ws.base_row_comp {
        if c < n_comps {
            row_cnt[c] += 1;
        }
    }
    ws.base_comp_row_off.resize(n_comps + 1, 0);
    let mut r_acc = 0usize;
    for c in 0..n_comps {
        ws.base_comp_row_off[c] = r_acc;
        r_acc += row_cnt[c];
    }
    ws.base_comp_row_off[n_comps] = r_acc;
    ws.base_comp_rows_flat.resize(r_acc, 0);
    let mut r_cur = ws.base_comp_row_off[..n_comps].to_vec();
    for (r, &c) in ws.base_row_comp.iter().enumerate() {
        if c < n_comps {
            ws.base_comp_rows_flat[r_cur[c]] = r;
            r_cur[c] += 1;
        }
    }

    ws.mu_base.resize(n * num_rows, 0.0);
    ws.mu_base.fill(0.0);
    ws.base_sample_nb.resize(n, 0.0);
    ws.base_row_nb.resize(n * num_rows, 0.0);
    ws.base_comp_sample_nb.resize(n_comps * n, 0.0);
    ws.base_comp_sample_nb.fill(0.0);
    ws.base_active_cnt.resize(base_k, 0);
    ws.base_active_cnt.fill(0);
    if compute_omega {
        ws.base_omega.resize(n * base_k, 0.0);
    }

    for s in 0..n {
        let mu_s = &mut ws.mu_base[s * num_rows..(s + 1) * num_rows];
        for i in 0..base_k {
            let wi = w[i][s].max(0.0);
            if wi > 1e-3 {
                ws.base_active_cnt[i] += 1;
            }
            if compute_omega {
                let mut om = 0.0f64;
                let rs = ws.row_offsets[i];
                let re = ws.row_offsets[i + 1];
                for &r in &ws.flat_rows[rs..re] {
                    let a_r = problem.row_scale(s, r);
                    om += problem.weights_omega[r] * a_r * a_r;
                    if wi > 0.0 {
                        mu_s[r] += wi * a_r;
                    }
                }
                ws.base_omega[s * base_k + i] = om;
            } else if wi > 0.0 {
                let rs = ws.row_offsets[i];
                let re = ws.row_offsets[i + 1];
                for &r in &ws.flat_rows[rs..re] {
                    mu_s[r] += wi * problem.row_scale(s, r);
                }
            }
        }
        let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
        let inv_alpha = problem.inv_alphas[s];
        let mu_floor = problem.mu_floors[s];
        let ln1p0 = problem.mu_floor_ln1p[s];
        let ln_ratio0 = problem.mu_floor_ln_ratio[s];
        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
        let sat_s = &problem.nll_sat[s];
        let br_nb = &mut ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
        let mut s_total = 0.0f64;
        for c in 0..n_comps {
            let mut c_nb = 0.0f64;
            let rs = ws.base_comp_row_off[c];
            let re = ws.base_comp_row_off[c + 1];
            for &r in &ws.base_comp_rows_flat[rs..re] {
                let r_nb = evaluate_row_nb_from_mu(
                    mu_s[r],
                    target[r],
                    r,
                    problem.phased_row_start,
                    alpha_eval,
                    inv_alpha,
                    mu_floor,
                    ln1p0,
                    ln_ratio0,
                    sat_s[r],
                    problem.weights_omega[r],
                );
                br_nb[r] = r_nb;
                c_nb += r_nb;
            }
            ws.base_comp_sample_nb[c * n + s] = c_nb;
            s_total += c_nb;
        }
        for (r, &c) in ws.base_row_comp.iter().enumerate() {
            if c == usize::MAX {
                s_total += evaluate_row_nb_from_mu(
                    0.0,
                    target[r],
                    r,
                    problem.phased_row_start,
                    alpha_eval,
                    inv_alpha,
                    mu_floor,
                    ln1p0,
                    ln_ratio0,
                    sat_s[r],
                    problem.weights_omega[r],
                );
            }
        }
        ws.base_sample_nb[s] = s_total;
    }

    if cache_gram && base_k > 0 && base_k <= 512 {
        ws.base_gram_k = base_k;
        ws.base_gram.resize(n * base_k * base_k, 0.0);
        ws.base_gram.fill(0.0);
        ws.base_rhs.resize(n * base_k, 0.0);
        ws.base_rhs.fill(0.0);
        ws.base_row_wta2.resize(n * num_rows, 0.0);
        ws.base_row_wta2.fill(0.0);
        ws.base_row_wty.resize(n * num_rows, 0.0);
        ws.base_row_wty.fill(0.0);

        for s in 0..n {
            let mu_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
            let alpha = problem.alphas[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let bg = &mut ws.base_gram[s * base_k * base_k..(s + 1) * base_k * base_k];
            let br = &mut ws.base_rhs[s * base_k..(s + 1) * base_k];
            let bw2 = &mut ws.base_row_wta2[s * num_rows..(s + 1) * num_rows];
            let bwy = &mut ws.base_row_wty[s * num_rows..(s + 1) * num_rows];

            let mu0 = mu_bg.max(0.25);
            let inv_var0 = 1.0 / (mu0 + alpha * mu0 * mu0).max(1e-6);
            for &r in &ws.active_rows {
                let ps = ws.row_path_offsets[r];
                let pe = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[ps..pe];
                let y = target[r];
                let mu_r = mu_s[r];
                if r >= problem.phased_row_start && (y <= 0.0 || mu_r >= y) {
                    bw2[r] = 0.0;
                    bwy[r] = 0.0;
                    continue;
                }
                let wt = if mu_r <= mu0 {
                    problem.weights_omega[r] * inv_var0
                } else {
                    problem.weights_omega[r] / (mu_r + alpha * mu_r * mu_r).max(1e-6)
                };
                let a_r = problem.row_scale(s, r);
                let wta = wt * a_r;
                let wta2 = wta * a_r;
                let wty = wta * y;
                bw2[r] = wta2;
                bwy[r] = wty;
                for (a_idx, &pi) in plist.iter().enumerate() {
                    br[pi] += wty;
                    let row_base = pi * base_k;
                    bg[row_base + pi] += wta2;
                    for &pj in &plist[a_idx + 1..] {
                        bg[row_base + pj] += wta2;
                    }
                }
            }
            if base_k > 16 && ws.nz_offsets.len() > base_k {
                for i in 0..base_k {
                    let c0 = ws.nz_offsets[i];
                    let c1 = ws.nz_offsets[i + 1];
                    for &j in &ws.nz_cols[c0..c1] {
                        if j > i {
                            bg[j * base_k + i] = bg[i * base_k + j];
                        }
                    }
                }
            } else {
                for i in 0..base_k {
                    for j in (i + 1)..base_k {
                        bg[j * base_k + i] = bg[i * base_k + j];
                    }
                }
            }
        }
    } else {
        ws.base_gram_k = 0;
    }
}

/// Precomputes connected components and per-component sample NB deviance inside `ws`
/// before calling `evaluate_sub_nb_comp_ws` in `compute_identifiability_certs`.
pub fn prepare_cert_base_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) -> f64 {
    populate_base_components_and_nb(ws, problem, graph, paths, w, false, false);
    ws.cert_orig_row_offsets.clear();
    ws.cert_orig_row_offsets.extend_from_slice(&ws.row_offsets);
    ws.cert_orig_unphased_offsets.clear();
    ws.cert_orig_unphased_offsets
        .extend_from_slice(&ws.path_unphased_offsets);
    ws.cert_orig_flat_rows.clear();
    ws.cert_orig_flat_rows.extend_from_slice(&ws.flat_rows);
    ws.base_sample_nb.iter().sum()
}

/// Populates `ws.mu_base` across all `n * num_rows` for fast KKT pre-screening of candidate paths.
pub fn prepare_base_mu_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) {
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    ws.mu_base.resize(n * num_rows, 0.0);
    ws.mu_base.fill(0.0);
    for (i, p) in paths.iter().enumerate() {
        problem.path_rows_into(graph, p, &mut ws.temp_rows);
        for s in 0..n {
            let wi = w[i][s].max(0.0);
            if wi > 0.0 {
                let mu_s = &mut ws.mu_base[s * num_rows..(s + 1) * num_rows];
                for &r in &ws.temp_rows {
                    mu_s[r] += wi * problem.row_scale(s, r);
                }
            }
        }
    }
}

/// Returns true iff `cand` has positive KKT improvement potential in at least one sample against `ws.mu_base`.
pub fn cand_has_positive_kkt_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    cand: &FlowPath,
) -> bool {
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    problem.path_rows_into(graph, cand, &mut ws.cand_rows);
    for s in 0..n {
        let mu_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
        let alpha = problem.alphas[s];
        let mu_bg = problem.mu_bgs[s];
        let mut min_res = f64::INFINITY;
        let mut grad0 = 0.0f64;
        for &r in &ws.cand_rows {
            let a_r = problem.row_scale(s, r);
            let y = target[r];
            let m0 = mu_s[r];
            if a_r > 1e-6 {
                let res = (y - m0).max(0.0) / a_r;
                min_res = min_res.min(res);
            }
            if !(r >= problem.phased_row_start && (y <= 0.0 || m0 >= y)) {
                let m_tilde = m0.max(mu_bg).max(0.25);
                let var = m_tilde + alpha * m_tilde * m_tilde;
                let wt = problem.weights_omega[r] / var.max(1e-6);
                grad0 += wt * a_r * (y - m0);
            }
        }
        if (min_res.is_finite() && min_res > 0.0) || grad0 > -0.5 {
            return true;
        }
    }
    false
}

/// Evaluates NB deviance when replacing `paths[drop_idx]` with `{c1, c2}`, cold-started (`None`)
/// and scoped strictly to the connected component(s) touched by `{drop_idx, c1, c2}`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_sub_nb_comp_ws(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    drop_idx: usize,
    c1: &FlowPath,
    c2: &FlowPath,
) -> f64 {
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    let n_comps = ws.base_comp_path_off.len().saturating_sub(1);
    if n_comps == 0 {
        return 0.0;
    }

    problem.path_rows_into(graph, c1, &mut ws.cand_rows);
    problem.path_rows_into(graph, c2, &mut ws.temp_rows2);

    ws.cand_comp_stamp_val = ws.cand_comp_stamp_val.wrapping_add(1);
    if ws.cand_comp_stamp_val == 0 {
        ws.cand_comp_stamp.fill(0);
        ws.cand_comp_stamp_val = 1;
    }
    let c_stamp = ws.cand_comp_stamp_val;
    ws.cand_comp_stamp.resize(n_comps, 0);
    ws.cand_touched_comps.clear();

    let drop_c = ws.base_comps[drop_idx];
    if drop_c < n_comps {
        ws.cand_comp_stamp[drop_c] = c_stamp;
        ws.cand_touched_comps.push(drop_c);
    }
    for &r in ws.cand_rows.iter().chain(ws.temp_rows2.iter()) {
        let c = ws.base_row_comp[r];
        if c < n_comps && ws.cand_comp_stamp[c] != c_stamp {
            ws.cand_comp_stamp[c] = c_stamp;
            ws.cand_touched_comps.push(c);
        }
    }

    ws.cert_keep_indices.clear();
    let mut c1_dup = false;
    let mut c2_dup = c2.edges == c1.edges;
    for &c in &ws.cand_touched_comps {
        let ps = ws.base_comp_path_off[c];
        let pe = ws.base_comp_path_off[c + 1];
        for &idx in &ws.base_comp_paths_flat[ps..pe] {
            if idx == drop_idx {
                continue;
            }
            if !c1_dup && paths[idx].edges == c1.edges {
                c1_dup = true;
            }
            if !c2_dup && paths[idx].edges == c2.edges {
                c2_dup = true;
            }
            ws.cert_keep_indices.push(idx);
        }
    }

    ws.cert_eval_rows.clear();
    ws.cert_unclaimed_rows.clear();
    ws.comp_row_seen.resize(num_rows, 0);
    ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
    if ws.comp_row_stamp == 0 {
        ws.comp_row_seen.fill(0);
        ws.comp_row_stamp = 1;
    }
    let r_stamp = ws.comp_row_stamp;
    for &c in &ws.cand_touched_comps {
        let rs = ws.base_comp_row_off[c];
        let re = ws.base_comp_row_off[c + 1];
        for &r in &ws.base_comp_rows_flat[rs..re] {
            if ws.comp_row_seen[r] != r_stamp {
                ws.comp_row_seen[r] = r_stamp;
                ws.cert_eval_rows.push(r);
            }
        }
    }
    for &r in ws.cand_rows.iter().chain(ws.temp_rows2.iter()) {
        if ws.base_row_comp[r] == usize::MAX && ws.comp_row_seen[r] != r_stamp {
            ws.comp_row_seen[r] = r_stamp;
            ws.cert_eval_rows.push(r);
            ws.cert_unclaimed_rows.push(r);
        }
    }

    // Build flat CSR & inverted row->path indices directly without cloning FlowPaths
    let sub_k = ws.cert_keep_indices.len() + usize::from(!c1_dup) + usize::from(!c2_dup);
    ws.base_gram_k = 0;
    ws.loo_base_ready = false;
    ws.flat_rows.clear();
    ws.row_offsets.clear();
    ws.row_offsets.reserve(sub_k + 1);
    ws.row_offsets.push(0);
    ws.path_unphased_offsets.clear();
    ws.path_unphased_offsets.reserve(sub_k);
    ws.row_counts.resize(num_rows, 0);
    for &r in &ws.cert_eval_rows {
        ws.row_counts[r] = 0;
    }

    for i in 0..ws.cert_keep_indices.len() {
        let orig_idx = ws.cert_keep_indices[i];
        let os = ws.cert_orig_row_offsets[orig_idx];
        let oe = ws.cert_orig_row_offsets[orig_idx + 1];
        let unphased_len = ws.cert_orig_unphased_offsets[orig_idx] - os;
        let path_start = ws.flat_rows.len();
        ws.path_unphased_offsets.push(path_start + unphased_len);
        let slice = &ws.cert_orig_flat_rows[os..oe];
        ws.flat_rows.extend_from_slice(slice);
        ws.row_offsets.push(ws.flat_rows.len());
        for &r in slice {
            ws.row_counts[r] += 1;
        }
    }
    if !c1_dup {
        let path_start = ws.flat_rows.len();
        let mid = ws
            .cand_rows
            .partition_point(|&r| r < problem.phased_row_start);
        ws.path_unphased_offsets.push(path_start + mid);
        ws.flat_rows.extend_from_slice(&ws.cand_rows);
        ws.row_offsets.push(ws.flat_rows.len());
        for &r in &ws.cand_rows {
            ws.row_counts[r] += 1;
        }
    }
    if !c2_dup {
        let path_start = ws.flat_rows.len();
        let mid = ws
            .temp_rows2
            .partition_point(|&r| r < problem.phased_row_start);
        ws.path_unphased_offsets.push(path_start + mid);
        ws.flat_rows.extend_from_slice(&ws.temp_rows2);
        ws.row_offsets.push(ws.flat_rows.len());
        for &r in &ws.temp_rows2 {
            ws.row_counts[r] += 1;
        }
    }

    ws.cert_eval_rows.sort_unstable();
    ws.active_rows.clear();
    let mut acc = 0usize;
    ws.row_path_offsets.resize(num_rows + 1, 0);
    ws.row_cursor.resize(num_rows, 0);
    for &r in &ws.cert_eval_rows {
        let cnt = ws.row_counts[r];
        if cnt > 0 {
            ws.active_rows.push(r);
            ws.row_path_offsets[r] = acc;
            ws.row_cursor[r] = acc;
            acc += cnt;
            ws.row_path_offsets[r + 1] = acc;
        }
    }
    ws.active_unphased_end = ws
        .active_rows
        .partition_point(|&r| r < problem.phased_row_start);
    ws.row_paths_flat.resize(acc, 0);
    for i in 0..sub_k {
        let s = ws.row_offsets[i];
        let e = ws.row_offsets[i + 1];
        for &r in &ws.flat_rows[s..e] {
            let pos = ws.row_cursor[r];
            ws.row_paths_flat[pos] = i;
            ws.row_cursor[r] = pos + 1;
        }
    }

    ws.nz_offsets.clear();
    if sub_k > 16 {
        ws.nz_cols.clear();
        ws.nz_offsets.reserve(sub_k + 1);
        ws.nz_offsets.push(0);
        ws.adj_stamp.resize(sub_k, 0);
        ws.adj_stamp.fill(0);
        let mut stamp = 1u32;
        for i in 0..sub_k {
            let start_pos = ws.nz_cols.len();
            let rs = ws.row_offsets[i];
            let re = ws.row_offsets[i + 1];
            for &r in &ws.flat_rows[rs..re] {
                let ps = ws.row_path_offsets[r];
                let pe = ws.row_path_offsets[r + 1];
                for &j in &ws.row_paths_flat[ps..pe] {
                    if j != i && ws.adj_stamp[j] != stamp {
                        ws.adj_stamp[j] = stamp;
                        ws.nz_cols.push(j);
                    }
                }
            }
            ws.nz_cols[start_pos..].sort_unstable();
            ws.nz_offsets.push(ws.nz_cols.len());
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                ws.adj_stamp.fill(0);
                stamp = 1;
            }
        }
    }

    let has_w_init = w.len() == paths.len() && drop_idx < w.len();
    let split_cnt = usize::from(!c1_dup) + usize::from(!c2_dup);
    let mut total_nb = 0.0f64;

    if !problem.has_affinity_prior {
        ws.mu.resize(num_rows, 0.0);
        ws.irls_wt.resize(num_rows, 0.0);
        ws.gram.resize(sub_k * sub_k, 0.0);
        ws.gram.fill(0.0);
        ws.rhs.resize(sub_k, 0.0);
        ws.w_s.resize(sub_k, 0.0);
        ws.loo_w_init.resize(sub_k, 0.0);
        let prev_len = if has_w_init { sub_k } else { 0 };

        for s in 0..n {
            if has_w_init {
                for (pos, &orig_idx) in ws.cert_keep_indices.iter().enumerate() {
                    ws.loo_w_init[pos] = w[orig_idx][s].max(0.0);
                }
                if split_cnt > 0 {
                    let seed = (w[drop_idx][s].max(0.0)) / (split_cnt as f64);
                    let mut p = ws.cert_keep_indices.len();
                    if !c1_dup {
                        ws.loo_w_init[p] = seed;
                        p += 1;
                    }
                    if !c2_dup {
                        ws.loo_w_init[p] = seed;
                    }
                }
            } else {
                ws.loo_w_init[..sub_k].fill(0.0);
            }
            let w_ptr = ws.loo_w_init.as_ptr();
            // SAFETY: `ws.loo_w_init` has length >= `sub_k` and is not modified by `solve_sample_irls_indexed_masked_iters`.
            let w_init_slice = unsafe { std::slice::from_raw_parts(w_ptr, sub_k) };
            solve_sample_irls_indexed_masked_iters(
                ws,
                problem,
                sub_k,
                s,
                prev_len,
                w_init_slice,
                usize::MAX,
                2,
            );

            let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
            let inv_alpha = problem.inv_alphas[s];
            let mu_floor = problem.mu_floors[s];
            let ln1p0 = problem.mu_floor_ln1p[s];
            let ln_ratio0 = problem.mu_floor_ln_ratio[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let sat_s = &problem.nll_sat[s];

            let mut used_fast_nb = false;
            if ws.mu_base.len() >= n * num_rows && ws.base_row_nb.len() >= n * num_rows {
                ws.comp_row_seen.resize(num_rows, 0);
                ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                if ws.comp_row_stamp == 0 {
                    ws.comp_row_seen.fill(0);
                    ws.comp_row_stamp = 1;
                }
                let cr_stamp = ws.comp_row_stamp;
                ws.temp_rows.clear();
                let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                let w_drop_s = w[drop_idx][s].max(0.0);
                if w_drop_s > 0.0 {
                    let ds = ws.cert_orig_row_offsets[drop_idx];
                    let de = ws.cert_orig_row_offsets[drop_idx + 1];
                    for &r in &ws.cert_orig_flat_rows[ds..de] {
                        if ws.comp_row_seen[r] != cr_stamp {
                            ws.comp_row_seen[r] = cr_stamp;
                            ws.temp_rows.push(r);
                            ws.mu[r] = mu_base_s[r];
                        }
                        ws.mu[r] -= w_drop_s * problem.row_scale(s, r);
                    }
                }
                let keep_len = ws.cert_keep_indices.len();
                for i in 0..keep_len {
                    let wi = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
                    let orig_idx = ws.cert_keep_indices[i];
                    let dw = wi - w[orig_idx][s].max(0.0);
                    if dw.abs() > 0.0 {
                        let rs = ws.row_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += dw * problem.row_scale(s, r);
                        }
                    }
                }
                let mut next_i = keep_len;
                if !c1_dup {
                    let wc1 = if ws.w_s[next_i] < 1e-5 {
                        0.0
                    } else {
                        ws.w_s[next_i]
                    };
                    if wc1 > 0.0 {
                        let rs = ws.row_offsets[next_i];
                        let re = ws.row_offsets[next_i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc1 * problem.row_scale(s, r);
                        }
                    }
                    next_i += 1;
                }
                if !c2_dup {
                    let wc2 = if ws.w_s[next_i] < 1e-5 {
                        0.0
                    } else {
                        ws.w_s[next_i]
                    };
                    if wc2 > 0.0 {
                        let rs = ws.row_offsets[next_i];
                        let re = ws.row_offsets[next_i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc2 * problem.row_scale(s, r);
                        }
                    }
                }
                if ws.temp_rows.len() * 2 <= ws.cert_eval_rows.len() {
                    used_fast_nb = true;
                    let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                    let mut nb_delta = 0.0f64;
                    for &r in &ws.temp_rows {
                        let mu_b = mu_base_s[r];
                        let mu_a = ws.mu[r].max(0.0);
                        if (mu_a - mu_b).abs() > 0.0 {
                            let nb_b = br_nb[r];
                            let nb_a = evaluate_row_nb_from_mu(
                                mu_a,
                                target[r],
                                r,
                                problem.phased_row_start,
                                alpha_eval,
                                inv_alpha,
                                mu_floor,
                                ln1p0,
                                ln_ratio0,
                                sat_s[r],
                                problem.weights_omega[r],
                            );
                            nb_delta += nb_a - nb_b;
                        }
                    }
                    total_nb += (ws.base_sample_nb[s] + nb_delta).max(0.0);
                }
            }
            if !used_fast_nb {
                let mut comp_nb_before = 0.0f64;
                for &c in &ws.cand_touched_comps {
                    comp_nb_before += ws.base_comp_sample_nb[c * n + s];
                }
                for &r in &ws.cert_unclaimed_rows {
                    comp_nb_before += evaluate_row_nb_from_mu(
                        0.0,
                        target[r],
                        r,
                        problem.phased_row_start,
                        alpha_eval,
                        inv_alpha,
                        mu_floor,
                        ln1p0,
                        ln_ratio0,
                        sat_s[r],
                        problem.weights_omega[r],
                    );
                }

                for &r in &ws.cert_eval_rows {
                    ws.mu[r] = 0.0;
                }
                for i in 0..sub_k {
                    let wi = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
                    if wi > 0.0 {
                        let rs = ws.row_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            ws.mu[r] += wi * problem.row_scale(s, r);
                        }
                    }
                }
                let mut comp_nb_after = 0.0f64;
                for &r in &ws.cert_eval_rows {
                    comp_nb_after += evaluate_row_nb_from_mu(
                        ws.mu[r],
                        target[r],
                        r,
                        problem.phased_row_start,
                        alpha_eval,
                        inv_alpha,
                        mu_floor,
                        ln1p0,
                        ln_ratio0,
                        sat_s[r],
                        problem.weights_omega[r],
                    );
                }
                total_nb += (ws.base_sample_nb[s] - comp_nb_before + comp_nb_after).max(0.0);
            }
        }
    } else {
        ws.cand_w_flat.resize(n * sub_k, 0.0);
        if has_w_init {
            let share = if split_cnt > 0 {
                1.0 / (split_cnt as f64)
            } else {
                0.0
            };
            let keep_len = ws.cert_keep_indices.len();
            for s in 0..n {
                let dst = &mut ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
                for (pos, &orig_idx) in ws.cert_keep_indices.iter().enumerate() {
                    dst[pos] = w[orig_idx][s].max(0.0);
                }
                if split_cnt > 0 {
                    let seed = w[drop_idx][s].max(0.0) * share;
                    let mut p = keep_len;
                    if !c1_dup {
                        dst[p] = seed;
                        p += 1;
                    }
                    if !c2_dup {
                        dst[p] = seed;
                    }
                }
            }
        } else {
            ws.cand_w_flat[..n * sub_k].fill(0.0);
        }

        let prev_len = if has_w_init { sub_k } else { 0 };
        solve_irls_nnls_indexed_iters_flat_ws(ws, problem, sub_k, prev_len, 2);
        ws.mu.resize(num_rows, 0.0);

        for s in 0..n {
            let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
            let inv_alpha = problem.inv_alphas[s];
            let mu_floor = problem.mu_floors[s];
            let ln1p0 = problem.mu_floor_ln1p[s];
            let ln_ratio0 = problem.mu_floor_ln_ratio[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
            let sat_s = &problem.nll_sat[s];
            let sw_s_base = s * sub_k;

            let mut used_fast_nb = false;
            if ws.mu_base.len() >= n * num_rows && ws.base_row_nb.len() >= n * num_rows {
                ws.comp_row_seen.resize(num_rows, 0);
                ws.comp_row_stamp = ws.comp_row_stamp.wrapping_add(1);
                if ws.comp_row_stamp == 0 {
                    ws.comp_row_seen.fill(0);
                    ws.comp_row_stamp = 1;
                }
                let cr_stamp = ws.comp_row_stamp;
                ws.temp_rows.clear();
                let mu_base_s = &ws.mu_base[s * num_rows..(s + 1) * num_rows];
                let w_drop_s = w[drop_idx][s].max(0.0);
                if w_drop_s > 0.0 {
                    let ds = ws.cert_orig_row_offsets[drop_idx];
                    let de = ws.cert_orig_row_offsets[drop_idx + 1];
                    for &r in &ws.cert_orig_flat_rows[ds..de] {
                        if ws.comp_row_seen[r] != cr_stamp {
                            ws.comp_row_seen[r] = cr_stamp;
                            ws.temp_rows.push(r);
                            ws.mu[r] = mu_base_s[r];
                        }
                        ws.mu[r] -= w_drop_s * problem.row_scale(s, r);
                    }
                }
                let keep_len = ws.cert_keep_indices.len();
                for i in 0..keep_len {
                    let wi = ws.cand_w_flat[sw_s_base + i];
                    let orig_idx = ws.cert_keep_indices[i];
                    let dw = wi - w[orig_idx][s].max(0.0);
                    if dw.abs() > 0.0 {
                        let rs = ws.row_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += dw * problem.row_scale(s, r);
                        }
                    }
                }
                let mut next_i = keep_len;
                if !c1_dup {
                    let wc1 = ws.cand_w_flat[sw_s_base + next_i];
                    if wc1 > 0.0 {
                        let rs = ws.row_offsets[next_i];
                        let re = ws.row_offsets[next_i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc1 * problem.row_scale(s, r);
                        }
                    }
                    next_i += 1;
                }
                if !c2_dup {
                    let wc2 = ws.cand_w_flat[sw_s_base + next_i];
                    if wc2 > 0.0 {
                        let rs = ws.row_offsets[next_i];
                        let re = ws.row_offsets[next_i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            if ws.comp_row_seen[r] != cr_stamp {
                                ws.comp_row_seen[r] = cr_stamp;
                                ws.temp_rows.push(r);
                                ws.mu[r] = mu_base_s[r];
                            }
                            ws.mu[r] += wc2 * problem.row_scale(s, r);
                        }
                    }
                }
                if ws.temp_rows.len() * 2 <= ws.cert_eval_rows.len() {
                    used_fast_nb = true;
                    let br_nb = &ws.base_row_nb[s * num_rows..(s + 1) * num_rows];
                    let mut nb_delta = 0.0f64;
                    for &r in &ws.temp_rows {
                        let mu_b = mu_base_s[r];
                        let mu_a = ws.mu[r].max(0.0);
                        if (mu_a - mu_b).abs() > 0.0 {
                            let nb_b = br_nb[r];
                            let nb_a = evaluate_row_nb_from_mu(
                                mu_a,
                                target[r],
                                r,
                                problem.phased_row_start,
                                alpha_eval,
                                inv_alpha,
                                mu_floor,
                                ln1p0,
                                ln_ratio0,
                                sat_s[r],
                                problem.weights_omega[r],
                            );
                            nb_delta += nb_a - nb_b;
                        }
                    }
                    total_nb += (ws.base_sample_nb[s] + nb_delta).max(0.0);
                }
            }
            if !used_fast_nb {
                let mut comp_nb_before = 0.0f64;
                for &c in &ws.cand_touched_comps {
                    comp_nb_before += ws.base_comp_sample_nb[c * n + s];
                }
                for &r in &ws.cert_unclaimed_rows {
                    comp_nb_before += evaluate_row_nb_from_mu(
                        0.0,
                        target[r],
                        r,
                        problem.phased_row_start,
                        alpha_eval,
                        inv_alpha,
                        mu_floor,
                        ln1p0,
                        ln_ratio0,
                        sat_s[r],
                        problem.weights_omega[r],
                    );
                }

                for &r in &ws.cert_eval_rows {
                    ws.mu[r] = 0.0;
                }
                for i in 0..sub_k {
                    let wi = ws.cand_w_flat[sw_s_base + i];
                    if wi > 0.0 {
                        let rs = ws.row_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            ws.mu[r] += wi * problem.row_scale(s, r);
                        }
                    }
                }
                let mut comp_nb_after = 0.0f64;
                for &r in &ws.cert_eval_rows {
                    comp_nb_after += evaluate_row_nb_from_mu(
                        ws.mu[r],
                        target[r],
                        r,
                        problem.phased_row_start,
                        alpha_eval,
                        inv_alpha,
                        mu_floor,
                        ln1p0,
                        ln_ratio0,
                        sat_s[r],
                        problem.weights_omega[r],
                    );
                }
                total_nb += (ws.base_sample_nb[s] - comp_nb_before + comp_nb_after).max(0.0);
            }
        }
    }

    total_nb
}

/// Computes the exact NB deviance increase if `Splice` edge `eid` drops to zero flow (`mu = 0.0`).
#[inline]
pub fn splice_edge_zero_loss(ws: &IrlsWorkspace, problem: &FlowProblem, eid: usize) -> f64 {
    let Some(r) = problem.edge_row_idx.get(eid).copied().flatten() else {
        return 0.0;
    };
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    if ws.mu_base.len() < n * num_rows {
        return 0.0;
    }
    let mut loss = 0.0f64;
    for s in 0..n {
        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
        let y = target[r];
        if y <= 0.0 {
            continue;
        }
        let mu_b = ws.mu_base[s * num_rows + r];
        if mu_b <= 0.0 {
            continue;
        }
        let alpha_eval = problem.alphas[s].clamp(1e-4, 100.0);
        let inv_alpha = problem.inv_alphas[s];
        let mu_floor = problem.mu_floors[s];
        let ln1p0 = problem.mu_floor_ln1p[s];
        let ln_ratio0 = problem.mu_floor_ln_ratio[s];
        let sat_r = problem.nll_sat[s][r];
        let om_r = problem.weights_omega[r];
        let nb_zero = evaluate_row_nb_from_mu(
            0.0,
            y,
            r,
            problem.phased_row_start,
            alpha_eval,
            inv_alpha,
            mu_floor,
            ln1p0,
            ln_ratio0,
            sat_r,
            om_r,
        );
        let nb_cur = if ws.base_row_nb.len() >= n * num_rows && ws.base_row_comp[r] < usize::MAX {
            ws.base_row_nb[s * num_rows + r]
        } else {
            evaluate_row_nb_from_mu(
                mu_b,
                y,
                r,
                problem.phased_row_start,
                alpha_eval,
                inv_alpha,
                mu_floor,
                ln1p0,
                ln_ratio0,
                sat_r,
                om_r,
            )
        };
        loss += (nb_zero - nb_cur).max(0.0);
    }
    loss
}

/// Evaluates the exact MDL + NB + boundary objective `\mathcal{J}(P, W)`.
pub fn evaluate_objective(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) -> f64 {
    evaluate_objective_parts(problem, graph, paths, w).0
}
