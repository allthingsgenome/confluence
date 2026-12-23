use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::graph::filters::nb_loglik_core;
use crate::types::{
    CohortCalibration, EdgeKind, LongReadChain, RnaCalibration, SpliceGraph, Strand,
};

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
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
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
        let mut phased_span_bp = Vec::with_capacity(num_phased);
        let mut phased_max_gap_bp = Vec::with_capacity(num_phased);
        let mut phased_scale_flat = vec![1.0f64; n_samples * num_phased];

        for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
            // High row weight omega_long for full-length long-read phasing anchors.
            let omega_q = if q.is_long_read { 6.0 } else { 1.0 };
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
            }

            let span_bp =
                estimate_subpath_exonic_span_bp(graph, &out_edges, &q.edge_seq, q.expected_span_bp);
            phased_span_bp.push(span_bp);

            let max_gap = if q.is_long_read {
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

            for s in 0..n_samples {
                let scale = if q.is_long_read {
                    1.0
                } else {
                    let rc = calib.rna.get(s).unwrap_or(&default_rc);
                    fragment_spanning_fraction(span_bp, rc)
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
        let mut nll_sat = Vec::with_capacity(n_samples);
        let mut flat_targets = Vec::with_capacity(n_samples * num_rows);
        for s in 0..n_samples {
            let alpha = alphas[s];
            inv_alphas.push(1.0 / alpha.clamp(1e-4, 100.0));
            let mu_floor = (0.25 * mu_bgs[s]).max(1e-3);
            mu_floors.push(mu_floor);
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
            nll_sat,
            flat_targets,
            m_eff,
            out_edges,
            in_edges,
            out_deg,
            edge_row_idx,
            phased_is_non_contig_only,
            phased_by_last_edge,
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
        for q_idx in 0..graph.phased_subpaths.len() {
            if self.subpath_matches_path(graph, q_idx, path) {
                out.push(self.phased_row_start + q_idx);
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
}

impl Default for IrlsWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl IrlsWorkspace {
    pub fn new() -> Self {
        Self {
            flat_rows: Vec::new(),
            row_offsets: Vec::new(),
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
        }
    }

    /// Indexes `paths` into flat path->row and inverted row->path CSR buffers (zero extra `Vec`s per path).
    pub fn index_paths(&mut self, problem: &FlowProblem, graph: &SpliceGraph, paths: &[FlowPath]) {
        let k = paths.len();
        let num_rows = problem.num_rows;
        self.flat_rows.clear();
        self.row_offsets.clear();
        self.row_offsets.reserve(k + 1);
        self.row_offsets.push(0);

        self.row_counts.resize(num_rows, 0);
        self.row_counts.fill(0);

        for p in paths {
            problem.path_rows_into(graph, p, &mut self.temp_rows);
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

/// Solves IRLS-NNLS using an already-indexed `IrlsWorkspace`.
pub fn solve_irls_nnls_indexed(
    ws: &mut IrlsWorkspace,
    problem: &FlowProblem,
    k: usize,
    w_init: Option<&[Vec<f64>]>,
) -> Vec<Vec<f64>> {
    let n = problem.n_samples;
    let num_rows = problem.num_rows;
    let mut w = vec![vec![0.0f64; n]; k];
    if let Some(prev) = w_init {
        for (i, row) in prev.iter().enumerate().take(k) {
            for s in 0..n.min(row.len()) {
                w[i][s] = row[s].max(0.0);
            }
        }
    }

    ws.mu.resize(num_rows, 0.0);
    ws.irls_wt.resize(num_rows, 0.0);
    ws.gram.resize(k * k, 0.0);
    ws.rhs.resize(k, 0.0);
    ws.w_s.resize(k, 0.0);

    let prev_len = w_init.map(|p| p.len()).unwrap_or(0);

    for s in 0..n {
        let alpha = problem.alphas[s];
        let mu_bg = problem.mu_bgs[s];
        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

        ws.mu.fill(0.0);
        for i in 0..k {
            if i < prev_len {
                let wi = w[i][s];
                if wi > 0.0 {
                    let rs = ws.row_offsets[i];
                    let re = ws.row_offsets[i + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }
        }
        for i in 0..k {
            if w[i][s] == 0.0 && i >= prev_len {
                let mut min_res = f64::INFINITY;
                let rs = ws.row_offsets[i];
                let re = ws.row_offsets[i + 1];
                for &r in &ws.flat_rows[rs..re] {
                    let a_r = problem.row_scale(s, r);
                    if a_r > 1e-6 {
                        let res = (target[r] - ws.mu[r]).max(0.0) / a_r;
                        min_res = min_res.min(res);
                    }
                }
                if min_res.is_finite() && min_res > 0.0 {
                    w[i][s] = min_res;
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += min_res * problem.row_scale(s, r);
                    }
                }
            }
        }

        for i in 0..k {
            ws.w_s[i] = w[i][s];
        }

        // 3 outer IRLS updates using Gram matrix G = A^T W A + AVX2+FMA coordinate descent
        for irls_iter in 0..3 {
            ws.gram.fill(0.0);
            ws.rhs.fill(0.0);

            for r in 0..num_rows {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                if plist.is_empty() {
                    continue;
                }
                let y = target[r];
                // Phased subpath rows (short-read mates & long-read anchors) are one-sided
                // lower-bound support constraints: never pull weights down or incentivize chimeras
                // when predicted flow already meets/exceeds observed phased counts (or y == 0 in a
                // partial long-read cohort).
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
                for (a_idx, &pi) in plist.iter().enumerate() {
                    ws.rhs[pi] += wty;
                    let row_base = pi * k;
                    ws.gram[row_base + pi] += wta2;
                    for &pj in &plist[a_idx + 1..] {
                        ws.gram[row_base + pj] += wta2;
                        ws.gram[pj * k + pi] += wta2;
                    }
                }
            }

            for _sweep in 0..80 {
                let mut max_delta = 0.0f64;
                for i in 0..k {
                    let old_w = ws.w_s[i];
                    let g_row = &ws.gram[i * k..(i + 1) * k];
                    let den = g_row[i];
                    let new_w = if den > 1e-12 {
                        let dot_all = dot_f64(g_row, &ws.w_s);
                        let num = ws.rhs[i] - (dot_all - den * old_w);
                        (num / den).max(0.0)
                    } else {
                        0.0
                    };
                    let delta = new_w - old_w;
                    if delta.abs() > 1e-9 {
                        ws.w_s[i] = new_w;
                        max_delta = max_delta.max(delta.abs());
                    }
                }
                if max_delta < 1e-4 {
                    break;
                }
            }

            if irls_iter < 2 {
                ws.mu.fill(0.0);
                for i in 0..k {
                    let wi = ws.w_s[i];
                    if wi > 0.0 {
                        let rs = ws.row_offsets[i];
                        let re = ws.row_offsets[i + 1];
                        for &r in &ws.flat_rows[rs..re] {
                            ws.mu[r] += wi * problem.row_scale(s, r);
                        }
                    }
                }
            }
        }

        for i in 0..k {
            w[i][s] = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
        }
    }

    // Optional Affinity Graph-Laplacian Cross-Sample Prior:
    // One symmetric Jacobi coupled pass sharing strength strictly among true biological
    // replicates (r_{s,s'} > 0.85), imposing ZERO penalty across distinct cell types (r <= 0.85).
    if problem.has_affinity_prior {
        let w_prev = w.clone();
        for s in 0..n {
            if problem.aff_neighbors[s].is_empty() {
                continue;
            }
            let alpha = problem.alphas[s];
            let mu_bg = problem.mu_bgs[s];
            let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];

            ws.mu.fill(0.0);
            for i in 0..k {
                let wi = w_prev[i][s];
                ws.w_s[i] = wi;
                if wi > 0.0 {
                    let rs = ws.row_offsets[i];
                    let re = ws.row_offsets[i + 1];
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += wi * problem.row_scale(s, r);
                    }
                }
            }

            ws.gram.fill(0.0);
            ws.rhs.fill(0.0);
            for r in 0..num_rows {
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                if plist.is_empty() {
                    continue;
                }
                let y = target[r];
                // Phased subpath rows (short-read mates & long-read anchors) are one-sided
                // lower-bound support constraints: never pull weights down or incentivize chimeras
                // when predicted flow already meets/exceeds observed phased counts (or y == 0 in a
                // partial long-read cohort).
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
                for (a_idx, &pi) in plist.iter().enumerate() {
                    ws.rhs[pi] += wty;
                    let row_base = pi * k;
                    ws.gram[row_base + pi] += wta2;
                    for &pj in &plist[a_idx + 1..] {
                        ws.gram[row_base + pj] += wta2;
                        ws.gram[pj * k + pi] += wta2;
                    }
                }
            }

            for i in 0..k {
                let rs = ws.row_offsets[i];
                let re = ws.row_offsets[i + 1];
                let mut omega_i = 0.0f64;
                for &r in &ws.flat_rows[rs..re] {
                    let a_r = problem.row_scale(s, r);
                    omega_i += problem.weights_omega[r] * a_r * a_r;
                }
                let omega_eff = omega_i.clamp(1.0, 20.0);
                for &(sp, c_ss, nf_ratio) in &problem.aff_neighbors[s] {
                    let w_target = w_prev[i][sp] * nf_ratio;
                    let w_ref = 0.5 * (w_prev[i][s] + w_target);
                    if w_prev[i][s].max(w_target) <= 1e-4 {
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

            for _sweep in 0..80 {
                let mut max_delta = 0.0f64;
                for i in 0..k {
                    let old_w = ws.w_s[i];
                    let g_row = &ws.gram[i * k..(i + 1) * k];
                    let den = g_row[i];
                    let new_w = if den > 1e-12 {
                        let dot_all = dot_f64(g_row, &ws.w_s);
                        let num = ws.rhs[i] - (dot_all - den * old_w);
                        (num / den).max(0.0)
                    } else {
                        0.0
                    };
                    let delta = new_w - old_w;
                    if delta.abs() > 1e-9 {
                        ws.w_s[i] = new_w;
                        max_delta = max_delta.max(delta.abs());
                    }
                }
                if max_delta < 1e-4 {
                    break;
                }
            }

            for i in 0..k {
                w[i][s] = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
            }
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

/// Evaluates `(total_J, nb_deviance_only)` using an already-indexed `IrlsWorkspace` (zero allocation).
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

    let mut total_nb = 0.0f64;

    for s in 0..n {
        ws.mu.fill(0.0);
        for i in 0..k {
            let wi = w[i][s];
            if wi > 0.0 {
                let rs = ws.row_offsets[i];
                let re = ws.row_offsets[i + 1];
                for &r in &ws.flat_rows[rs..re] {
                    ws.mu[r] += wi * problem.row_scale(s, r);
                }
            }
        }

        let alpha = problem.alphas[s].clamp(1e-4, 100.0);
        let inv_alpha = problem.inv_alphas[s];
        let mu_floor = problem.mu_floors[s];
        let target = &problem.flat_targets[s * num_rows..(s + 1) * num_rows];
        let sat_s = &problem.nll_sat[s];

        for r in 0..num_rows {
            let y = target[r];
            let m = ws.mu[r];
            if y <= 0.0 && m <= 0.0 {
                continue;
            }
            // One-sided lower-bound deviance on phased subpath rows (r >= phased_row_start):
            // phased/long-read counts are lower-bound presence/support evidence, so never penalize
            // a valid phased isoform when y == 0 (unsequenced sample) or m >= y (short-read depth > long-read depth).
            if r >= problem.phased_row_start && (y <= 0.0 || m >= y) {
                continue;
            }
            let m_eff = m.max(mu_floor);
            let am = alpha * m_eff;
            let one_p_am = 1.0 + am;
            let term1 = if y > 0.0 {
                y * (am / one_p_am).ln()
            } else {
                0.0
            };
            let nll_mu = inv_alpha * one_p_am.ln() - term1;
            let dev = (nll_mu - sat_s[r]).max(0.0);
            total_nb += problem.weights_omega[r] * dev;
        }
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

/// Evaluates the exact MDL + NB + boundary objective `\mathcal{J}(P, W)`.
pub fn evaluate_objective(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: &[FlowPath],
    w: &[Vec<f64>],
) -> f64 {
    evaluate_objective_parts(problem, graph, paths, w).0
}
