use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::graph::filters::nb_loglik_core;
use crate::types::{CohortCalibration, EdgeKind, RnaCalibration, SpliceGraph, Strand};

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
    /// `targets[s][r]` = observed coverage/count for sample `s`, row `r`.
    pub targets: Vec<Vec<f32>>,
    /// `weights_omega[r]` = effective length/observation weight `\omega_r`.
    pub weights_omega: Vec<f64>,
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
        let mut phased_is_non_contig_only = Vec::with_capacity(graph.phased_subpaths.len());
        let mut phased_by_last_edge: HashMap<usize, Vec<usize>> = HashMap::new();

        for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
            weights_omega.push(1.0);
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
            targets,
            weights_omega,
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

    /// Returns true iff `PhasedSubpath` `q_idx` is contained contiguously in `path`.
    #[inline]
    pub fn subpath_matches_path(&self, graph: &SpliceGraph, q_idx: usize, path: &FlowPath) -> bool {
        let q = &graph.phased_subpaths[q_idx];
        let seq = q.edge_seq.as_slice();
        if seq.is_empty() {
            return false;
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

/// Seeds initial candidate set `P_0`:
/// 1) Overlapping `-G` `GuideTranscript` exact paths (`is_guide_seeded = true`),
/// 2) Highest-support phasing-consistent source-to-sink path (found by pricing on initial state).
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
                        ws.mu[r] += wi;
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
                    let res = (target[r] - ws.mu[r]).max(0.0);
                    min_res = min_res.min(res);
                }
                if min_res.is_finite() && min_res > 0.0 {
                    w[i][s] = min_res;
                    for &r in &ws.flat_rows[rs..re] {
                        ws.mu[r] += min_res;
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
                let m_tilde = ws.mu[r].max(mu_bg).max(0.25);
                let var = m_tilde + alpha * m_tilde * m_tilde;
                let wt = problem.weights_omega[r] / var.max(1e-6);
                let p_s = ws.row_path_offsets[r];
                let p_e = ws.row_path_offsets[r + 1];
                let plist = &ws.row_paths_flat[p_s..p_e];
                if plist.is_empty() {
                    continue;
                }
                let wty = wt * target[r];
                for (a_idx, &pi) in plist.iter().enumerate() {
                    ws.rhs[pi] += wty;
                    let row_base = pi * k;
                    ws.gram[row_base + pi] += wt;
                    for &pj in &plist[a_idx + 1..] {
                        ws.gram[row_base + pj] += wt;
                        ws.gram[pj * k + pi] += wt;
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
                            ws.mu[r] += wi;
                        }
                    }
                }
            }
        }

        for i in 0..k {
            w[i][s] = if ws.w_s[i] < 1e-5 { 0.0 } else { ws.w_s[i] };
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
                        mu[r] += wi;
                    }
                }
            }
        }
        for i in 0..k {
            if w[i][s] == 0.0 && w_init.map(|p| i >= p.len()).unwrap_or(true) {
                let mut min_res = f64::INFINITY;
                for &r in &path_rows[i] {
                    let res = ((target[r] as f64) - mu[r]).max(0.0);
                    min_res = min_res.min(res);
                }
                if min_res.is_finite() && min_res > 0.0 {
                    w[i][s] = min_res;
                    for &r in &path_rows[i] {
                        mu[r] += min_res;
                    }
                }
            }
        }

        for _irls_iter in 0..3 {
            for r in 0..problem.num_rows {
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
                        let resid_excl_i = (target[r] as f64) - (mu[r] - old_w);
                        num += wt * resid_excl_i;
                        den += wt;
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
                            mu[r] = (mu[r] + delta).max(0.0);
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
                    ws.mu[r] += wi;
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
