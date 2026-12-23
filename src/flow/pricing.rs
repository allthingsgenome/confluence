use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::flow::irls::{dot_f64, FlowPath, FlowProblem};
use crate::types::{EdgeKind, SpliceGraph, Strand, BEAM_WIDTH, MAX_PHASING_SPAN_EXONS};

#[derive(Clone)]
struct BeamState {
    score: f64,
    recent_non_contig: SmallVec<[usize; 6]>,
    prev: Option<(usize, usize, usize)>, // (prev_node, prev_beam_idx, edge_id)
}

#[derive(Clone)]
struct SinkCandidate {
    score: f64,
    last_node: usize,
    beam_idx: usize,
    sink_edge: usize,
}

#[inline]
fn hash_edge_seq(edges: &[usize]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ (edges.len() as u64);
    for &x in edges {
        h = h
            .wrapping_add(x as u64)
            .wrapping_add(0x9e37_79b9_7f4a_7c15u64);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11ebu64);
        h ^= h >> 31;
    }
    h
}

#[inline]
fn hash_non_contig_chain(graph: &SpliceGraph, edges: &[usize]) -> Option<u64> {
    if edges.len() <= 2 {
        return None;
    }
    let mut h = 0x517c_c1b7_2722_0a95u64;
    let mut count = 0u64;
    for &eid in &edges[1..edges.len().saturating_sub(1)] {
        if graph.edges[eid].kind != EdgeKind::Contiguous {
            h = h
                .wrapping_add(eid as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15u64);
            h ^= h >> 30;
            count += 1;
        }
    }
    if count > 0 {
        Some(h ^ count)
    } else {
        None
    }
}

/// Compact CSR graph representation built once per locus (`SpliceGraph` + `FlowProblem`).
pub struct CsrGraph {
    pub num_exons: usize,
    pub source_node: usize,
    pub sink_node: usize,
    pub num_nodes_total: usize,
    pub n_samples: usize,
    pub source_mdl: f64,
    pub has_any_splice: bool,
    pub has_any_retained: bool,
    pub out_head: Vec<usize>,
    pub out_to: Vec<usize>,
    pub out_eid: Vec<usize>,
    pub out_kind: Vec<EdgeKind>,
    pub out_has_parallel_splice: Vec<bool>,
    pub out_row_idx: Vec<isize>,
    pub out_cov_per_sample: Vec<f64>,
    pub out_cov_sum: Vec<f64>,
    pub in_head: Vec<usize>,
    pub in_from: Vec<usize>,
    pub in_eid: Vec<usize>,
    pub in_kind: Vec<EdgeKind>,
    pub in_cov_sum: Vec<f64>,
    pub v_mdl: Vec<f64>,
    pub source_pen_start: Vec<f64>,
    pub sink_pen_end: Vec<f64>,
    pub node_p_start: Vec<f64>,
    pub node_p_end: Vec<f64>,
    pub node_is_weak_start: Vec<bool>,
    pub node_is_weak_end: Vec<bool>,
    pub exon_cov_sum: Vec<f64>,
    pub in_edge_cov: Vec<f64>,
    pub out_edge_cov: Vec<f64>,
    pub in_spliced_deg: Vec<usize>,
    pub out_spliced_deg: Vec<usize>,
    pub in_non_src_deg: Vec<usize>,
    pub out_non_snk_deg: Vec<usize>,
    pub exon_cov_per_sample: Vec<f64>,
    pub phased_head: Vec<usize>,
    pub phased_list: Vec<usize>,
    pub splice_eids: Vec<usize>,
    pub splice_rows: Vec<usize>,
}

impl CsrGraph {
    pub fn from_problem(problem: &FlowProblem, graph: &SpliceGraph) -> Self {
        let num_exons = graph.exons.len();
        let n_samples = problem.n_samples;
        let num_nodes_total = problem.out_edges.len();
        let total_edges_in_csr: usize = problem.out_edges.iter().map(|v| v.len()).sum();

        let (exon_cov, in_edge_cov, out_edge_cov) = compute_node_edge_covs(graph);
        let eps = 1e-4f64;

        let mut v_mdl = Vec::with_capacity(num_exons);
        let mut source_pen_start = Vec::with_capacity(num_exons);
        let mut sink_pen_end = Vec::with_capacity(num_exons);
        let mut node_p_start = Vec::with_capacity(num_exons);
        let mut node_p_end = Vec::with_capacity(num_exons);
        let mut node_is_weak_start = Vec::with_capacity(num_exons);
        let mut node_is_weak_end = Vec::with_capacity(num_exons);
        let mut exon_cov_per_sample = Vec::with_capacity(num_exons * n_samples);

        for v in 0..num_exons {
            v_mdl.push((problem.out_deg[v].max(1) as f64).ln());
            let (p_start, p_end) = match graph.strand {
                Strand::Minus => (graph.exons[v].p_tes, graph.exons[v].p_tss),
                Strand::Plus | Strand::Unstranded => (graph.exons[v].p_tss, graph.exons[v].p_tes),
            };
            node_p_start.push(p_start as f64);
            node_p_end.push(p_end as f64);
            node_is_weak_start
                .push(in_edge_cov[v] > 0.25 * exon_cov[v].max(1e-6) && p_start < 0.45);
            node_is_weak_end.push(out_edge_cov[v] > 0.25 * exon_cov[v].max(1e-6) && p_end < 0.45);
            let pen_s = -(p_start as f64).max(eps).ln();
            let in_frac = in_edge_cov[v] / exon_cov[v].max(1e-6);
            let int_s = if (p_start as f64) < 0.55 {
                if in_frac > 0.65 {
                    8.0 * (1.0 - p_start as f64)
                } else if in_frac > 0.20 {
                    3.0 * (1.0 - p_start as f64)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            source_pen_start.push(pen_s + int_s);

            let pen_e = -(p_end as f64).max(eps).ln();
            let out_frac = out_edge_cov[v] / exon_cov[v].max(1e-6);
            let int_e = if (p_end as f64) < 0.55 {
                if out_frac > 0.65 {
                    8.0 * (1.0 - p_end as f64)
                } else if out_frac > 0.20 {
                    3.0 * (1.0 - p_end as f64)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            sink_pen_end.push(pen_e + int_e);

            for s in 0..n_samples {
                exon_cov_per_sample
                    .push(graph.exons[v].cov_per_sample.get(s).copied().unwrap_or(0.0) as f64);
            }
        }

        let mut splice_pairs: HashSet<(usize, usize)> = HashSet::new();
        let mut has_any_splice = false;
        let mut has_any_retained = false;
        for e in &graph.edges {
            if e.kind == EdgeKind::Splice {
                has_any_splice = true;
                splice_pairs.insert((e.from, e.to));
            } else if e.kind == EdgeKind::RetainedIntron {
                has_any_retained = true;
            }
        }

        let mut out_head = Vec::with_capacity(num_nodes_total + 1);
        let mut out_to = Vec::with_capacity(total_edges_in_csr);
        let mut out_eid = Vec::with_capacity(total_edges_in_csr);
        let mut out_kind = Vec::with_capacity(total_edges_in_csr);
        let mut out_has_parallel_splice = Vec::with_capacity(total_edges_in_csr);
        let mut out_row_idx = Vec::with_capacity(total_edges_in_csr);
        let mut out_cov_per_sample = Vec::with_capacity(total_edges_in_csr * n_samples);
        let mut out_cov_sum = Vec::with_capacity(total_edges_in_csr);

        for u in 0..num_nodes_total {
            out_head.push(out_eid.len());
            for &eid in &problem.out_edges[u] {
                let e = &graph.edges[eid];
                out_to.push(e.to);
                out_eid.push(eid);
                out_kind.push(e.kind);
                out_has_parallel_splice.push(
                    e.kind == EdgeKind::RetainedIntron && splice_pairs.contains(&(e.from, e.to)),
                );
                out_row_idx.push(problem.edge_row_idx[eid].map(|r| r as isize).unwrap_or(-1));
                let mut esum = 0.0f64;
                for s in 0..n_samples {
                    let c = e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                    out_cov_per_sample.push(c);
                    esum += c;
                }
                out_cov_sum.push(esum);
            }
        }
        out_head.push(out_eid.len());

        let mut in_spliced_deg = vec![0usize; num_exons];
        let mut out_spliced_deg = vec![0usize; num_exons];
        let mut in_non_src_deg = vec![0usize; num_exons];
        let mut out_non_snk_deg = vec![0usize; num_exons];
        let mut in_buckets: Vec<Vec<(usize, usize, EdgeKind, f64)>> = vec![Vec::new(); num_exons];
        for e in &graph.edges {
            if matches!(
                e.kind,
                EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
            ) && e.from < num_exons
                && e.to < num_exons
                && e.from < e.to
            {
                out_non_snk_deg[e.from] += 1;
                in_non_src_deg[e.to] += 1;
                if e.kind == EdgeKind::Splice {
                    out_spliced_deg[e.from] += 1;
                    in_spliced_deg[e.to] += 1;
                }
                let esum: f64 = e.cov_per_sample.iter().map(|&c| c.max(0.0) as f64).sum();
                in_buckets[e.to].push((e.from, e.id, e.kind, esum));
            }
        }
        let mut in_head = Vec::with_capacity(num_exons + 1);
        let mut in_from = Vec::new();
        let mut in_eid = Vec::new();
        let mut in_kind = Vec::new();
        let mut in_cov_sum = Vec::new();
        for bucket in in_buckets.iter().take(num_exons) {
            in_head.push(in_eid.len());
            for &(from_v, eid, kind, esum) in bucket {
                in_from.push(from_v);
                in_eid.push(eid);
                in_kind.push(kind);
                in_cov_sum.push(esum);
            }
        }
        in_head.push(in_eid.len());

        let num_edges = graph.edges.len();
        let mut phased_head = Vec::with_capacity(num_edges + 1);
        let mut phased_list = Vec::new();
        for eid in 0..num_edges {
            phased_head.push(phased_list.len());
            if let Some(qs) = problem.phased_by_last_edge.get(&eid) {
                phased_list.extend_from_slice(qs);
            }
        }
        phased_head.push(phased_list.len());

        let mut splice_eids = Vec::new();
        let mut splice_rows = Vec::new();
        for e in &graph.edges {
            if e.kind == EdgeKind::Splice {
                if let Some(r) = problem.edge_row_idx[e.id] {
                    splice_eids.push(e.id);
                    splice_rows.push(r);
                }
            }
        }

        let source_mdl = (problem.out_deg[graph.source_node].max(1) as f64).ln();

        Self {
            num_exons,
            source_node: graph.source_node,
            sink_node: graph.sink_node,
            num_nodes_total,
            n_samples,
            source_mdl,
            has_any_splice,
            has_any_retained,
            out_head,
            out_to,
            out_eid,
            out_kind,
            out_has_parallel_splice,
            out_row_idx,
            out_cov_per_sample,
            out_cov_sum,
            in_head,
            in_from,
            in_eid,
            in_kind,
            in_cov_sum,
            v_mdl,
            source_pen_start,
            sink_pen_end,
            node_p_start,
            node_p_end,
            node_is_weak_start,
            node_is_weak_end,
            exon_cov_sum: exon_cov,
            in_edge_cov,
            out_edge_cov,
            in_spliced_deg,
            out_spliced_deg,
            in_non_src_deg,
            out_non_snk_deg,
            exon_cov_per_sample,
            phased_head,
            phased_list,
            splice_eids,
            splice_rows,
        }
    }
}

/// Reusable arena workspace eliminating heap churn across DP, SVD, and residual computations.
pub struct PricingWorkspace {
    pub resid_flat: Vec<f64>,
    grad_flat: Vec<f64>,
    m_res_flat: Vec<f64>,
    mu: Vec<f64>,
    row_gain: Vec<f64>,
    v_vec: Vec<f64>,
    u_dir: Vec<f64>,
    u1: Vec<f64>,
    u2: Vec<f64>,
    sample_energy: Vec<(usize, f64)>,
    directions: Vec<Vec<f64>>,
    beams: Vec<Vec<BeamState>>,
    to_push: Vec<BeamState>,
    deduped: Vec<BeamState>,
    sink_cands: Vec<SinkCandidate>,
    node_scores: Vec<f64>,
    edge_scores: Vec<f64>,
    covered_edges: Vec<u8>,
    existing_hashes: HashMap<u64, SmallVec<[usize; 2]>>,
    seen_new_hashes: HashSet<u64>,
    seen_intron_chains: HashMap<u64, usize>,
    temp_rows: Vec<usize>,
}

impl PricingWorkspace {
    pub fn new(problem: &FlowProblem, graph: &SpliceGraph) -> Self {
        let num_exons = graph.exons.len();
        let n = problem.n_samples;
        let r_count = problem.num_rows;
        Self {
            resid_flat: vec![0.0; r_count * n],
            grad_flat: vec![0.0; r_count * n],
            m_res_flat: vec![0.0; r_count * n],
            mu: vec![0.0; r_count],
            row_gain: vec![0.0; r_count],
            v_vec: vec![0.0; r_count],
            u_dir: vec![0.0; n],
            u1: vec![0.0; n],
            u2: vec![0.0; n],
            sample_energy: Vec::with_capacity(n),
            directions: Vec::with_capacity(8),
            beams: vec![Vec::new(); num_exons],
            to_push: Vec::with_capacity(BEAM_WIDTH * 2),
            deduped: Vec::with_capacity(BEAM_WIDTH * 2),
            sink_cands: Vec::with_capacity(64),
            node_scores: vec![0.0; num_exons],
            edge_scores: vec![0.0; graph.edges.len()],
            covered_edges: vec![0; graph.edges.len()],
            existing_hashes: HashMap::new(),
            seen_new_hashes: HashSet::new(),
            seen_intron_chains: HashMap::new(),
            temp_rows: Vec::with_capacity(num_exons + 16),
        }
    }

    fn reset_existing_set(&mut self, graph: &SpliceGraph, existing_paths: &[FlowPath]) {
        self.existing_hashes.clear();
        self.seen_new_hashes.clear();
        self.seen_intron_chains.clear();
        for (idx, p) in existing_paths.iter().enumerate() {
            let h = hash_edge_seq(&p.edges);
            self.existing_hashes.entry(h).or_default().push(idx);
            if let Some(ch) = hash_non_contig_chain(graph, &p.edges) {
                *self.seen_intron_chains.entry(ch).or_insert(0) += 1;
            }
        }
    }

    #[inline]
    fn contains_existing(&self, existing_paths: &[FlowPath], edge_seq: &[usize]) -> bool {
        let h = hash_edge_seq(edge_seq);
        if let Some(idxs) = self.existing_hashes.get(&h) {
            for &idx in idxs {
                if existing_paths[idx].edges.as_slice() == edge_seq {
                    return true;
                }
            }
        }
        false
    }
}

/// Extracts diverse non-negative covariation directions `u` (`||u||_2 = 1`) from the
/// NB log-likelihood gradient matrix `G` and runs bounded phasing-aware longest-path DAG DP
/// (`MAX_PHASING_SPAN_EXONS = 6`, `BEAM_WIDTH = 16`) to generate candidate paths `p*`
/// not yet in `existing_paths`.
pub fn price_next_path(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    existing_paths: &[FlowPath],
    w: &[Vec<f64>],
) -> Vec<FlowPath> {
    let csr = CsrGraph::from_problem(problem, graph);
    let mut ws = PricingWorkspace::new(problem, graph);
    price_next_path_ws(problem, graph, &csr, &mut ws, existing_paths, w)
}

/// Fast CSR + workspace-reusing `price_next_path` (zero per-round heap allocations).
pub fn price_next_path_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
    w: &[Vec<f64>],
) -> Vec<FlowPath> {
    let n = problem.n_samples;
    let r_count = problem.num_rows;
    if n == 0 || r_count == 0 || csr.num_exons == 0 {
        return Vec::new();
    }

    // 1. Compute resid_flat and grad_flat using reusable mu / temp_rows
    ws.resid_flat.resize(r_count * n, 0.0);
    ws.resid_flat.fill(0.0);
    ws.grad_flat.resize(r_count * n, 0.0);
    ws.grad_flat.fill(0.0);
    ws.mu.resize(r_count, 0.0);

    for s in 0..n {
        ws.mu.fill(0.0);
        for (k, p) in existing_paths.iter().enumerate() {
            let wks = w.get(k).and_then(|row| row.get(s)).copied().unwrap_or(0.0);
            if wks > 0.0 {
                problem.path_rows_into(graph, p, &mut ws.temp_rows);
                for &r in &ws.temp_rows {
                    ws.mu[r] += wks;
                }
            }
        }
        let alpha = problem.alphas[s];
        let mu_bg = problem.mu_bgs[s];
        let target = &problem.flat_targets[s * r_count..(s + 1) * r_count];

        for r in 0..r_count {
            let c = target[r];
            let m = ws.mu[r];
            if c > m {
                let resid = c - m;
                let omega = problem.weights_omega[r];
                ws.resid_flat[r * n + s] = resid * omega;
                let m_tilde = m.max(mu_bg).max(0.25);
                let var = m_tilde + alpha * m_tilde * m_tilde;
                ws.grad_flat[r * n + s] = (resid / var.max(1e-6)) * omega;
            }
        }
    }

    // 2. Extract diverse covariation directions u in R^N_{\ge 0}
    ws.directions.clear();

    let has_u1 = nonneg_power_iter_flat(
        &ws.grad_flat,
        &mut ws.m_res_flat,
        &mut ws.v_vec,
        &mut ws.u1,
        r_count,
        n,
        None,
    );
    if has_u1 {
        ws.directions.push(ws.u1.clone());
        if n >= 2 {
            let u1_ref = &ws.directions[0];
            if nonneg_power_iter_flat(
                &ws.grad_flat,
                &mut ws.m_res_flat,
                &mut ws.v_vec,
                &mut ws.u2,
                r_count,
                n,
                Some(u1_ref),
            ) {
                ws.directions.push(ws.u2.clone());
            }
        }
    }

    ws.sample_energy.clear();
    for s in 0..n {
        let mut e = 0.0f64;
        for r in 0..r_count {
            let g = ws.grad_flat[r * n + s];
            e += g * g;
        }
        if e > 1e-12 {
            ws.sample_energy.push((s, e));
        }
    }
    ws.sample_energy
        .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for &(s_star, _) in ws.sample_energy.iter().take(12) {
        let mut e_vec = vec![0.0f64; n];
        e_vec[s_star] = 1.0;
        if !ws.directions.iter().any(|d| dot_f64(d, &e_vec) > 0.999) {
            ws.directions.push(e_vec);
        }
    }

    if ws.directions.is_empty() {
        return Vec::new();
    }

    ws.reset_existing_set(graph, existing_paths);
    let mut candidates: Vec<(f64, FlowPath)> = Vec::new();

    for dir_idx in 0..ws.directions.len() {
        let u_ptr = &ws.directions[dir_idx];
        ws.row_gain.resize(r_count, 0.0);
        let mut num_step = 0.0f64;
        let mut den_step = 0.0f64;
        for r in 0..r_count {
            let g_row = &ws.grad_flat[r * n..(r + 1) * n];
            let r_row = &ws.resid_flat[r * n..(r + 1) * n];
            let g_proj = dot_f64(u_ptr, g_row);
            let r_proj = dot_f64(u_ptr, r_row);
            ws.row_gain[r] = g_proj;
            num_step += r_proj * g_proj;
            den_step += g_proj;
        }
        if den_step <= 1e-12 {
            continue;
        }
        let step_scale = (num_step / den_step).clamp(1.0, 100.0);
        for g in &mut ws.row_gain {
            *g *= step_scale;
        }

        let dp_paths = dag_beam_dp_ws(problem, graph, csr, ws, existing_paths, true);
        for (dp_score, edge_seq) in dp_paths {
            if let Some(ext_seq) = extend_to_full_length_backbone(graph, csr, &edge_seq) {
                let eh = hash_edge_seq(&ext_seq);
                let chain_ok = hash_non_contig_chain(graph, &ext_seq)
                    .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                    .unwrap_or(true);
                if chain_ok
                    && !ws.contains_existing(existing_paths, &ext_seq)
                    && ws.seen_new_hashes.insert(eh)
                {
                    if let Some(ch) = hash_non_contig_chain(graph, &ext_seq) {
                        *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                    }
                    if let Some(fp) = problem.build_flow_path(graph, ext_seq, false, None) {
                        candidates.push((dp_score + 0.5, fp));
                    }
                }
            }
            let h = hash_edge_seq(&edge_seq);
            let chain_ok = hash_non_contig_chain(graph, &edge_seq)
                .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                .unwrap_or(true);
            if chain_ok && ws.seen_new_hashes.insert(h) {
                if let Some(ch) = hash_non_contig_chain(graph, &edge_seq) {
                    *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                }
                if let Some(fp) = problem.build_flow_path(graph, edge_seq, false, None) {
                    candidates.push((dp_score, fp));
                }
            }
        }

        if csr.has_any_retained && csr.has_any_splice && dir_idx < 3 {
            let spliced_paths = dag_beam_dp_ws(problem, graph, csr, ws, existing_paths, false);
            for (dp_score, edge_seq) in spliced_paths {
                if let Some(ext_seq) = extend_to_full_length_backbone(graph, csr, &edge_seq) {
                    let eh = hash_edge_seq(&ext_seq);
                    let chain_ok = hash_non_contig_chain(graph, &ext_seq)
                        .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                        .unwrap_or(true);
                    if chain_ok
                        && !ws.contains_existing(existing_paths, &ext_seq)
                        && ws.seen_new_hashes.insert(eh)
                    {
                        if let Some(ch) = hash_non_contig_chain(graph, &ext_seq) {
                            *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                        }
                        if let Some(fp) = problem.build_flow_path(graph, ext_seq, false, None) {
                            candidates.push((dp_score + 0.5, fp));
                        }
                    }
                }
                let h = hash_edge_seq(&edge_seq);
                let chain_ok = hash_non_contig_chain(graph, &edge_seq)
                    .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                    .unwrap_or(true);
                if chain_ok && ws.seen_new_hashes.insert(h) {
                    if let Some(ch) = hash_non_contig_chain(graph, &edge_seq) {
                        *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                    }
                    if let Some(fp) = problem.build_flow_path(graph, edge_seq, false, None) {
                        candidates.push((dp_score, fp));
                    }
                }
            }
        }
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    candidates.into_iter().map(|(_, fp)| fp).collect()
}

fn nonneg_power_iter_flat(
    mat: &[f64],
    m_res: &mut Vec<f64>,
    v: &mut Vec<f64>,
    u_out: &mut Vec<f64>,
    r_count: usize,
    n: usize,
    deflate_u1: Option<&[f64]>,
) -> bool {
    if r_count == 0 || n == 0 {
        return false;
    }

    m_res.resize(r_count * n, 0.0);
    if let Some(u1) = deflate_u1 {
        for r in 0..r_count {
            let src = &mat[r * n..(r + 1) * n];
            let dst = &mut m_res[r * n..(r + 1) * n];
            let proj = dot_f64(src, u1);
            for s in 0..n {
                dst[s] = (src[s] - proj * u1[s]).max(0.0);
            }
        }
    } else {
        m_res.copy_from_slice(&mat[..r_count * n]);
    }

    u_out.resize(n, 0.0);
    u_out.fill(0.0);
    for r in 0..r_count {
        let row = &m_res[r * n..(r + 1) * n];
        for s in 0..n {
            u_out[s] += row[s];
        }
    }
    if !normalize_nonneg(u_out) {
        return false;
    }

    v.resize(r_count, 0.0);
    for _ in 0..12 {
        for r in 0..r_count {
            let row = &m_res[r * n..(r + 1) * n];
            v[r] = dot_f64(row, u_out);
        }
        u_out.fill(0.0);
        for r in 0..r_count {
            let vr = v[r];
            if vr > 0.0 {
                let row = &m_res[r * n..(r + 1) * n];
                for s in 0..n {
                    u_out[s] += row[s] * vr;
                }
            }
        }
        if let Some(u1) = deflate_u1 {
            let proj = dot_f64(u_out, u1);
            for s in 0..n {
                u_out[s] = (u_out[s] - proj * u1[s]).max(0.0);
            }
        }
        if !normalize_nonneg(u_out) {
            return false;
        }
    }

    true
}

fn normalize_nonneg(u: &mut [f64]) -> bool {
    let mut norm2 = 0.0f64;
    for x in u.iter_mut() {
        if *x < 0.0 || !x.is_finite() {
            *x = 0.0;
        }
        norm2 += *x * *x;
    }
    let norm = norm2.sqrt();
    if norm <= 1e-12 {
        return false;
    }
    for x in u.iter_mut() {
        *x /= norm;
    }
    true
}

fn compute_node_edge_covs(graph: &SpliceGraph) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let num_exons = graph.exons.len();
    let exon_cov: Vec<f64> = graph
        .exons
        .iter()
        .map(|ex| ex.cov_per_sample.iter().map(|&c| c.max(0.0) as f64).sum())
        .collect();
    let mut in_edge_cov = vec![0.0f64; num_exons];
    let mut out_edge_cov = vec![0.0f64; num_exons];
    for e in &graph.edges {
        let ecov: f64 = e.cov_per_sample.iter().map(|&c| c.max(0.0) as f64).sum();
        if e.kind != EdgeKind::SourceToExon && e.to < num_exons {
            in_edge_cov[e.to] += ecov;
        }
        if e.kind != EdgeKind::ExonToSink && e.from < num_exons {
            out_edge_cov[e.from] += ecov;
        }
    }
    (exon_cov, in_edge_cov, out_edge_cov)
}

fn dag_beam_dp_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
    allow_retained: bool,
) -> Vec<(f64, Vec<usize>)> {
    let num_exons = csr.num_exons;
    for b in &mut ws.beams {
        b.clear();
    }
    ws.sink_cands.clear();

    // Seed SourceToExon transitions
    let src_s = csr.out_head[csr.source_node];
    let src_e = csr.out_head[csr.source_node + 1];
    for epos in src_s..src_e {
        if csr.out_kind[epos] != EdgeKind::SourceToExon {
            continue;
        }
        let v = csr.out_to[epos];
        if v >= num_exons {
            continue;
        }
        let eid = csr.out_eid[epos];
        let score = 0.25 * ws.row_gain[v] - csr.source_mdl - csr.source_pen_start[v];
        ws.beams[v].push(BeamState {
            score,
            recent_non_contig: SmallVec::new(),
            prev: Some((csr.source_node, 0, eid)),
        });
    }

    // Topological forward pass over exon nodes 0..num_exons
    for v in 0..num_exons {
        if ws.beams[v].is_empty() {
            continue;
        }
        prune_beam_ws(&mut ws.beams[v], &mut ws.deduped, BEAM_WIDTH);

        let v_mdl = csr.v_mdl[v];
        let es_start = csr.out_head[v];
        let es_end = csr.out_head[v + 1];

        for epos in es_start..es_end {
            let kind = csr.out_kind[epos];
            let eid = csr.out_eid[epos];
            match kind {
                EdgeKind::ExonToSink => {
                    let pen_end_total = csr.sink_pen_end[v];
                    for (b_idx, st) in ws.beams[v].iter().enumerate() {
                        ws.sink_cands.push(SinkCandidate {
                            score: st.score - v_mdl - pen_end_total,
                            last_node: v,
                            beam_idx: b_idx,
                            sink_edge: eid,
                        });
                    }
                }
                EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron => {
                    if !allow_retained && kind == EdgeKind::RetainedIntron {
                        continue;
                    }
                    let u = csr.out_to[epos];
                    if u <= v || u >= num_exons {
                        continue;
                    }
                    let r_edge = csr.out_row_idx[epos];
                    let raw_e_gain = if r_edge >= 0 {
                        ws.row_gain[r_edge as usize]
                    } else {
                        0.0
                    };
                    let u_gain = 0.25 * ws.row_gain[u];
                    let (e_gain, trans_pen) = match kind {
                        EdgeKind::Contiguous => (raw_e_gain, 0.25 * v_mdl),
                        EdgeKind::Splice => (raw_e_gain, 0.75 * v_mdl),
                        EdgeKind::RetainedIntron => {
                            if csr.out_has_parallel_splice[epos] {
                                (0.35 * raw_e_gain, 2.5 * v_mdl + 4.0)
                            } else {
                                (0.75 * raw_e_gain, 1.5 * v_mdl + 1.5)
                            }
                        }
                        _ => (raw_e_gain, 0.75 * v_mdl),
                    };
                    let ph_s = csr.phased_head[eid];
                    let ph_e = csr.phased_head[eid + 1];
                    let matching_qs = &csr.phased_list[ph_s..ph_e];

                    ws.to_push.clear();
                    for (b_idx, st) in ws.beams[v].iter().enumerate() {
                        let mut new_recent = st.recent_non_contig.clone();
                        let mut phased_bonus = 0.0f64;

                        if kind != EdgeKind::Contiguous {
                            new_recent.push(eid);
                            if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                                new_recent.remove(0);
                            }
                        }

                        for &q_idx in matching_qs {
                            let q = &graph.phased_subpaths[q_idx];
                            let matched = if problem.phased_is_non_contig_only[q_idx] {
                                new_recent.ends_with(q.edge_seq.as_slice())
                            } else {
                                matches_full_edge_suffix(
                                    &ws.beams,
                                    v,
                                    b_idx,
                                    eid,
                                    q.edge_seq.as_slice(),
                                )
                            };
                            if matched {
                                phased_bonus += ws.row_gain[problem.phased_row_start + q_idx];
                            }
                        }

                        ws.to_push.push(BeamState {
                            score: st.score + e_gain + u_gain + phased_bonus - trans_pen,
                            recent_non_contig: new_recent,
                            prev: Some((v, b_idx, eid)),
                        });
                    }
                    ws.beams[u].append(&mut ws.to_push);
                }
                EdgeKind::SourceToExon => {}
            }
        }
    }

    ws.sink_cands.sort_by(|a, b| b.score.total_cmp(&a.score));

    let mut out = Vec::new();
    let mut picked_hashes = HashSet::new();
    let mut topo_counts: HashMap<u64, usize> = HashMap::new();
    let mut deferred: Vec<(f64, Vec<usize>)> = Vec::new();
    let mut term_subchains: Vec<(f64, Vec<usize>)> = Vec::new();
    for cand in &ws.sink_cands {
        let edge_seq = reconstruct_edges(&ws.beams, csr.source_node, cand);
        let h_seq = hash_edge_seq(&edge_seq);
        if !ws.contains_existing(existing_paths, &edge_seq) && picked_hashes.insert(h_seq) {
            let h_nc_opt = hash_non_contig_chain(graph, &edge_seq);
            let h_nc = h_nc_opt.unwrap_or(0x517c_c1b7_2722_0a95u64);
            let is_dead_end_subchain = h_nc_opt
                .map(|ch| {
                    !ws.seen_intron_chains.contains_key(&ch)
                        && (csr.out_non_snk_deg[cand.last_node] == 0
                            || edge_seq
                                .first()
                                .map(|&eid| csr.in_non_src_deg[graph.edges[eid].to] == 0)
                                .unwrap_or(false))
                })
                .unwrap_or(false);

            let cnt = topo_counts.entry(h_nc).or_insert(0);
            if *cnt < 2 {
                *cnt += 1;
                if out.len() < 10 {
                    out.push((cand.score, edge_seq));
                } else if is_dead_end_subchain && term_subchains.len() < 2 && cand.score > 0.0 {
                    term_subchains.push((cand.score, edge_seq));
                }
            } else if deferred.len() < 8 {
                deferred.push((cand.score, edge_seq));
            }
        }
    }
    for item in term_subchains {
        if out.len() >= 12 {
            break;
        }
        out.push(item);
    }
    for item in deferred {
        if out.len() >= 10 {
            break;
        }
        out.push(item);
    }
    out
}

/// Computes positive weighted residual matrix `resid_mat[r][s] = max(0, c_r^{(s)} - mu_r^{(s)}) * omega_r`.
pub fn compute_resid_mat(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    existing_paths: &[FlowPath],
    w: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let n = problem.n_samples;
    let r_count = problem.num_rows;
    let mut resid_mat = vec![vec![0.0f64; n]; r_count];
    if n == 0 || r_count == 0 {
        return resid_mat;
    }

    let path_rows: Vec<Vec<usize>> = existing_paths
        .iter()
        .map(|p| problem.path_rows(graph, p))
        .collect();
    let mut mu = vec![0.0f64; r_count];

    for s in 0..n {
        mu.fill(0.0);
        for (k, p_rows) in path_rows.iter().enumerate() {
            let wks = w.get(k).and_then(|row| row.get(s)).copied().unwrap_or(0.0);
            if wks > 0.0 {
                for &r in p_rows {
                    mu[r] += wks;
                }
            }
        }
        let target = &problem.targets[s];
        for r in 0..r_count {
            let c = target[r] as f64;
            let m = mu[r];
            if c > m {
                resid_mat[r][s] = (c - m) * problem.weights_omega[r];
            }
        }
    }

    resid_mat
}

/// Computes flat residual matrix inside `ws.resid_flat` without allocation.
pub fn compute_resid_flat_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
    w: &[Vec<f64>],
) {
    let n = problem.n_samples;
    let r_count = problem.num_rows;
    ws.resid_flat.resize(r_count * n, 0.0);
    ws.resid_flat.fill(0.0);
    if n == 0 || r_count == 0 {
        return;
    }
    ws.mu.resize(r_count, 0.0);
    for s in 0..n {
        ws.mu.fill(0.0);
        for (k, p) in existing_paths.iter().enumerate() {
            let wks = w.get(k).and_then(|row| row.get(s)).copied().unwrap_or(0.0);
            if wks > 0.0 {
                problem.path_rows_into(graph, p, &mut ws.temp_rows);
                for &r in &ws.temp_rows {
                    ws.mu[r] += wks;
                }
            }
        }
        let target = &problem.flat_targets[s * r_count..(s + 1) * r_count];
        for r in 0..r_count {
            let c = target[r];
            let m = ws.mu[r];
            if c > m {
                ws.resid_flat[r * n + s] = (c - m) * problem.weights_omega[r];
            }
        }
    }
}

/// Returns `true` iff any `Splice` edge with positive residual is not covered by `existing_paths`.
pub fn has_uncovered_splice_edges(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    existing_paths: &[FlowPath],
    resid_mat: &[Vec<f64>],
) -> bool {
    let mut covered_edges = vec![0u8; graph.edges.len()];
    for p in existing_paths {
        for &eid in &p.edges {
            covered_edges[eid] = 1;
        }
    }
    for e in &graph.edges {
        if e.kind == EdgeKind::Splice && covered_edges[e.id] == 0 {
            if let Some(r) = problem.edge_row_idx[e.id] {
                if resid_mat[r].iter().sum::<f64>() > 0.0 {
                    return true;
                }
            }
        }
    }
    false
}

/// Fast CSR + workspace check for uncovered `Splice` edges using `ws.resid_flat`.
pub fn has_uncovered_splice_edges_ws(
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
) -> bool {
    let n = csr.n_samples;
    ws.covered_edges.fill(0);
    for p in existing_paths {
        for &eid in &p.edges {
            ws.covered_edges[eid] = 1;
        }
    }
    for (&eid, &r) in csr.splice_eids.iter().zip(csr.splice_rows.iter()) {
        if ws.covered_edges[eid] == 0 {
            let row = &ws.resid_flat[r * n..(r + 1) * n];
            if row.iter().sum::<f64>() > 0.0 {
                return true;
            }
        }
    }
    false
}

/// Identifies all `Splice` edges with positive residual not covered by `existing_paths`
/// (sorted descending by residual support, capped at top 16) and runs a constrained
/// `Source -> u0 -> eid -> v0 -> Sink` DAG DP along each uncovered edge's direction `u_eid`.
pub fn price_unexplained_splice_paths(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    existing_paths: &[FlowPath],
    resid_mat: &[Vec<f64>],
) -> Vec<FlowPath> {
    let csr = CsrGraph::from_problem(problem, graph);
    let mut ws = PricingWorkspace::new(problem, graph);
    let n = problem.n_samples;
    ws.resid_flat.resize(problem.num_rows * n, 0.0);
    for (r, row) in resid_mat.iter().enumerate() {
        for (s, &v) in row.iter().enumerate().take(n) {
            ws.resid_flat[r * n + s] = v;
        }
    }
    price_unexplained_splice_paths_ws(problem, graph, &csr, &mut ws, existing_paths)
}

/// Fast CSR + workspace version of `price_unexplained_splice_paths` reusing `ws.resid_flat`.
pub fn price_unexplained_splice_paths_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
) -> Vec<FlowPath> {
    let n = csr.n_samples;
    let num_exons = csr.num_exons;
    if n == 0 || num_exons == 0 || ws.resid_flat.is_empty() {
        return Vec::new();
    }

    ws.covered_edges.fill(0);
    for p in existing_paths {
        for &eid in &p.edges {
            ws.covered_edges[eid] = 1;
        }
    }

    let mut uncovered: Vec<(f64, usize)> = Vec::new();
    for (&eid, &r) in csr.splice_eids.iter().zip(csr.splice_rows.iter()) {
        if ws.covered_edges[eid] == 0 {
            let r_sum: f64 = ws.resid_flat[r * n..(r + 1) * n].iter().sum();
            if r_sum > 0.0 {
                uncovered.push((r_sum, eid));
            }
        }
    }
    if uncovered.is_empty() {
        return Vec::new();
    }

    uncovered.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    uncovered.truncate(16);

    ws.reset_existing_set(graph, existing_paths);
    let mut out_cands: Vec<(f64, FlowPath)> = Vec::new();

    for &(_, target_eid) in &uncovered {
        let Some(r_eid) = problem.edge_row_idx[target_eid] else {
            continue;
        };
        ws.u_dir.resize(n, 0.0);
        ws.u_dir
            .copy_from_slice(&ws.resid_flat[r_eid * n..(r_eid + 1) * n]);
        if !normalize_nonneg(&mut ws.u_dir) {
            continue;
        }

        let target_edge = &graph.edges[target_eid];
        let u0 = target_edge.from;
        let v0 = target_edge.to;
        if u0 >= num_exons || v0 >= num_exons || u0 >= v0 {
            continue;
        }

        let mut ref_cov = 0.0f64;
        for (s, &u_s) in ws.u_dir.iter().enumerate().take(n) {
            ref_cov += u_s * (target_edge.cov_per_sample.get(s).copied().unwrap_or(0.0) as f64);
        }
        let ref_cov = ref_cov.max(1.0);

        let dp_res =
            constrained_edge_dp_ws(problem, graph, csr, ws, target_eid, u0, v0, ref_cov, false)
                .or_else(|| {
                    if csr.has_any_retained {
                        constrained_edge_dp_ws(
                            problem, graph, csr, ws, target_eid, u0, v0, ref_cov, true,
                        )
                    } else {
                        None
                    }
                });

        if let Some((score, edge_seq)) = dp_res {
            if let Some(ext_seq) = extend_to_full_length_backbone(graph, csr, &edge_seq) {
                let eh = hash_edge_seq(&ext_seq);
                if !ws.contains_existing(existing_paths, &ext_seq) && ws.seen_new_hashes.insert(eh)
                {
                    if let Some(fp) = problem.build_flow_path(graph, ext_seq, false, None) {
                        out_cands.push((score + 0.5, fp));
                    }
                }
            }
            let h = hash_edge_seq(&edge_seq);
            if !ws.contains_existing(existing_paths, &edge_seq) && ws.seen_new_hashes.insert(h) {
                if let Some(fp) = problem.build_flow_path(graph, edge_seq, false, None) {
                    out_cands.push((score, fp));
                }
            }
        }
    }

    out_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    out_cands.into_iter().map(|(_, fp)| fp).collect()
}

/// Rescues EVERY kept `Splice` edge `eid` with positive support not yet covered by `existing_paths`,
/// pairing each uncovered edge with its highest-support compatible `Source -> ... -> eid -> ... -> Sink`
/// extension so no valid kept intron is ever omitted from the candidate pool.
pub fn rescue_uncovered_splice_paths_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
) -> Vec<FlowPath> {
    let n = csr.n_samples;
    let num_exons = csr.num_exons;
    if n == 0 || num_exons == 0 {
        return Vec::new();
    }

    ws.covered_edges.fill(0);
    for p in existing_paths {
        for &eid in &p.edges {
            ws.covered_edges[eid] = 1;
        }
    }

    let mut uncovered: Vec<(f64, usize)> = Vec::new();
    for (&eid, _) in csr.splice_eids.iter().zip(csr.splice_rows.iter()) {
        if ws.covered_edges[eid] == 0 {
            let cov_sum: f64 = graph.edges[eid]
                .cov_per_sample
                .iter()
                .map(|&c| c.max(0.0) as f64)
                .sum();
            if cov_sum > 0.0 {
                uncovered.push((cov_sum, eid));
            }
        }
    }
    if uncovered.is_empty() {
        return Vec::new();
    }

    uncovered.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ws.reset_existing_set(graph, existing_paths);
    let mut out_cands: Vec<FlowPath> = Vec::new();

    for &(_, target_eid) in &uncovered {
        if ws.covered_edges[target_eid] != 0 {
            continue;
        }
        let target_edge = &graph.edges[target_eid];
        let u0 = target_edge.from;
        let v0 = target_edge.to;
        if u0 >= num_exons || v0 >= num_exons || u0 >= v0 {
            continue;
        }

        ws.u_dir.resize(n, 0.0);
        let mut dir_ok = false;
        if let Some(r_eid) = problem.edge_row_idx[target_eid] {
            if !ws.resid_flat.is_empty() {
                ws.u_dir
                    .copy_from_slice(&ws.resid_flat[r_eid * n..(r_eid + 1) * n]);
                dir_ok = normalize_nonneg(&mut ws.u_dir);
            }
        }
        if !dir_ok {
            for (s, u_s) in ws.u_dir.iter_mut().enumerate().take(n) {
                *u_s = target_edge
                    .cov_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0) as f64;
            }
            if !normalize_nonneg(&mut ws.u_dir) {
                continue;
            }
        }

        let mut ref_cov = 0.0f64;
        for (s, &u_s) in ws.u_dir.iter().enumerate().take(n) {
            ref_cov += u_s * (target_edge.cov_per_sample.get(s).copied().unwrap_or(0.0) as f64);
        }
        let ref_cov = ref_cov.max(1.0);

        let dp_res =
            constrained_edge_dp_ws(problem, graph, csr, ws, target_eid, u0, v0, ref_cov, false)
                .or_else(|| {
                    if csr.has_any_retained {
                        constrained_edge_dp_ws(
                            problem, graph, csr, ws, target_eid, u0, v0, ref_cov, true,
                        )
                    } else {
                        None
                    }
                });

        if let Some((_, edge_seq)) = dp_res {
            if let Some(ext_seq) = extend_to_full_length_backbone(graph, csr, &edge_seq) {
                let eh = hash_edge_seq(&ext_seq);
                if !ws.contains_existing(existing_paths, &ext_seq) && ws.seen_new_hashes.insert(eh)
                {
                    for &eid in &ext_seq {
                        ws.covered_edges[eid] = 1;
                    }
                    if let Some(fp) = problem.build_flow_path(graph, ext_seq, false, None) {
                        out_cands.push(fp);
                    }
                }
            }
            let h = hash_edge_seq(&edge_seq);
            if !ws.contains_existing(existing_paths, &edge_seq) && ws.seen_new_hashes.insert(h) {
                for &eid in &edge_seq {
                    ws.covered_edges[eid] = 1;
                }
                if let Some(fp) = problem.build_flow_path(graph, edge_seq, false, None) {
                    out_cands.push(fp);
                }
            }
        }
    }

    out_cands
}

#[allow(clippy::too_many_arguments)]
fn constrained_edge_dp_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    target_eid: usize,
    u0: usize,
    v0: usize,
    ref_cov: f64,
    allow_retained: bool,
) -> Option<(f64, Vec<usize>)> {
    let n = csr.n_samples;
    let num_exons = csr.num_exons;

    // Precompute node_scores & edge_scores ONCE for this u_dir
    for v in 0..num_exons {
        let res_v = dot_f64(&ws.u_dir, &ws.resid_flat[v * n..(v + 1) * n]);
        let cov_v = dot_f64(&ws.u_dir, &csr.exon_cov_per_sample[v * n..(v + 1) * n]);
        let mut sc = 0.1 * res_v.min(ref_cov) + 0.02 * cov_v.min(ref_cov);
        if cov_v > 10.0 * ref_cov {
            sc -= 25.0 * (cov_v / ref_cov).ln();
        }
        ws.node_scores[v] = sc;
    }

    for v in 0..num_exons {
        let es_start = csr.out_head[v];
        let es_end = csr.out_head[v + 1];
        for epos in es_start..es_end {
            let kind = csr.out_kind[epos];
            if !matches!(
                kind,
                EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
            ) {
                continue;
            }
            let eid = csr.out_eid[epos];
            let cov_e = dot_f64(&ws.u_dir, &csr.out_cov_per_sample[epos * n..(epos + 1) * n]);
            let r_edge = csr.out_row_idx[epos];
            let res_e = if r_edge >= 0 {
                let ru = r_edge as usize;
                dot_f64(&ws.u_dir, &ws.resid_flat[ru * n..(ru + 1) * n])
            } else {
                0.0
            };

            let mut sc = match kind {
                EdgeKind::Splice => res_e.min(ref_cov) + 0.05 * cov_e.min(ref_cov),
                EdgeKind::RetainedIntron => {
                    if csr.out_has_parallel_splice[epos] {
                        0.15 * res_e.min(ref_cov)
                    } else {
                        0.40 * res_e.min(ref_cov) + 0.01 * cov_e.min(ref_cov)
                    }
                }
                EdgeKind::Contiguous => 0.25 * res_e.min(ref_cov) + 0.02 * cov_e.min(ref_cov),
                _ => 0.0,
            };
            if cov_e > 10.0 * ref_cov {
                sc -= 50.0 * (cov_e / ref_cov).ln();
            } else if kind == EdgeKind::Splice && cov_e < 0.1 * ref_cov {
                sc -= 20.0;
            }
            ws.edge_scores[eid] = sc;
        }
    }

    for b in &mut ws.beams {
        b.clear();
    }

    // Phase 1: Forward beam DP over 0..=u0 from SourceToExon to u0
    let src_s = csr.out_head[csr.source_node];
    let src_e = csr.out_head[csr.source_node + 1];
    for epos in src_s..src_e {
        if csr.out_kind[epos] != EdgeKind::SourceToExon {
            continue;
        }
        let v = csr.out_to[epos];
        if v > u0 || v >= num_exons {
            continue;
        }
        let eid = csr.out_eid[epos];
        let score = ws.node_scores[v] - csr.source_mdl - csr.source_pen_start[v];
        ws.beams[v].push(BeamState {
            score,
            recent_non_contig: SmallVec::new(),
            prev: Some((csr.source_node, 0, eid)),
        });
    }

    for v in 0..u0 {
        if ws.beams[v].is_empty() {
            continue;
        }
        prune_beam_ws(&mut ws.beams[v], &mut ws.deduped, BEAM_WIDTH);
        let v_mdl = csr.v_mdl[v];
        let es_start = csr.out_head[v];
        let es_end = csr.out_head[v + 1];

        for epos in es_start..es_end {
            let kind = csr.out_kind[epos];
            if !matches!(
                kind,
                EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
            ) || (!allow_retained && kind == EdgeKind::RetainedIntron)
            {
                continue;
            }
            let u = csr.out_to[epos];
            if u <= v || u > u0 {
                continue;
            }
            let eid = csr.out_eid[epos];
            let es = ws.edge_scores[eid];
            let ns = ws.node_scores[u];
            let trans_pen = match kind {
                EdgeKind::Contiguous => 0.25 * v_mdl,
                EdgeKind::Splice => 0.75 * v_mdl,
                EdgeKind::RetainedIntron => {
                    if csr.out_has_parallel_splice[epos] {
                        2.5 * v_mdl + 4.0
                    } else {
                        1.5 * v_mdl + 1.5
                    }
                }
                _ => 0.75 * v_mdl,
            };
            let ph_s = csr.phased_head[eid];
            let ph_e = csr.phased_head[eid + 1];
            let matching_qs = &csr.phased_list[ph_s..ph_e];

            ws.to_push.clear();
            for (b_idx, st) in ws.beams[v].iter().enumerate() {
                let mut new_recent = st.recent_non_contig.clone();
                let mut phased_bonus = 0.0f64;
                if kind != EdgeKind::Contiguous {
                    new_recent.push(eid);
                    if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                        new_recent.remove(0);
                    }
                }
                for &q_idx in matching_qs {
                    let q = &graph.phased_subpaths[q_idx];
                    let matched = if problem.phased_is_non_contig_only[q_idx] {
                        new_recent.ends_with(q.edge_seq.as_slice())
                    } else {
                        matches_full_edge_suffix(&ws.beams, v, b_idx, eid, q.edge_seq.as_slice())
                    };
                    if matched {
                        let rq = problem.phased_row_start + q_idx;
                        let q_res = dot_f64(&ws.u_dir, &ws.resid_flat[rq * n..(rq + 1) * n]);
                        phased_bonus += q_res.min(ref_cov);
                    }
                }
                ws.to_push.push(BeamState {
                    score: st.score + es + ns + phased_bonus - trans_pen,
                    recent_non_contig: new_recent,
                    prev: Some((v, b_idx, eid)),
                });
            }
            ws.beams[u].append(&mut ws.to_push);
        }
    }

    if ws.beams[u0].is_empty() {
        return None;
    }
    prune_beam_ws(&mut ws.beams[u0], &mut ws.deduped, BEAM_WIDTH);

    // Phase 2: Cross target_eid (u0 -> v0) and run DP from v0 to ExonToSink
    let u0_mdl = csr.v_mdl[u0];
    let es_target = ws.edge_scores[target_eid];
    let ns_v0 = ws.node_scores[v0];
    let ph_s = csr.phased_head[target_eid];
    let ph_e = csr.phased_head[target_eid + 1];
    let matching_qs_target = &csr.phased_list[ph_s..ph_e];

    ws.to_push.clear();
    for (b_idx, st) in ws.beams[u0].iter().enumerate() {
        let mut new_recent = st.recent_non_contig.clone();
        new_recent.push(target_eid);
        if new_recent.len() > MAX_PHASING_SPAN_EXONS {
            new_recent.remove(0);
        }
        let mut phased_bonus = 0.0f64;
        for &q_idx in matching_qs_target {
            let q = &graph.phased_subpaths[q_idx];
            let matched = if problem.phased_is_non_contig_only[q_idx] {
                new_recent.ends_with(q.edge_seq.as_slice())
            } else {
                matches_full_edge_suffix(&ws.beams, u0, b_idx, target_eid, q.edge_seq.as_slice())
            };
            if matched {
                let rq = problem.phased_row_start + q_idx;
                let q_res = dot_f64(&ws.u_dir, &ws.resid_flat[rq * n..(rq + 1) * n]);
                phased_bonus += q_res.min(ref_cov);
            }
        }
        ws.to_push.push(BeamState {
            score: st.score + es_target + ns_v0 + phased_bonus - u0_mdl,
            recent_non_contig: new_recent,
            prev: Some((u0, b_idx, target_eid)),
        });
    }
    ws.beams[v0].append(&mut ws.to_push);

    ws.sink_cands.clear();
    for v in v0..num_exons {
        if ws.beams[v].is_empty() {
            continue;
        }
        prune_beam_ws(&mut ws.beams[v], &mut ws.deduped, BEAM_WIDTH);
        let v_mdl = csr.v_mdl[v];
        let es_start = csr.out_head[v];
        let es_end = csr.out_head[v + 1];

        for epos in es_start..es_end {
            let kind = csr.out_kind[epos];
            let eid = csr.out_eid[epos];
            match kind {
                EdgeKind::ExonToSink => {
                    let pen_end_total = csr.sink_pen_end[v];
                    for (b_idx, st) in ws.beams[v].iter().enumerate() {
                        ws.sink_cands.push(SinkCandidate {
                            score: st.score - v_mdl - pen_end_total,
                            last_node: v,
                            beam_idx: b_idx,
                            sink_edge: eid,
                        });
                    }
                }
                EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron => {
                    if !allow_retained && kind == EdgeKind::RetainedIntron {
                        continue;
                    }
                    let u = csr.out_to[epos];
                    if u <= v || u >= num_exons {
                        continue;
                    }
                    let es = ws.edge_scores[eid];
                    let ns = ws.node_scores[u];
                    let trans_pen = match kind {
                        EdgeKind::Contiguous => 0.25 * v_mdl,
                        EdgeKind::Splice => 0.75 * v_mdl,
                        EdgeKind::RetainedIntron => {
                            if csr.out_has_parallel_splice[epos] {
                                2.5 * v_mdl + 4.0
                            } else {
                                1.5 * v_mdl + 1.5
                            }
                        }
                        _ => 0.75 * v_mdl,
                    };
                    let ph_s = csr.phased_head[eid];
                    let ph_e = csr.phased_head[eid + 1];
                    let matching_qs = &csr.phased_list[ph_s..ph_e];

                    ws.to_push.clear();
                    for (b_idx, st) in ws.beams[v].iter().enumerate() {
                        let mut new_recent = st.recent_non_contig.clone();
                        let mut phased_bonus = 0.0f64;
                        if kind != EdgeKind::Contiguous {
                            new_recent.push(eid);
                            if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                                new_recent.remove(0);
                            }
                        }
                        for &q_idx in matching_qs {
                            let q = &graph.phased_subpaths[q_idx];
                            let matched = if problem.phased_is_non_contig_only[q_idx] {
                                new_recent.ends_with(q.edge_seq.as_slice())
                            } else {
                                matches_full_edge_suffix(
                                    &ws.beams,
                                    v,
                                    b_idx,
                                    eid,
                                    q.edge_seq.as_slice(),
                                )
                            };
                            if matched {
                                let rq = problem.phased_row_start + q_idx;
                                let q_res =
                                    dot_f64(&ws.u_dir, &ws.resid_flat[rq * n..(rq + 1) * n]);
                                phased_bonus += q_res.min(ref_cov);
                            }
                        }
                        ws.to_push.push(BeamState {
                            score: st.score + es + ns + phased_bonus - trans_pen,
                            recent_non_contig: new_recent,
                            prev: Some((v, b_idx, eid)),
                        });
                    }
                    ws.beams[u].append(&mut ws.to_push);
                }
                EdgeKind::SourceToExon => {}
            }
        }
    }

    let best = ws
        .sink_cands
        .iter()
        .max_by(|a, b| a.score.total_cmp(&b.score))?
        .clone();
    let edge_seq = reconstruct_edges(&ws.beams, csr.source_node, &best);
    Some((best.score, edge_seq))
}

fn prune_beam_ws(beam: &mut Vec<BeamState>, deduped: &mut Vec<BeamState>, width: usize) {
    if beam.len() <= 1 {
        return;
    }
    beam.sort_by(|a, b| {
        a.recent_non_contig
            .cmp(&b.recent_non_contig)
            .then_with(|| b.score.total_cmp(&a.score))
    });
    deduped.clear();
    for st in beam.drain(..) {
        if let Some(last) = deduped.last() {
            if last.recent_non_contig == st.recent_non_contig {
                continue;
            }
        }
        deduped.push(st);
    }
    deduped.sort_by(|a, b| b.score.total_cmp(&a.score));
    deduped.truncate(width);
    std::mem::swap(beam, deduped);
}

fn matches_full_edge_suffix(
    beams: &[Vec<BeamState>],
    prev_node: usize,
    prev_beam_idx: usize,
    last_eid: usize,
    needle: &[usize],
) -> bool {
    if needle.is_empty() || *needle.last().unwrap() != last_eid {
        return false;
    }
    let mut idx = needle.len() - 1;
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    while idx > 0 {
        idx -= 1;
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, eid)) = st.prev else {
            return false;
        };
        if eid != needle[idx] {
            return false;
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    true
}

fn reconstruct_edges(
    beams: &[Vec<BeamState>],
    source_node: usize,
    cand: &SinkCandidate,
) -> Vec<usize> {
    let mut rev_edges = vec![cand.sink_edge];
    let mut cur_node = cand.last_node;
    let mut cur_bidx = cand.beam_idx;

    while cur_node != source_node {
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            break;
        };
        let Some((pn, pb, eid)) = st.prev else {
            break;
        };
        rev_edges.push(eid);
        cur_node = pn;
        cur_bidx = pb;
    }

    rev_edges.reverse();
    rev_edges
}

#[derive(Clone)]
struct BnState {
    score: f64,
    raw_bn: f64,
    sum_cap: f64,
    step_cnt: u32,
    phased_cnt: u32,
    start_p: f64,
    weak_start: bool,
    recent_non_contig: SmallVec<[usize; 6]>,
    prev: Option<(usize, usize, usize)>,
}

/// StringTie-style iterative bottleneck-capacity flow peeling pass (`allow_retained = false`
/// when `Splice` edges exist): collects cohort-pooled dominant spliced paths AND (when `N > 1`
/// and `max_seeds > 1`) per-sample bottleneck seeds for active samples so rare `1-of-N` and
/// sample-specific alternative splice isoforms never get buried in pooled capacities.
pub fn peel_bottleneck_spliced_paths_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    existing_paths: &[FlowPath],
    max_seeds: usize,
) -> Vec<FlowPath> {
    let n = csr.n_samples;
    let num_exons = csr.num_exons;
    if n == 0 || num_exons == 0 || max_seeds == 0 {
        return Vec::new();
    }

    let allow_retained = !csr.has_any_splice;
    let mut existing_hashes: HashMap<u64, SmallVec<[usize; 2]>> = HashMap::new();
    for (idx, p) in existing_paths.iter().enumerate() {
        existing_hashes
            .entry(hash_edge_seq(&p.edges))
            .or_default()
            .push(idx);
    }
    let mut seen_hashes: HashSet<u64> = HashSet::new();
    let total_budget = if n > 1 && max_seeds > 1 {
        max_seeds.max(24)
    } else {
        max_seeds
    };
    let mut out_seeds: Vec<FlowPath> = Vec::with_capacity(total_budget);

    let mut beams: Vec<Vec<BnState>> = vec![Vec::new(); num_exons];
    let mut deduped: Vec<BnState> = Vec::with_capacity(16);
    let mut to_push: Vec<BnState> = Vec::with_capacity(16);

    // 1. Cohort-pooled bottleneck peeling
    let mut rem_node_cap: Vec<f64> = (0..num_exons)
        .map(|v| csr.exon_cov_per_sample[v * n..(v + 1) * n].iter().sum())
        .collect();
    let mut rem_edge_cap: Vec<f64> = graph
        .edges
        .iter()
        .map(|e| e.cov_per_sample.iter().map(|&c| c.max(0.0) as f64).sum())
        .collect();

    peel_bottleneck_with_caps(
        problem,
        graph,
        csr,
        existing_paths,
        &existing_hashes,
        &mut seen_hashes,
        &mut rem_node_cap,
        &mut rem_edge_cap,
        allow_retained,
        max_seeds,
        &mut beams,
        &mut deduped,
        &mut to_push,
        &mut out_seeds,
    );

    // 2. Hybrid per-sample bottleneck peeling for N > 1 cohorts (recovers 1-of-N & sample-specific isoforms)
    if n > 1 && max_seeds > 1 && out_seeds.len() < total_budget {
        for s in 0..n {
            if out_seeds.len() >= total_budget {
                break;
            }
            let sample_has_splice = !csr.has_any_splice
                || graph.edges.iter().any(|e| {
                    e.kind == EdgeKind::Splice
                        && e.cov_per_sample.get(s).copied().unwrap_or(0.0) >= 1.0
                });
            if !sample_has_splice {
                continue;
            }
            for v in 0..num_exons {
                rem_node_cap[v] = csr.exon_cov_per_sample[v * n + s];
            }
            for (eid, e) in graph.edges.iter().enumerate() {
                rem_edge_cap[eid] = e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
            }
            // Peel off capacities already represented by existing_paths or cohort seeds in sample s
            for path_list in [existing_paths, out_seeds.as_slice()] {
                for p in path_list {
                    if p.edges.len() < 2 {
                        continue;
                    }
                    let mut p_bn = f64::INFINITY;
                    for &nid in &p.nodes {
                        p_bn = p_bn.min(rem_node_cap[nid]);
                    }
                    for &eid in &p.edges[1..p.edges.len() - 1] {
                        p_bn = p_bn.min(rem_edge_cap[eid]);
                    }
                    if p_bn.is_finite() && p_bn >= 1.0 {
                        for &nid in &p.nodes {
                            rem_node_cap[nid] = (rem_node_cap[nid] - p_bn).max(0.0);
                        }
                        for &eid in &p.edges[1..p.edges.len() - 1] {
                            rem_edge_cap[eid] = (rem_edge_cap[eid] - p_bn).max(0.0);
                        }
                    }
                }
            }

            let per_sample_cap = 4.min(total_budget - out_seeds.len());
            peel_bottleneck_with_caps(
                problem,
                graph,
                csr,
                existing_paths,
                &existing_hashes,
                &mut seen_hashes,
                &mut rem_node_cap,
                &mut rem_edge_cap,
                allow_retained,
                per_sample_cap,
                &mut beams,
                &mut deduped,
                &mut to_push,
                &mut out_seeds,
            );
        }
    }

    out_seeds
}

#[allow(clippy::too_many_arguments)]
fn peel_bottleneck_with_caps(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    existing_paths: &[FlowPath],
    existing_hashes: &HashMap<u64, SmallVec<[usize; 2]>>,
    seen_hashes: &mut HashSet<u64>,
    rem_node_cap: &mut [f64],
    rem_edge_cap: &mut [f64],
    allow_retained: bool,
    rounds: usize,
    beams: &mut [Vec<BnState>],
    deduped: &mut Vec<BnState>,
    to_push: &mut Vec<BnState>,
    out_seeds: &mut Vec<FlowPath>,
) {
    let num_exons = csr.num_exons;
    for _round in 0..rounds {
        for b in beams.iter_mut() {
            b.clear();
        }

        let src_s = csr.out_head[csr.source_node];
        let src_e = csr.out_head[csr.source_node + 1];
        for epos in src_s..src_e {
            if csr.out_kind[epos] != EdgeKind::SourceToExon {
                continue;
            }
            let v = csr.out_to[epos];
            if v >= num_exons || rem_node_cap[v] < 1.0 {
                continue;
            }
            let eid = csr.out_eid[epos];
            let bn = rem_node_cap[v];
            let weak_s = csr.node_is_weak_start[v];
            let eff_bn = if weak_s { 0.25 * bn } else { bn };
            beams[v].push(BnState {
                score: eff_bn,
                raw_bn: bn,
                sum_cap: bn,
                step_cnt: 1,
                phased_cnt: 0,
                start_p: csr.node_p_start[v],
                weak_start: weak_s,
                recent_non_contig: SmallVec::new(),
                prev: Some((csr.source_node, 0, eid)),
            });
        }

        let mut best_sink: Option<(f64, f64, usize, usize, usize)> = None; // (score, raw_bn, last_v, b_idx, sink_eid)

        for v in 0..num_exons {
            if beams[v].is_empty() {
                continue;
            }
            // Deduplicate by recent_non_contig keeping highest score, cap at 8
            if beams[v].len() > 1 {
                beams[v].sort_by(|a, b| {
                    a.recent_non_contig
                        .cmp(&b.recent_non_contig)
                        .then_with(|| b.score.total_cmp(&a.score))
                });
                deduped.clear();
                for st in beams[v].drain(..) {
                    if let Some(last) = deduped.last() {
                        if last.recent_non_contig == st.recent_non_contig {
                            continue;
                        }
                    }
                    deduped.push(st);
                }
                deduped.sort_by(|a, b| b.score.total_cmp(&a.score));
                deduped.truncate(8);
                std::mem::swap(&mut beams[v], deduped);
            }

            let es_start = csr.out_head[v];
            let es_end = csr.out_head[v + 1];
            for epos in es_start..es_end {
                let kind = csr.out_kind[epos];
                let eid = csr.out_eid[epos];
                match kind {
                    EdgeKind::ExonToSink => {
                        let weak_e = csr.node_is_weak_end[v];
                        let p_end = csr.node_p_end[v];
                        for (b_idx, st) in beams[v].iter().enumerate() {
                            if st.raw_bn < 1.0 {
                                continue;
                            }
                            let mut eff = st.raw_bn;
                            if st.weak_start {
                                eff *= 0.25;
                            }
                            if weak_e {
                                eff *= 0.25;
                            }
                            let bp_factor = 0.7 + 0.3 * st.start_p * p_end;
                            let mean_cap = st.sum_cap / (st.step_cnt.max(1) as f64);
                            let final_score =
                                eff * bp_factor * (1.0 + 0.25 * (st.phased_cnt as f64))
                                    - 0.01 * (st.step_cnt as f64)
                                    + 1e-4 * mean_cap;
                            if best_sink
                                .as_ref()
                                .map(|b| final_score > b.0)
                                .unwrap_or(true)
                            {
                                best_sink = Some((final_score, st.raw_bn, v, b_idx, eid));
                            }
                        }
                    }
                    EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron => {
                        if !allow_retained && kind == EdgeKind::RetainedIntron {
                            continue;
                        }
                        let u = csr.out_to[epos];
                        if u <= v || u >= num_exons {
                            continue;
                        }
                        let edge_cap = rem_edge_cap[eid];
                        let node_cap = rem_node_cap[u];
                        let step_cap = edge_cap.min(node_cap);
                        if step_cap < 1.0 {
                            continue;
                        }

                        let ph_s = csr.phased_head[eid];
                        let ph_e = csr.phased_head[eid + 1];
                        let matching_qs = &csr.phased_list[ph_s..ph_e];

                        to_push.clear();
                        for (b_idx, st) in beams[v].iter().enumerate() {
                            let new_raw_bn = st.raw_bn.min(step_cap);
                            let mut new_recent = st.recent_non_contig.clone();
                            let mut new_phased = st.phased_cnt;
                            if kind != EdgeKind::Contiguous {
                                new_recent.push(eid);
                                if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                                    new_recent.remove(0);
                                }
                            }
                            for &q_idx in matching_qs {
                                let q = &graph.phased_subpaths[q_idx];
                                let matched = if problem.phased_is_non_contig_only[q_idx] {
                                    new_recent.ends_with(q.edge_seq.as_slice())
                                } else {
                                    let mut idx = q.edge_seq.len();
                                    let mut ok = idx > 0 && q.edge_seq[idx - 1] == eid;
                                    if ok {
                                        idx -= 1;
                                        let mut cn = v;
                                        let mut cb = b_idx;
                                        while idx > 0 {
                                            idx -= 1;
                                            if let Some(prev_st) =
                                                beams.get(cn).and_then(|b| b.get(cb))
                                            {
                                                if let Some((pn, pb, peid)) = prev_st.prev {
                                                    if peid == q.edge_seq[idx] {
                                                        cn = pn;
                                                        cb = pb;
                                                        continue;
                                                    }
                                                }
                                            }
                                            ok = false;
                                            break;
                                        }
                                    }
                                    ok
                                };
                                if matched {
                                    new_phased += 1;
                                }
                            }
                            let new_steps = st.step_cnt + 1;
                            let new_sum = st.sum_cap + edge_cap + node_cap;
                            let eff = if st.weak_start {
                                0.25 * new_raw_bn
                            } else {
                                new_raw_bn
                            };
                            let mean_cap = new_sum / (new_steps as f64);
                            let sc = eff * (1.0 + 0.25 * (new_phased as f64))
                                - 0.01 * (new_steps as f64)
                                + 1e-4 * mean_cap;
                            to_push.push(BnState {
                                score: sc,
                                raw_bn: new_raw_bn,
                                sum_cap: new_sum,
                                step_cnt: new_steps,
                                phased_cnt: new_phased,
                                start_p: st.start_p,
                                weak_start: st.weak_start,
                                recent_non_contig: new_recent,
                                prev: Some((v, b_idx, eid)),
                            });
                        }
                        beams[u].append(to_push);
                    }
                    EdgeKind::SourceToExon => {}
                }
            }
        }

        let Some((_, peel_bn, last_v, last_bidx, sink_eid)) = best_sink else {
            break;
        };
        if peel_bn < 1.0 {
            break;
        }

        let mut rev_edges = vec![sink_eid];
        let mut cur_node = last_v;
        let mut cur_bidx = last_bidx;
        while cur_node != csr.source_node {
            let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
                break;
            };
            let Some((pn, pb, eid)) = st.prev else {
                break;
            };
            rev_edges.push(eid);
            cur_node = pn;
            cur_bidx = pb;
        }
        rev_edges.reverse();

        // Subtract bottleneck capacity from traversed nodes & internal edges
        for &eid in &rev_edges[1..rev_edges.len().saturating_sub(1)] {
            rem_edge_cap[eid] = (rem_edge_cap[eid] - peel_bn).max(0.0);
        }
        for &eid in &rev_edges {
            let to = graph.edges[eid].to;
            if to < num_exons {
                rem_node_cap[to] = (rem_node_cap[to] - peel_bn).max(0.0);
            }
        }

        if let Some(ext_seq) = extend_to_full_length_backbone(graph, csr, &rev_edges) {
            let eh = hash_edge_seq(&ext_seq);
            let ext_exists = existing_hashes
                .get(&eh)
                .map(|idxs| idxs.iter().any(|&idx| existing_paths[idx].edges == ext_seq))
                .unwrap_or(false);
            if !ext_exists && seen_hashes.insert(eh) {
                if let Some(fp) = problem.build_flow_path(graph, ext_seq, false, None) {
                    out_seeds.push(fp);
                }
            }
        }

        let h = hash_edge_seq(&rev_edges);
        let already_exists = existing_hashes
            .get(&h)
            .map(|idxs| {
                idxs.iter()
                    .any(|&idx| existing_paths[idx].edges == rev_edges)
            })
            .unwrap_or(false);
        if !already_exists && seen_hashes.insert(h) {
            if let Some(fp) = problem.build_flow_path(graph, rev_edges, false, None) {
                out_seeds.push(fp);
            }
        }
    }
}

/// Extends a mid-gene path starting/ending at a weak internal node (where `in_spliced_deg > 0`
/// and `in_edge_cov > 0.70 * exon_cov`, or `out_spliced_deg > 0` and `out_edge_cov > 0.70 * exon_cov`)
/// along the highest-support spliced/contiguous upstream/downstream backbone to a genuine terminal.
fn extend_to_full_length_backbone(
    graph: &SpliceGraph,
    csr: &CsrGraph,
    edge_seq: &[usize],
) -> Option<Vec<usize>> {
    let num_exons = csr.num_exons;
    if edge_seq.len() < 2 || num_exons == 0 {
        return None;
    }
    let first_eid = edge_seq[0];
    let last_eid = *edge_seq.last().unwrap();
    let start_v = graph.edges[first_eid].to;
    let end_v = graph.edges[last_eid].from;
    if start_v >= num_exons || end_v >= num_exons || start_v > end_v {
        return None;
    }

    let mut need_left = csr.in_non_src_deg[start_v] > 0
        && csr.in_edge_cov[start_v] > 0.70 * csr.exon_cov_sum[start_v].max(1e-6);
    let mut effective_start_pos = 0usize; // index in edge_seq whose `.to` is extended left
    let mut effective_start_v = start_v;

    // Also rescue paths whose leading Contiguous edge chain walks out of a minor intronic
    // cut into an internal exon `m` with a dominant (>= 2x) incoming Splice edge (CONF.G24.5).
    if !need_left && edge_seq.len() >= 3 && csr.node_p_start[start_v] < 0.50 {
        for (pos, &eid) in edge_seq.iter().enumerate().take(edge_seq.len() - 1).skip(1) {
            if graph.edges[eid].kind != EdgeKind::Contiguous {
                break;
            }
            let m = graph.edges[eid].to;
            let contig_cov: f64 = graph.edges[eid]
                .cov_per_sample
                .iter()
                .map(|&c| c.max(0.0) as f64)
                .sum();
            let mut max_in_splice_cov = 0.0f64;
            for ipos in csr.in_head[m]..csr.in_head[m + 1] {
                if csr.in_kind[ipos] == EdgeKind::Splice {
                    max_in_splice_cov = max_in_splice_cov.max(csr.in_cov_sum[ipos]);
                }
            }
            if max_in_splice_cov >= 2.0 * contig_cov.max(1.0) && m > 0 {
                need_left = true;
                effective_start_pos = pos;
                effective_start_v = m;
                break;
            }
        }
    }

    let need_right = csr.out_non_snk_deg[end_v] > 0
        && csr.out_edge_cov[end_v] > 0.70 * csr.exon_cov_sum[end_v].max(1e-6);
    if !need_left && !need_right {
        return None;
    }
    let allow_retained = !csr.has_any_splice;

    let mut left_edges: Option<Vec<usize>> = None;
    if need_left && effective_start_v > 0 {
        let mut dp: Vec<Option<(f64, f64)>> = vec![None; effective_start_v + 1];
        let mut next_hop: Vec<Option<(usize, usize)>> = vec![None; effective_start_v + 1];
        dp[effective_start_v] = Some((0.0, csr.exon_cov_sum[effective_start_v].max(1.0)));

        for u in (1..=effective_start_v).rev() {
            let Some((sc_u, bn_u)) = dp[u] else {
                continue;
            };
            let inc_s = csr.in_head[u];
            let inc_e = csr.in_head[u + 1];
            for pos in inc_s..inc_e {
                let kind = csr.in_kind[pos];
                if !allow_retained && kind == EdgeKind::RetainedIntron {
                    continue;
                }
                let v = csr.in_from[pos];
                if v >= u {
                    continue;
                }
                let eid = csr.in_eid[pos];
                let ecov = csr.in_cov_sum[pos];
                let ncov = csr.exon_cov_sum[v];
                let step_cap = ecov.min(ncov).max(0.0);
                let new_bn = bn_u.min(step_cap);
                let bridge_pen = if ecov < 0.05 * csr.exon_cov_sum[u].max(1.0) {
                    6.0
                } else {
                    0.0
                };
                let step_pen = match kind {
                    EdgeKind::Contiguous => 0.10,
                    EdgeKind::Splice => 0.25,
                    _ => 4.0,
                };
                let step_sc = 0.5 * step_cap.ln_1p() + 0.5 * new_bn.ln_1p() - step_pen - bridge_pen;
                let cand_sc = sc_u + step_sc;
                if dp[v].map(|(cur, _)| cand_sc > cur).unwrap_or(true) {
                    dp[v] = Some((cand_sc, new_bn));
                    next_hop[v] = Some((u, eid));
                }
            }
        }

        let mut best_src: Option<(f64, usize, usize)> = None;
        let src_s = csr.out_head[csr.source_node];
        let src_e = csr.out_head[csr.source_node + 1];
        for epos in src_s..src_e {
            if csr.out_kind[epos] != EdgeKind::SourceToExon {
                continue;
            }
            let v = csr.out_to[epos];
            if v >= effective_start_v {
                continue;
            }
            let Some((sc_v, bn_v)) = dp[v] else {
                continue;
            };
            if bn_v < 1.0 {
                continue;
            }
            let term_bonus = if csr.in_spliced_deg[v] == 0 {
                5.0
            } else if csr.in_edge_cov[v] <= 0.65 * csr.exon_cov_sum[v].max(1e-6) {
                2.5
            } else {
                0.0
            };
            let total_sc = sc_v - csr.source_pen_start[v] + term_bonus;
            if best_src.as_ref().map(|b| total_sc > b.0).unwrap_or(true) {
                best_src = Some((total_sc, v, csr.out_eid[epos]));
            }
        }

        if let Some((_, mut cur_v, src_eid)) = best_src {
            let mut prefix = vec![src_eid];
            while cur_v < effective_start_v {
                if let Some((nv, eid)) = next_hop[cur_v] {
                    prefix.push(eid);
                    cur_v = nv;
                } else {
                    break;
                }
            }
            if cur_v == effective_start_v && prefix.len() > 1 {
                left_edges = Some(prefix);
            }
        }
    }

    let mut right_edges: Option<Vec<usize>> = None;
    if need_right && end_v + 1 < num_exons {
        let len = num_exons - end_v;
        let mut dp: Vec<Option<(f64, f64)>> = vec![None; len];
        let mut prev_hop: Vec<Option<(usize, usize)>> = vec![None; len];
        dp[0] = Some((0.0, csr.exon_cov_sum[end_v].max(1.0)));

        for v in end_v..num_exons {
            let Some((sc_v, bn_v)) = dp[v - end_v] else {
                continue;
            };
            let es_s = csr.out_head[v];
            let es_e = csr.out_head[v + 1];
            for epos in es_s..es_e {
                let kind = csr.out_kind[epos];
                if !matches!(
                    kind,
                    EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
                ) || (!allow_retained && kind == EdgeKind::RetainedIntron)
                {
                    continue;
                }
                let u = csr.out_to[epos];
                if u <= v || u >= num_exons {
                    continue;
                }
                let eid = csr.out_eid[epos];
                let ecov = csr.out_cov_sum[epos];
                let ncov = csr.exon_cov_sum[u];
                let step_cap = ecov.min(ncov).max(0.0);
                let new_bn = bn_v.min(step_cap);
                let bridge_pen = if ecov < 0.05 * csr.exon_cov_sum[v].max(1.0) {
                    6.0
                } else {
                    0.0
                };
                let step_pen = match kind {
                    EdgeKind::Contiguous => 0.10,
                    EdgeKind::Splice => 0.25,
                    _ => 4.0,
                };
                let step_sc = 0.5 * step_cap.ln_1p() + 0.5 * new_bn.ln_1p() - step_pen - bridge_pen;
                let cand_sc = sc_v + step_sc;
                if dp[u - end_v].map(|(cur, _)| cand_sc > cur).unwrap_or(true) {
                    dp[u - end_v] = Some((cand_sc, new_bn));
                    prev_hop[u - end_v] = Some((v, eid));
                }
            }
        }

        let mut best_sink: Option<(f64, usize, usize)> = None;
        for v in (end_v + 1)..num_exons {
            let Some((sc_v, bn_v)) = dp[v - end_v] else {
                continue;
            };
            if bn_v < 1.0 {
                continue;
            }
            let es_s = csr.out_head[v];
            let es_e = csr.out_head[v + 1];
            for epos in es_s..es_e {
                if csr.out_kind[epos] != EdgeKind::ExonToSink {
                    continue;
                }
                let term_bonus = if csr.out_spliced_deg[v] == 0 {
                    5.0
                } else if csr.out_edge_cov[v] <= 0.65 * csr.exon_cov_sum[v].max(1e-6) {
                    2.5
                } else {
                    0.0
                };
                let total_sc = sc_v - csr.sink_pen_end[v] + term_bonus;
                if best_sink.as_ref().map(|b| total_sc > b.0).unwrap_or(true) {
                    best_sink = Some((total_sc, v, csr.out_eid[epos]));
                }
            }
        }

        if let Some((_, mut cur_v, sink_eid)) = best_sink {
            let mut rev_suffix = vec![sink_eid];
            while cur_v > end_v {
                if let Some((pv, eid)) = prev_hop[cur_v - end_v] {
                    rev_suffix.push(eid);
                    cur_v = pv;
                } else {
                    break;
                }
            }
            if cur_v == end_v && rev_suffix.len() > 1 {
                rev_suffix.reverse();
                right_edges = Some(rev_suffix);
            }
        }
    }

    if left_edges.is_none() && right_edges.is_none() {
        return None;
    }

    let mut ext = Vec::with_capacity(edge_seq.len() + 16);
    if let Some(lp) = left_edges {
        ext.extend(lp);
        if edge_seq.len() > effective_start_pos + 2 {
            ext.extend_from_slice(&edge_seq[effective_start_pos + 1..edge_seq.len() - 1]);
        }
    } else {
        ext.push(first_eid);
        if edge_seq.len() > 2 {
            ext.extend_from_slice(&edge_seq[1..edge_seq.len() - 1]);
        }
    }
    if let Some(rp) = right_edges {
        ext.extend(rp);
    } else {
        ext.push(last_eid);
    }

    if ext == edge_seq {
        None
    } else {
        Some(ext)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CohortCalibration, ExonNode, GraphEdge, RnaCalibration};

    #[test]
    fn truncated_residual_dp_with_internal_splice_continuation_generates_full_length_path() {
        // 4-exon Plus gene: E0(100..200) -> E1(500..600) -> E2(900..1000) -> E3(1300..1400)
        // Plus an alternative internal exon E1b(700..800): E0 -> E1b -> E2 -> E3.
        // Suppose E1 and E2 carry internal SourceToExon / ExonToSink loops (so residual DP could
        // emit a truncated mid-gene subchain [Source->E1->E2->Sink]), where in_edge_cov > 0.7 * exon_cov
        // and out_edge_cov > 0.7 * exon_cov. Full-length backbone extension MUST generate [E0, E1, E2, E3].
        let exons = vec![
            ExonNode {
                id: 0,
                start: 100,
                end: 200,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.9,
                p_tes: 0.0,
                cov_per_sample: vec![50.0],
                cov_cv_per_sample: vec![0.0],
                adj_intron_cov_per_sample: vec![0.0],
            },
            ExonNode {
                id: 1,
                start: 500,
                end: 600,
                is_tss_candidate: true,
                is_tes_candidate: false,
                p_tss: 0.2,
                p_tes: 0.0,
                cov_per_sample: vec![40.0],
                cov_cv_per_sample: vec![0.0],
                adj_intron_cov_per_sample: vec![0.0],
            },
            ExonNode {
                id: 2,
                start: 900,
                end: 1000,
                is_tss_candidate: false,
                is_tes_candidate: true,
                p_tss: 0.0,
                p_tes: 0.2,
                cov_per_sample: vec![50.0],
                cov_cv_per_sample: vec![0.0],
                adj_intron_cov_per_sample: vec![0.0],
            },
            ExonNode {
                id: 3,
                start: 1300,
                end: 1400,
                is_tss_candidate: false,
                is_tes_candidate: true,
                p_tss: 0.0,
                p_tes: 0.9,
                cov_per_sample: vec![50.0],
                cov_cv_per_sample: vec![0.0],
                adj_intron_cov_per_sample: vec![0.0],
            },
        ];
        let src = 4;
        let snk = 5;
        let mk = |id, from, to, kind, cov| GraphEdge {
            id,
            from,
            to,
            kind,
            cov_per_sample: vec![cov],
            eff_len: 1.0,
            overhang_entropy: 0.0,
            junc_canonical_logodds: 2.5,
            junc_active_sample_frac: 1.0,
            junc_support: cov,
            junc_phasing_ratio: 0.0,
        };
        let edges = vec![
            mk(0, src, 0, EdgeKind::SourceToExon, 50.0), // eid 0
            mk(1, src, 1, EdgeKind::SourceToExon, 40.0), // eid 1 (weak internal start)
            mk(2, 0, 1, EdgeKind::Splice, 40.0),         // eid 2
            mk(3, 1, 2, EdgeKind::Splice, 40.0),         // eid 3
            mk(4, 2, 3, EdgeKind::Splice, 50.0),         // eid 4
            mk(5, 2, snk, EdgeKind::ExonToSink, 50.0),   // eid 5 (weak internal stop)
            mk(6, 3, snk, EdgeKind::ExonToSink, 50.0),   // eid 6
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            strand: Strand::Plus,
            start: 100,
            end: 1400,
            guide_transcripts: vec![],
            source_node: src,
            sink_node: snk,
            exons,
            edges,
            phased_subpaths: vec![],
            locus_bg_per_sample: vec![0.05],
            has_nascent_locus: false,
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.1,
            ..Default::default()
        });

        let problem = FlowProblem::from_graph(&graph, &calib);
        let csr = CsrGraph::from_problem(&problem, &graph);

        // Truncated subchain [Source->E1, E1->E2, E2->Sink]
        let truncated = vec![1usize, 3, 5];
        let ext = extend_to_full_length_backbone(&graph, &csr, &truncated)
            .expect("expected full-length extension from truncated mid-gene subchain");
        assert_eq!(ext, vec![0, 2, 3, 4, 6]);

        // Also verify rescue_uncovered_splice_paths_ws emits full-length [0, 2, 3, 4, 6] when eid 3 is uncovered
        let mut ws = PricingWorkspace::new(&problem, &graph);
        let mut rescued = rescue_uncovered_splice_paths_ws(&problem, &graph, &csr, &mut ws, &[]);
        // Full-length path covers eids 2, 3, 4 and reaches true Source/Sink (0 .. 6)
        assert!(
            rescued.iter().any(|fp| fp.edges == vec![0, 2, 3, 4, 6]),
            "expected rescued full-length path [0, 2, 3, 4, 6], got {:?}",
            rescued.iter().map(|p| &p.edges).collect::<Vec<_>>()
        );
        rescued.clear();
    }
}
