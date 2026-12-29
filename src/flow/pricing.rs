use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::flow::irls::{dot_f64, FlowPath, FlowProblem};
use crate::types::{
    EdgeKind, SpliceGraph, Strand, BEAM_WIDTH, MAX_LOCUS_PATHS_CAP, MAX_PHASING_SPAN_EXONS,
};

#[derive(Clone, Copy, Debug)]
pub struct PhasingCommitment {
    pub anchor_eid: usize,
    pub expected_out_eid: usize,
    pub q_head: usize,
    pub q_tail: usize,
    pub is_long_read: bool,
    pub is_snv_phased: bool,
    pub is_gapped: bool,
    pub max_gap_bp: u32,
    pub q_max_sample: f64,
}

#[derive(Clone)]
struct BeamState {
    score: f64,
    edge_bloom: u64,
    node_bloom: u64,
    recent_non_contig: SmallVec<[u32; 6]>,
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
#[derive(Clone)]
pub struct FlatPairMap {
    keys: Vec<u64>,
    vals: Vec<f64>,
    mask: usize,
}

impl FlatPairMap {
    #[inline]
    fn pack(a: usize, b: usize) -> u64 {
        ((a as u64) << 32) | (b as u64)
    }

    #[inline]
    fn hash_u64(k: u64) -> usize {
        ((k ^ (k >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    fn from_map(map: HashMap<(usize, usize), f64>) -> Self {
        if map.is_empty() {
            return Self {
                keys: vec![u64::MAX; 1],
                vals: vec![0.0; 1],
                mask: 0,
            };
        }
        let cap = (map.len() * 2 + 1).next_power_of_two().max(16);
        let mask = cap - 1;
        let mut keys = vec![u64::MAX; cap];
        let mut vals = vec![0.0; cap];
        for ((a, b), v) in map {
            let k = Self::pack(a, b);
            let mut idx = Self::hash_u64(k) & mask;
            while keys[idx] != u64::MAX {
                idx = (idx + 1) & mask;
            }
            keys[idx] = k;
            vals[idx] = v;
        }
        Self { keys, vals, mask }
    }

    #[inline]
    pub fn get(&self, pair: &(usize, usize)) -> Option<&f64> {
        let k = Self::pack(pair.0, pair.1);
        let mut idx = Self::hash_u64(k) & self.mask;
        loop {
            let slot = self.keys[idx];
            if slot == k {
                return Some(&self.vals[idx]);
            }
            if slot == u64::MAX {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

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
    pub in_edge_cov_per_sample: Vec<f64>,
    pub out_edge_cov_per_sample: Vec<f64>,
    pub min_in_frac: Vec<f64>,
    pub min_out_frac: Vec<f64>,
    pub in_spliced_deg: Vec<usize>,
    pub out_spliced_deg: Vec<usize>,
    pub in_non_src_deg: Vec<usize>,
    pub out_non_snk_deg: Vec<usize>,
    pub exon_cov_per_sample: Vec<f64>,
    pub edge_cov_per_sample_by_eid: Vec<f64>,
    pub phased_counts_flat: Vec<f64>,
    pub phased_q_max_sample: Vec<f64>,
    pub phased_head: Vec<usize>,
    pub phased_list: Vec<usize>,
    pub phased_bloom_mask: Vec<u64>,
    pub phased_pair_support: FlatPairMap,
    pub commit_q_indices: Vec<usize>,
    pub phased_commit_at_node: Vec<Vec<PhasingCommitment>>,
    pub phased_upstream_for_edge: Vec<Vec<PhasingCommitment>>,
    /// Per-edge SNV trans-haplotype incompatibilities indexed by `edge_b`: `(edge_a, total_cnt, tc_idx)`.
    pub snv_trans_for_edge: Vec<Vec<(usize, f64, usize)>>,
    pub snv_trans_counts_flat: Vec<f64>,
    pub splice_eids: Vec<usize>,
    pub splice_rows: Vec<usize>,
}

impl CsrGraph {
    pub fn from_problem(problem: &FlowProblem, graph: &SpliceGraph) -> Self {
        let num_exons = graph.exons.len();
        let n_samples = problem.n_samples;
        let num_nodes_total = problem.out_edges.len();
        let total_edges_in_csr: usize = problem.out_edges.iter().map(|v| v.len()).sum();

        let (exon_cov, in_edge_cov, out_edge_cov, in_edge_cov_per_sample, out_edge_cov_per_sample) =
            compute_node_edge_covs(graph, n_samples);
        let eps = 1e-4f64;

        let mut v_mdl = Vec::with_capacity(num_exons);
        let mut source_pen_start = Vec::with_capacity(num_exons);
        let mut sink_pen_end = Vec::with_capacity(num_exons);
        let mut node_p_start = Vec::with_capacity(num_exons);
        let mut node_p_end = Vec::with_capacity(num_exons);
        let mut node_is_weak_start = Vec::with_capacity(num_exons);
        let mut node_is_weak_end = Vec::with_capacity(num_exons);
        let mut min_in_frac = Vec::with_capacity(num_exons);
        let mut min_out_frac = Vec::with_capacity(num_exons);
        let mut exon_cov_per_sample = Vec::with_capacity(num_exons * n_samples);

        for v in 0..num_exons {
            v_mdl.push((problem.out_deg[v].max(1) as f64).ln());
            let (p_start, p_end) = match graph.strand {
                Strand::Minus => (graph.exons[v].p_tes, graph.exons[v].p_tss),
                Strand::Plus | Strand::Unstranded => (graph.exons[v].p_tss, graph.exons[v].p_tes),
            };
            node_p_start.push(p_start as f64);
            node_p_end.push(p_end as f64);

            // Max-over-sample flow surplus (equivalently min incoming/outgoing edge fraction
            // across active samples) so 1-of-N shorter nested isoforms are not buried by
            // cohort-summed internal-boundary penalties.
            let mut best_in_frac = f64::INFINITY;
            let mut best_out_frac = f64::INFINITY;
            for s in 0..n_samples {
                let ec_s = graph.exons[v]
                    .cov_per_sample
                    .get(s)
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0) as f64;
                exon_cov_per_sample.push(ec_s);
                let active_thr = (2.0 * problem.mu_bgs[s]).max(1.0);
                if ec_s >= active_thr {
                    let inf_s = in_edge_cov_per_sample[v * n_samples + s] / ec_s.max(1e-6);
                    let outf_s = out_edge_cov_per_sample[v * n_samples + s] / ec_s.max(1e-6);
                    best_in_frac = best_in_frac.min(inf_s);
                    best_out_frac = best_out_frac.min(outf_s);
                }
            }
            let in_frac = if best_in_frac.is_finite() {
                best_in_frac
            } else {
                in_edge_cov[v] / exon_cov[v].max(1e-6)
            };
            let out_frac = if best_out_frac.is_finite() {
                best_out_frac
            } else {
                out_edge_cov[v] / exon_cov[v].max(1e-6)
            };
            min_in_frac.push(in_frac);
            min_out_frac.push(out_frac);

            node_is_weak_start.push(in_frac > 0.25 && p_start < 0.45);
            node_is_weak_end.push(out_frac > 0.25 && p_end < 0.45);
            let pen_s = -(p_start as f64).max(eps).ln();
            let int_s = internal_boundary_pen(p_start as f64, in_frac);
            source_pen_start.push(pen_s + int_s);

            let pen_e = -(p_end as f64).max(eps).ln();
            let int_e = internal_boundary_pen(p_end as f64, out_frac);
            sink_pen_end.push(pen_e + int_e);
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
        let mut edge_cov_per_sample_by_eid = vec![0.0f64; num_edges * n_samples];
        for (eid, e) in graph.edges.iter().enumerate() {
            for s in 0..n_samples {
                edge_cov_per_sample_by_eid[eid * n_samples + s] =
                    e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
            }
        }

        let num_phased = graph.phased_subpaths.len();
        let mut phased_counts_flat = vec![0.0f64; num_phased * n_samples];
        let mut phased_q_max_sample = vec![0.0f64; num_phased];
        let mut phased_pair_support: HashMap<(usize, usize), f64> = HashMap::new();
        let mut phased_commit_at_node: Vec<Vec<PhasingCommitment>> = vec![Vec::new(); num_exons];
        let mut phased_upstream_for_edge: Vec<Vec<PhasingCommitment>> = vec![Vec::new(); num_edges];

        // Deduplicate strong phasing commitments by `(anchor_eid, expected_out_eid, flags, max_gap_bp)`
        // while preserving the exact list of `q_idx`s per unique pair in `commit_q_indices`.
        // This eliminates O(Q * L^2) duplicate scans on deep multi-exon long-read loci while staying
        // 100% bit-for-bit mathematically identical to scanning every raw `(q_idx, a, b)` triple.
        type CommitKey = (usize, usize, bool, bool, bool, u32);
        let mut commit_map: HashMap<CommitKey, (usize, f64, bool, bool)> = HashMap::new();
        let mut commit_groups_meta: Vec<(CommitKey, f64, bool, bool, usize)> = Vec::new();
        let mut commit_groups_qs: Vec<Vec<usize>> = Vec::new();

        for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
            let mut q_total = 0.0f64;
            let mut q_max_sample = 0.0f64;
            for s in 0..n_samples {
                let c = q.counts_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                phased_counts_flat[q_idx * n_samples + s] = c;
                q_total += c;
                q_max_sample = q_max_sample.max(c);
            }
            phased_q_max_sample[q_idx] = q_max_sample;
            if q.edge_seq.len() < 2 || q_total <= 0.0 {
                continue;
            }
            let max_gap_bp = problem.phased_max_gap_bp[q_idx];
            // SNV cis-phased subpaths provide POSITIVE support & certification ONLY (a biallelic
            // alternative branch expressed from both haplotypes is NOT incompatible with an H0 branch;
            // explicit negative exclusion is enforced strictly via `graph.snv_trans_conflicts`).
            let strong = !q.is_snv_phased
                && ((q.is_long_read && q_total >= 1.0) || (!q.is_long_read && q_total >= 2.0));
            for i in 0..q.edge_seq.len() {
                let a = q.edge_seq[i];
                let Some(ea) = graph.edges.get(a) else {
                    continue;
                };
                if ea.kind == EdgeKind::Contiguous {
                    continue;
                }
                for &b in &q.edge_seq[(i + 1)..] {
                    let Some(eb) = graph.edges.get(b) else {
                        continue;
                    };
                    if eb.kind == EdgeKind::Contiguous {
                        continue;
                    }
                    *phased_pair_support.entry((a, b)).or_insert(0.0) += q_total;
                    if strong {
                        let v_fork = eb.from;
                        let add_node = v_fork < num_exons && out_non_snk_deg[v_fork] >= 2;
                        let add_up = b < num_edges
                            && ((ea.from < num_exons && out_non_snk_deg[ea.from] >= 2)
                                || (ea.to < num_exons && in_non_src_deg[ea.to] >= 2));
                        if add_node || add_up {
                            let eff_gap = if q.is_gapped && !q.is_snv_phased {
                                max_gap_bp
                            } else {
                                u32::MAX
                            };
                            let key: CommitKey =
                                (a, b, q.is_long_read, q.is_snv_phased, q.is_gapped, eff_gap);
                            if let Some(entry) = commit_map.get_mut(&key) {
                                let g_id = entry.0;
                                entry.1 = entry.1.max(q_max_sample);
                                entry.2 |= add_node;
                                entry.3 |= add_up;
                                commit_groups_meta[g_id].1 =
                                    commit_groups_meta[g_id].1.max(q_max_sample);
                                commit_groups_meta[g_id].2 |= add_node;
                                commit_groups_meta[g_id].3 |= add_up;
                                if commit_groups_qs[g_id].last().copied() != Some(q_idx) {
                                    commit_groups_qs[g_id].push(q_idx);
                                }
                            } else {
                                let g_id = commit_groups_meta.len();
                                commit_map.insert(key, (g_id, q_max_sample, add_node, add_up));
                                commit_groups_meta.push((
                                    key,
                                    q_max_sample,
                                    add_node,
                                    add_up,
                                    v_fork,
                                ));
                                commit_groups_qs.push(vec![q_idx]);
                            }
                        }
                    }
                }
            }
        }

        let total_commit_qs: usize = commit_groups_qs.iter().map(|v| v.len()).sum();
        let mut commit_q_indices: Vec<usize> = Vec::with_capacity(total_commit_qs);
        for (g_id, ((a, b, is_lr, is_snv, is_gap, eff_gap), max_qs, add_node, add_up, v_fork)) in
            commit_groups_meta.into_iter().enumerate()
        {
            let q_head = commit_q_indices.len();
            commit_q_indices.extend_from_slice(&commit_groups_qs[g_id]);
            let q_tail = commit_q_indices.len();
            let commit = PhasingCommitment {
                anchor_eid: a,
                expected_out_eid: b,
                q_head,
                q_tail,
                is_long_read: is_lr,
                is_snv_phased: is_snv,
                is_gapped: is_gap,
                max_gap_bp: eff_gap,
                q_max_sample: max_qs,
            };
            if add_node {
                phased_commit_at_node[v_fork].push(commit);
            }
            if add_up {
                phased_upstream_for_edge[b].push(commit);
            }
        }

        let n_tc = graph.snv_trans_conflicts.len();
        let mut snv_trans_for_edge: Vec<Vec<(usize, f64, usize)>> = vec![Vec::new(); num_edges];
        let mut snv_trans_counts_flat = vec![0.0f64; n_tc * n_samples];
        for (tc_idx, tc) in graph.snv_trans_conflicts.iter().enumerate() {
            let mut tot = 0.0f64;
            for s in 0..n_samples {
                let c = tc.counts_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
                snv_trans_counts_flat[tc_idx * n_samples + s] = c;
                tot += c;
            }
            if tot > 0.0 && tc.edge_a < num_edges && tc.edge_b < num_edges {
                snv_trans_for_edge[tc.edge_b].push((tc.edge_a, tot, tc_idx));
            }
        }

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

        let mut phased_bloom_mask = Vec::with_capacity(graph.phased_subpaths.len());
        for q in &graph.phased_subpaths {
            let mut m = 0u64;
            let len = q.edge_seq.len();
            for &eid in &q.edge_seq[..len.saturating_sub(1)] {
                m |= 1u64 << (eid & 63);
            }
            phased_bloom_mask.push(m);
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
            in_edge_cov_per_sample,
            out_edge_cov_per_sample,
            min_in_frac,
            min_out_frac,
            in_spliced_deg,
            out_spliced_deg,
            in_non_src_deg,
            out_non_snk_deg,
            exon_cov_per_sample,
            edge_cov_per_sample_by_eid,
            phased_counts_flat,
            phased_q_max_sample,
            phased_head,
            phased_list,
            phased_bloom_mask,
            phased_pair_support: FlatPairMap::from_map(phased_pair_support),
            commit_q_indices,
            phased_commit_at_node,
            phased_upstream_for_edge,
            snv_trans_for_edge,
            snv_trans_counts_flat,
            splice_eids,
            splice_rows,
        }
    }

    /// Direction-projected start boundary penalty using active-sample flow surplus in direction `u_dir`.
    #[inline]
    pub fn dir_source_pen_start(&self, v: usize, u_dir: &[f64]) -> f64 {
        self.dir_source_pen_start_proj(v, u_dir, None)
    }

    /// Fast `basis_s`-aware start boundary penalty avoiding O(N) dot products for unit directions.
    #[inline]
    pub fn dir_source_pen_start_proj(
        &self,
        v: usize,
        u_dir: &[f64],
        basis_s: Option<usize>,
    ) -> f64 {
        let n = self.n_samples;
        let ex_u = dir_proj(
            u_dir,
            basis_s,
            &self.exon_cov_per_sample[v * n..(v + 1) * n],
        );
        let in_frac = if ex_u > 1e-6 {
            let in_u = dir_proj(
                u_dir,
                basis_s,
                &self.in_edge_cov_per_sample[v * n..(v + 1) * n],
            );
            in_u / ex_u
        } else {
            self.min_in_frac[v]
        };
        let p_s = self.node_p_start[v];
        -p_s.max(1e-4).ln() + internal_boundary_pen(p_s, in_frac)
    }

    /// Direction-projected end boundary penalty using active-sample flow surplus in direction `u_dir`.
    #[inline]
    pub fn dir_sink_pen_end(&self, v: usize, u_dir: &[f64]) -> f64 {
        self.dir_sink_pen_end_proj(v, u_dir, None)
    }

    /// Fast `basis_s`-aware end boundary penalty avoiding O(N) dot products for unit directions.
    #[inline]
    pub fn dir_sink_pen_end_proj(&self, v: usize, u_dir: &[f64], basis_s: Option<usize>) -> f64 {
        let n = self.n_samples;
        let ex_u = dir_proj(
            u_dir,
            basis_s,
            &self.exon_cov_per_sample[v * n..(v + 1) * n],
        );
        let out_frac = if ex_u > 1e-6 {
            let out_u = dir_proj(
                u_dir,
                basis_s,
                &self.out_edge_cov_per_sample[v * n..(v + 1) * n],
            );
            out_u / ex_u
        } else {
            self.min_out_frac[v]
        };
        let p_e = self.node_p_end[v];
        -p_e.max(1e-4).ln() + internal_boundary_pen(p_e, out_frac)
    }

    /// Per-sample weak-start check for sample `s` (protects 1-of-N nested shorter isoforms).
    #[inline]
    pub fn sample_is_weak_start(&self, v: usize, s: usize) -> bool {
        let n = self.n_samples;
        let ec = self.exon_cov_per_sample[v * n + s];
        let inf = if ec > 1e-6 {
            self.in_edge_cov_per_sample[v * n + s] / ec
        } else {
            self.min_in_frac[v]
        };
        inf > 0.25 && self.node_p_start[v] < 0.45
    }

    /// Per-sample weak-end check for sample `s` (protects 1-of-N proximal TES isoforms).
    #[inline]
    pub fn sample_is_weak_end(&self, v: usize, s: usize) -> bool {
        let n = self.n_samples;
        let ec = self.exon_cov_per_sample[v * n + s];
        let outf = if ec > 1e-6 {
            self.out_edge_cov_per_sample[v * n + s] / ec
        } else {
            self.min_out_frac[v]
        };
        outf > 0.25 && self.node_p_end[v] < 0.45
    }
}

#[inline]
fn internal_boundary_pen(p_bound: f64, adj_frac: f64) -> f64 {
    if p_bound < 0.55 {
        if adj_frac > 0.65 {
            8.0 * (1.0 - p_bound)
        } else if adj_frac > 0.20 {
            3.0 * (1.0 - p_bound)
        } else {
            0.0
        }
    } else {
        0.0
    }
}

/// Reusable arena workspace eliminating heap churn across DP, SVD, and residual computations.
pub struct PricingWorkspace {
    pub resid_flat: Vec<f64>,
    grad_flat: Vec<f64>,
    overpred_flat: Vec<f64>,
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
    edge_cov_u: Vec<f64>,
    edge_res_u: Vec<f64>,
    phased_res_u: Vec<f64>,
    phased_cnt_u: Vec<f64>,
    q_eff_buf: Vec<f64>,
    q_gain_buf: Vec<f64>,
    q_strong_buf: Vec<u8>,
    anchor_seen_stamp: Vec<u32>,
    anchor_stamp_cur: u32,
    covered_edges: Vec<u8>,
    existing_hashes: HashMap<u64, SmallVec<[usize; 2]>>,
    seen_new_hashes: HashSet<u64>,
    seen_intron_chains: HashMap<u64, usize>,
    dp_picked_hashes: HashSet<u64>,
    dp_topo_counts: HashMap<u64, usize>,
    dp_deferred: Vec<(f64, Vec<usize>)>,
    dp_term_subchains: Vec<(f64, Vec<usize>)>,
    temp_rows: Vec<usize>,
    existing_flat_rows: Vec<usize>,
    existing_row_offsets: Vec<usize>,
}

impl PricingWorkspace {
    pub fn new(problem: &FlowProblem, graph: &SpliceGraph) -> Self {
        let num_exons = graph.exons.len();
        let n = problem.n_samples;
        let r_count = problem.num_rows;
        Self {
            resid_flat: vec![0.0; r_count * n],
            grad_flat: vec![0.0; r_count * n],
            overpred_flat: vec![0.0; r_count * n],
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
            edge_cov_u: vec![0.0; graph.edges.len()],
            edge_res_u: vec![0.0; graph.edges.len()],
            phased_res_u: vec![0.0; graph.phased_subpaths.len()],
            phased_cnt_u: vec![0.0; graph.phased_subpaths.len()],
            q_eff_buf: vec![0.0; graph.phased_subpaths.len()],
            q_gain_buf: vec![0.0; graph.phased_subpaths.len()],
            q_strong_buf: vec![0; graph.phased_subpaths.len()],
            anchor_seen_stamp: vec![0; graph.edges.len()],
            anchor_stamp_cur: 0,
            covered_edges: vec![0; graph.edges.len()],
            existing_hashes: HashMap::new(),
            seen_new_hashes: HashSet::new(),
            seen_intron_chains: HashMap::new(),
            dp_picked_hashes: HashSet::new(),
            dp_topo_counts: HashMap::new(),
            dp_deferred: Vec::with_capacity(8),
            dp_term_subchains: Vec::with_capacity(2),
            temp_rows: Vec::with_capacity(num_exons + 16),
            existing_flat_rows: Vec::new(),
            existing_row_offsets: Vec::new(),
        }
    }

    fn index_existing_rows(
        &mut self,
        problem: &FlowProblem,
        graph: &SpliceGraph,
        paths: &[FlowPath],
    ) {
        self.existing_flat_rows.clear();
        self.existing_row_offsets.clear();
        self.existing_row_offsets.reserve(paths.len() + 1);
        self.existing_row_offsets.push(0);
        for p in paths {
            problem.path_rows_into(graph, p, &mut self.temp_rows);
            self.existing_flat_rows.extend_from_slice(&self.temp_rows);
            self.existing_row_offsets
                .push(self.existing_flat_rows.len());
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
    price_next_path_capped_ws(problem, graph, csr, ws, existing_paths, w, usize::MAX)
}

/// Fast CSR + workspace-reusing `price_next_path` building at most `cap` top-scoring `FlowPath`s.
pub fn price_next_path_capped_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
    w: &[Vec<f64>],
    cap: usize,
) -> Vec<FlowPath> {
    if cap == 0 {
        return Vec::new();
    }
    let n = problem.n_samples;
    let r_count = problem.num_rows;
    if n == 0 || r_count == 0 || csr.num_exons == 0 {
        return Vec::new();
    }

    // 1. Compute resid_flat, grad_flat (positive), and mild signed overpred_flat (m > c)
    ws.resid_flat.resize(r_count * n, 0.0);
    ws.resid_flat.fill(0.0);
    ws.grad_flat.resize(r_count * n, 0.0);
    ws.grad_flat.fill(0.0);
    ws.overpred_flat.resize(r_count * n, 0.0);
    ws.overpred_flat.fill(0.0);
    ws.mu.resize(r_count, 0.0);
    ws.index_existing_rows(problem, graph, existing_paths);

    for s in 0..n {
        ws.mu.fill(0.0);
        for k in 0..existing_paths.len() {
            let wks = w.get(k).and_then(|row| row.get(s)).copied().unwrap_or(0.0);
            if wks > 0.0 {
                let rs = ws.existing_row_offsets[k];
                let re = ws.existing_row_offsets[k + 1];
                for &r in &ws.existing_flat_rows[rs..re] {
                    ws.mu[r] += wks * problem.row_scale(s, r);
                }
            }
        }
        let alpha = problem.alphas[s];
        let mu_bg = problem.mu_bgs[s];
        let target = &problem.flat_targets[s * r_count..(s + 1) * r_count];

        for r in 0..r_count {
            let c = target[r];
            let m = ws.mu[r];
            let omega = problem.weights_omega[r];
            let a_r = problem.row_scale(s, r);
            if c > m {
                let resid = c - m;
                ws.resid_flat[r * n + s] = resid * omega * a_r;
                let m_tilde = m.max(mu_bg).max(0.25);
                let var = m_tilde + alpha * m_tilde * m_tilde;
                ws.grad_flat[r * n + s] = (resid / var.max(1e-6)) * omega * a_r;
            } else if m > c && r < problem.phased_row_start {
                // Mild signed over-prediction penalty on exon/edge rows deterring DP from
                // hoarding already-saturated exons/edges into chimeric superchains, scaled by
                // sqrt(var_lin) so it balances low-variance weak bridges without blocking real shared exons.
                let over = m - c;
                let m_tilde = m.max(mu_bg).max(0.25);
                let denom = (0.25 + alpha * m_tilde).sqrt().max(0.5);
                ws.overpred_flat[r * n + s] = -2.5 * (over / denom) * omega * a_r;
            }
        }
    }

    // 2. Extract diverse covariation directions u in R^N_{\ge 0}
    ws.directions.clear();
    let mut dir_basis_s: Vec<Option<usize>> = Vec::new();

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
        dir_basis_s.push(None);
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
                dir_basis_s.push(None);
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

    // Guarantee every active residual sample s in 0..N gets an individual pricing direction
    // (removing the old `.take(12)` cap that starved rare 1-of-N isoforms in large cohorts).
    for &(s_star, _) in &ws.sample_energy {
        let mut e_vec = vec![0.0f64; n];
        e_vec[s_star] = 1.0;
        if !ws.directions.iter().any(|d| dot_f64(d, &e_vec) > 0.999) {
            ws.directions.push(e_vec);
            dir_basis_s.push(Some(s_star));
        }
    }

    if ws.directions.is_empty() {
        return Vec::new();
    }

    ws.reset_existing_set(graph, existing_paths);
    let mut raw_candidates: Vec<(f64, Vec<usize>)> = Vec::new();

    for dir_idx in 0..ws.directions.len() {
        let u_vec = std::mem::take(&mut ws.directions[dir_idx]);
        let basis_s = dir_basis_s[dir_idx];
        ws.row_gain.resize(r_count, 0.0);
        let mut num_step = 0.0f64;
        let mut den_step = 0.0f64;
        if let Some(s_star) = basis_s {
            for r in 0..r_count {
                let idx = r * n + s_star;
                let g_pos = ws.grad_flat[idx];
                let g_neg = ws.overpred_flat[idx];
                let r_proj = ws.resid_flat[idx];
                ws.row_gain[r] = g_pos + g_neg;
                num_step += r_proj * g_pos;
                den_step += g_pos;
            }
        } else {
            for r in 0..r_count {
                let g_row = &ws.grad_flat[r * n..(r + 1) * n];
                let neg_row = &ws.overpred_flat[r * n..(r + 1) * n];
                let r_row = &ws.resid_flat[r * n..(r + 1) * n];
                let g_pos = dot_f64(&u_vec, g_row);
                let g_neg = dot_f64(&u_vec, neg_row);
                let r_proj = dot_f64(&u_vec, r_row);
                ws.row_gain[r] = g_pos + g_neg;
                num_step += r_proj * g_pos;
                den_step += g_pos;
            }
        }
        if den_step <= 1e-12 {
            ws.directions[dir_idx] = u_vec;
            continue;
        }
        let step_scale = (num_step / den_step).clamp(1.0, 100.0);
        for g in &mut ws.row_gain {
            *g *= step_scale;
        }

        let beam_w = if csr.num_exons >= 64 && dir_idx < 3 {
            24
        } else {
            BEAM_WIDTH
        };
        let dp_paths = dag_beam_dp_ws(
            problem,
            graph,
            csr,
            ws,
            existing_paths,
            &u_vec,
            basis_s,
            step_scale,
            true,
            beam_w,
        );
        for (dp_score, edge_seq) in dp_paths {
            if let Some(ext_seq) =
                extend_to_full_length_backbone_dir(graph, csr, &edge_seq, Some(&u_vec))
            {
                let eh = hash_edge_seq(&ext_seq);
                if !ws.seen_new_hashes.contains(&eh)
                    && !ws.contains_existing(existing_paths, &ext_seq)
                {
                    let ch_opt = hash_non_contig_chain(graph, &ext_seq);
                    let chain_ok = ch_opt
                        .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                        .unwrap_or(true);
                    if chain_ok && ws.seen_new_hashes.insert(eh) {
                        if let Some(ch) = ch_opt {
                            *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                        }
                        raw_candidates.push((dp_score + 0.5, ext_seq));
                    }
                }
            }
            let h = hash_edge_seq(&edge_seq);
            if !ws.seen_new_hashes.contains(&h) {
                let ch_opt = hash_non_contig_chain(graph, &edge_seq);
                let chain_ok = ch_opt
                    .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                    .unwrap_or(true);
                if chain_ok && ws.seen_new_hashes.insert(h) {
                    if let Some(ch) = ch_opt {
                        *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                    }
                    raw_candidates.push((dp_score, edge_seq));
                }
            }
        }

        if csr.has_any_retained && csr.has_any_splice && dir_idx < 3 {
            let spliced_paths = dag_beam_dp_ws(
                problem,
                graph,
                csr,
                ws,
                existing_paths,
                &u_vec,
                basis_s,
                step_scale,
                false,
                beam_w,
            );
            for (dp_score, edge_seq) in spliced_paths {
                if let Some(ext_seq) =
                    extend_to_full_length_backbone_dir(graph, csr, &edge_seq, Some(&u_vec))
                {
                    let eh = hash_edge_seq(&ext_seq);
                    if !ws.seen_new_hashes.contains(&eh)
                        && !ws.contains_existing(existing_paths, &ext_seq)
                    {
                        let ch_opt = hash_non_contig_chain(graph, &ext_seq);
                        let chain_ok = ch_opt
                            .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                            .unwrap_or(true);
                        if chain_ok && ws.seen_new_hashes.insert(eh) {
                            if let Some(ch) = ch_opt {
                                *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                            }
                            raw_candidates.push((dp_score + 0.5, ext_seq));
                        }
                    }
                }
                let h = hash_edge_seq(&edge_seq);
                if !ws.seen_new_hashes.contains(&h) {
                    let ch_opt = hash_non_contig_chain(graph, &edge_seq);
                    let chain_ok = ch_opt
                        .map(|ch| ws.seen_intron_chains.get(&ch).copied().unwrap_or(0) < 2)
                        .unwrap_or(true);
                    if chain_ok && ws.seen_new_hashes.insert(h) {
                        if let Some(ch) = ch_opt {
                            *ws.seen_intron_chains.entry(ch).or_insert(0) += 1;
                        }
                        raw_candidates.push((dp_score, edge_seq));
                    }
                }
            }
        }
        ws.directions[dir_idx] = u_vec;
    }

    raw_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = Vec::with_capacity(cap.min(raw_candidates.len()));
    for (_, seq) in raw_candidates {
        if out.len() >= cap {
            break;
        }
        if let Some(fp) = problem.build_flow_path(graph, seq, false, None) {
            out.push(fp);
        }
    }
    out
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
    u_out.resize(n, 0.0);
    u_out.fill(0.0);
    let mut nz_rows: Vec<usize> = Vec::with_capacity(r_count);
    if let Some(u1) = deflate_u1 {
        for r in 0..r_count {
            let src = &mat[r * n..(r + 1) * n];
            let dst = &mut m_res[r * n..(r + 1) * n];
            let proj = dot_f64(src, u1);
            let mut any_pos = false;
            for s in 0..n {
                let val = (src[s] - proj * u1[s]).max(0.0);
                dst[s] = val;
                if val > 0.0 {
                    u_out[s] += val;
                    any_pos = true;
                }
            }
            if any_pos {
                nz_rows.push(r);
            }
        }
    } else {
        m_res.copy_from_slice(&mat[..r_count * n]);
        for r in 0..r_count {
            let row = &m_res[r * n..(r + 1) * n];
            let mut any_pos = false;
            for s in 0..n {
                let val = row[s];
                if val > 0.0 {
                    u_out[s] += val;
                    any_pos = true;
                }
            }
            if any_pos {
                nz_rows.push(r);
            }
        }
    }
    if nz_rows.is_empty() || !normalize_nonneg(u_out) {
        return false;
    }

    v.resize(r_count, 0.0);
    for _ in 0..12 {
        for &r in &nz_rows {
            let row = &m_res[r * n..(r + 1) * n];
            v[r] = dot_f64(row, u_out);
        }
        u_out.fill(0.0);
        for &r in &nz_rows {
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

type NodeEdgeCovs = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn compute_node_edge_covs(graph: &SpliceGraph, n_samples: usize) -> NodeEdgeCovs {
    let num_exons = graph.exons.len();
    let exon_cov: Vec<f64> = graph
        .exons
        .iter()
        .map(|ex| ex.cov_per_sample.iter().map(|&c| c.max(0.0) as f64).sum())
        .collect();
    let mut in_edge_cov = vec![0.0f64; num_exons];
    let mut out_edge_cov = vec![0.0f64; num_exons];
    let mut in_edge_cov_per_sample = vec![0.0f64; num_exons * n_samples];
    let mut out_edge_cov_per_sample = vec![0.0f64; num_exons * n_samples];
    for e in &graph.edges {
        let mut ecov = 0.0f64;
        for s in 0..n_samples {
            let cs = e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
            ecov += cs;
            if e.kind != EdgeKind::SourceToExon && e.to < num_exons {
                in_edge_cov_per_sample[e.to * n_samples + s] += cs;
            }
            if e.kind != EdgeKind::ExonToSink && e.from < num_exons {
                out_edge_cov_per_sample[e.from * n_samples + s] += cs;
            }
        }
        if e.kind != EdgeKind::SourceToExon && e.to < num_exons {
            in_edge_cov[e.to] += ecov;
        }
        if e.kind != EdgeKind::ExonToSink && e.from < num_exons {
            out_edge_cov[e.from] += ecov;
        }
    }
    (
        exon_cov,
        in_edge_cov,
        out_edge_cov,
        in_edge_cov_per_sample,
        out_edge_cov_per_sample,
    )
}

#[inline]
fn dir_proj(u_dir: &[f64], basis_s: Option<usize>, slice: &[f64]) -> f64 {
    if let Some(s) = basis_s {
        slice[s]
    } else {
        dot_f64(u_dir, slice)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_commit_group_base(
    c: &PhasingCommitment,
    csr: &CsrGraph,
    q_eff_buf: &[f64],
    q_strong_buf: &[u8],
    q_gain_buf: Option<&[f64]>,
    edge_res_u: f64,
    edge_gain: f64,
    scale_fac: f64,
) -> Option<f64> {
    let (max_q_eff, max_q_gain) = if q_gain_buf.is_none() && c.is_long_read && csr.n_samples == 1 {
        if c.q_max_sample < 1.0 {
            return None;
        }
        (c.q_max_sample, 0.0)
    } else {
        let mut max_q_eff = 0.0f64;
        let mut max_q_gain = 0.0f64;
        let mut any_strong = false;
        for &q_idx in &csr.commit_q_indices[c.q_head..c.q_tail] {
            if q_strong_buf[q_idx] == 0 {
                continue;
            }
            any_strong = true;
            let qe = q_eff_buf[q_idx];
            if qe > max_q_eff {
                max_q_eff = qe;
            }
            if let Some(qg) = q_gain_buf {
                let g = qg[q_idx];
                if g > max_q_gain {
                    max_q_gain = g;
                }
            }
        }
        if !any_strong {
            return None;
        }
        (max_q_eff, max_q_gain)
    };
    let base = if c.is_long_read {
        if edge_res_u > 0.25 {
            (16.0 * max_q_eff.ln_1p() * scale_fac).max(1.5 * max_q_gain + 0.75 * edge_gain)
        } else {
            (4.0 * max_q_eff.ln_1p() * scale_fac).max(0.5 * max_q_gain)
        }
    } else if c.is_snv_phased {
        if edge_res_u > 0.25 {
            (10.0 * max_q_eff.ln_1p() * scale_fac).max(1.25 * max_q_gain + 0.5 * edge_gain)
        } else {
            (2.0 * max_q_eff.ln_1p() * scale_fac).max(0.35 * max_q_gain)
        }
    } else if edge_res_u > 0.25 {
        (5.0 * max_q_eff.ln_1p() * scale_fac).max(1.0 * max_q_gain + 0.35 * edge_gain)
    } else {
        (0.75 * max_q_eff.ln_1p() * scale_fac).max(0.25 * max_q_gain)
    };
    Some(base)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_hoisted_contra_pen(
    graph: &SpliceGraph,
    csr: &CsrGraph,
    beams: &[Vec<BeamState>],
    v: usize,
    b_idx: usize,
    eid: usize,
    st: &BeamState,
    trans_checks: &[(usize, f64)],
    dn_checks: &[(usize, u32, f64)],
    up_checks: &[(usize, u32, bool, f64)],
) -> f64 {
    let mut contra_pen = 0.0f64;
    for &(edge_a, base) in trans_checks {
        if base <= contra_pen {
            break;
        }
        if (st.edge_bloom & (1u64 << (edge_a & 63))) != 0
            && beam_has_anchor_within_gap(
                graph,
                beams,
                csr.source_node,
                v,
                b_idx,
                &st.recent_non_contig,
                edge_a,
                u32::MAX,
            )
        {
            contra_pen = base;
            break;
        }
    }
    for &(anchor_eid, max_gap, base) in dn_checks {
        if base <= contra_pen {
            break;
        }
        if beam_has_anchor_within_gap(
            graph,
            beams,
            csr.source_node,
            v,
            b_idx,
            &st.recent_non_contig,
            anchor_eid,
            max_gap,
        ) {
            contra_pen = base;
            break;
        }
    }
    if !up_checks.is_empty() && !st.recent_non_contig.is_empty() {
        for &(anchor_eid, max_gap, is_lr, base) in up_checks {
            if base <= contra_pen {
                break;
            }
            if beam_has_anchor_within_gap(
                graph,
                beams,
                csr.source_node,
                v,
                b_idx,
                &st.recent_non_contig,
                anchor_eid,
                max_gap,
            ) {
                continue;
            }
            let anc_edge = &graph.edges[anchor_eid];
            let has_competing_recent = st.recent_non_contig.iter().any(|&alt_a| {
                let alt_a = alt_a as usize;
                if alt_a == anchor_eid {
                    return false;
                }
                let ae = &graph.edges[alt_a];
                (ae.from == anc_edge.from || ae.to == anc_edge.to)
                    && csr
                        .phased_pair_support
                        .get(&(alt_a, eid))
                        .copied()
                        .unwrap_or(0.0)
                        < 1.0
            });
            let has_competing = has_competing_recent
                || (is_lr
                    && beam_has_competing_upstream(graph, csr, beams, v, b_idx, anchor_eid, eid));
            if has_competing {
                contra_pen = base;
                break;
            }
        }
    }
    contra_pen
}

#[allow(clippy::too_many_arguments)]
fn dag_beam_dp_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut PricingWorkspace,
    existing_paths: &[FlowPath],
    u_dir: &[f64],
    basis_s: Option<usize>,
    step_scale: f64,
    allow_retained: bool,
    beam_width: usize,
) -> Vec<(f64, Vec<usize>)> {
    let num_exons = csr.num_exons;
    for b in &mut ws.beams {
        b.clear();
    }
    ws.sink_cands.clear();

    // Precompute per-subpath projection, strength, and positive gain ONCE per direction.
    let num_phased = graph.phased_subpaths.len();
    if num_phased > 0 {
        let n_s = csr.n_samples;
        ws.q_eff_buf.resize(num_phased, 0.0);
        ws.q_gain_buf.resize(num_phased, 0.0);
        ws.q_strong_buf.resize(num_phased, 0);
        for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
            let q_proj = dir_proj(
                u_dir,
                basis_s,
                &csr.phased_counts_flat[q_idx * n_s..(q_idx + 1) * n_s],
            );
            let q_eff = if q.is_long_read {
                q_proj.max(csr.phased_q_max_sample[q_idx])
            } else {
                q_proj
            };
            let strong = (q.is_long_read && q_eff >= 1.0)
                || (q.is_snv_phased && q_eff >= 2.5)
                || (!q.is_long_read && !q.is_snv_phased && q_eff >= 1.5);
            ws.q_eff_buf[q_idx] = q_eff;
            ws.q_strong_buf[q_idx] = u8::from(strong);
            ws.q_gain_buf[q_idx] = ws
                .row_gain
                .get(problem.phased_row_start + q_idx)
                .copied()
                .unwrap_or(0.0)
                .max(0.0);
        }
    }

    // Seed SourceToExon transitions using direction-projected flow surplus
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
        let start_pen = csr.dir_source_pen_start_proj(v, u_dir, basis_s);
        let score = 0.25 * ws.row_gain[v] - csr.source_mdl - start_pen;
        ws.beams[v].push(BeamState {
            score,
            edge_bloom: 1u64 << (eid & 63),
            node_bloom: 1u64 << (v & 63),
            recent_non_contig: SmallVec::new(),
            prev: Some((csr.source_node, 0, eid)),
        });
    }

    // Topological forward pass over exon nodes 0..num_exons
    for v in 0..num_exons {
        if ws.beams[v].is_empty() {
            continue;
        }
        prune_beam_ws(&mut ws.beams[v], &mut ws.deduped, beam_width);

        let v_mdl = csr.v_mdl[v];
        let es_start = csr.out_head[v];
        let es_end = csr.out_head[v + 1];

        let mut dn_node_checks: SmallVec<[(usize, usize, u32, f64); 4]> = SmallVec::new();
        if !csr.phased_commit_at_node[v].is_empty() {
            let n_s = csr.n_samples;
            let scale_fac = step_scale.clamp(1.0, 20.0);
            for c in &csr.phased_commit_at_node[v] {
                let exp_cov_u = dir_proj(
                    u_dir,
                    basis_s,
                    &csr.edge_cov_per_sample_by_eid
                        [c.expected_out_eid * n_s..(c.expected_out_eid + 1) * n_s],
                );
                if exp_cov_u < 0.5 {
                    continue;
                }
                let exp_res_u = if let Some(r_exp) = problem.edge_row_idx[c.expected_out_eid] {
                    if !ws.resid_flat.is_empty() {
                        dir_proj(
                            u_dir,
                            basis_s,
                            &ws.resid_flat[r_exp * n_s..(r_exp + 1) * n_s],
                        )
                    } else {
                        exp_cov_u
                    }
                } else {
                    exp_cov_u
                };
                let exp_gain = problem.edge_row_idx[c.expected_out_eid]
                    .and_then(|r| ws.row_gain.get(r).copied())
                    .unwrap_or(0.0)
                    .max(0.0);
                let Some(base) = eval_commit_group_base(
                    c,
                    csr,
                    &ws.q_eff_buf,
                    &ws.q_strong_buf,
                    Some(&ws.q_gain_buf),
                    exp_res_u,
                    exp_gain,
                    scale_fac,
                ) else {
                    continue;
                };
                dn_node_checks.push((c.anchor_eid, c.expected_out_eid, c.max_gap_bp, base));
            }
            dn_node_checks.sort_by(|a, b| b.3.total_cmp(&a.3));
        }

        for epos in es_start..es_end {
            let kind = csr.out_kind[epos];
            let eid = csr.out_eid[epos];
            match kind {
                EdgeKind::ExonToSink => {
                    let pen_end_total = csr.dir_sink_pen_end_proj(v, u_dir, basis_s);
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
                    let any_recent = ws.beams[v]
                        .iter()
                        .any(|st| !st.recent_non_contig.is_empty());
                    let check_contra = kind != EdgeKind::Contiguous
                        && (!dn_node_checks.is_empty()
                            || (any_recent && !csr.phased_upstream_for_edge[eid].is_empty()));

                    // Hoist direction-invariant phasing contradiction terms out of the beam loop
                    // and deduplicate by anchor key (preserving exact max base per key).
                    let mut dn_checks: SmallVec<[(usize, u32, f64); 4]> = SmallVec::new();
                    let mut up_checks: SmallVec<[(usize, u32, bool, f64); 4]> = SmallVec::new();
                    let mut trans_checks: SmallVec<[(usize, f64); 4]> = SmallVec::new();
                    if kind != EdgeKind::Contiguous && !csr.snv_trans_for_edge[eid].is_empty() {
                        let n_s = csr.n_samples;
                        let scale_fac = step_scale.clamp(1.0, 20.0);
                        for &(edge_a, _tot, tc_idx) in &csr.snv_trans_for_edge[eid] {
                            if csr
                                .phased_pair_support
                                .get(&(edge_a, eid))
                                .copied()
                                .unwrap_or(0.0)
                                >= 1.0
                            {
                                continue;
                            }
                            let c_proj = dir_proj(
                                u_dir,
                                basis_s,
                                &csr.snv_trans_counts_flat[tc_idx * n_s..(tc_idx + 1) * n_s],
                            );
                            if c_proj >= 3.0 {
                                trans_checks.push((edge_a, 12.0 * c_proj.ln_1p() * scale_fac));
                            }
                        }
                        if trans_checks.len() > 1 {
                            trans_checks.sort_by(|a, b| b.1.total_cmp(&a.1));
                        }
                    }
                    if check_contra {
                        let n_s = csr.n_samples;
                        let scale_fac = step_scale.clamp(1.0, 20.0);
                        if !dn_node_checks.is_empty() {
                            ws.anchor_stamp_cur = ws.anchor_stamp_cur.wrapping_add(1);
                            if ws.anchor_stamp_cur == 0 {
                                ws.anchor_seen_stamp.fill(0);
                                ws.anchor_stamp_cur = 1;
                            }
                            let st_dn = ws.anchor_stamp_cur;
                            for &(anchor_eid, expected_out_eid, max_gap, base) in &dn_node_checks {
                                if expected_out_eid == eid {
                                    continue;
                                }
                                if max_gap == u32::MAX {
                                    if ws.anchor_seen_stamp[anchor_eid] == st_dn {
                                        continue;
                                    }
                                } else if dn_checks
                                    .iter()
                                    .any(|&(a, g, _)| a == anchor_eid && g == max_gap)
                                {
                                    continue;
                                }
                                if csr
                                    .phased_pair_support
                                    .get(&(anchor_eid, eid))
                                    .copied()
                                    .unwrap_or(0.0)
                                    >= 1.0
                                {
                                    continue;
                                }
                                if max_gap == u32::MAX {
                                    ws.anchor_seen_stamp[anchor_eid] = st_dn;
                                }
                                dn_checks.push((anchor_eid, max_gap, base));
                            }
                        }

                        if any_recent {
                            for c in &csr.phased_upstream_for_edge[eid] {
                                let anc_cov_u = dir_proj(
                                    u_dir,
                                    basis_s,
                                    &csr.edge_cov_per_sample_by_eid
                                        [c.anchor_eid * n_s..(c.anchor_eid + 1) * n_s],
                                );
                                if anc_cov_u < 0.5 {
                                    continue;
                                }
                                let anc_res_u =
                                    if let Some(r_anc) = problem.edge_row_idx[c.anchor_eid] {
                                        if !ws.resid_flat.is_empty() {
                                            dir_proj(
                                                u_dir,
                                                basis_s,
                                                &ws.resid_flat[r_anc * n_s..(r_anc + 1) * n_s],
                                            )
                                        } else {
                                            anc_cov_u
                                        }
                                    } else {
                                        anc_cov_u
                                    };
                                let anc_gain = problem.edge_row_idx[c.anchor_eid]
                                    .and_then(|r| ws.row_gain.get(r).copied())
                                    .unwrap_or(0.0)
                                    .max(0.0);
                                let Some(base) = eval_commit_group_base(
                                    c,
                                    csr,
                                    &ws.q_eff_buf,
                                    &ws.q_strong_buf,
                                    Some(&ws.q_gain_buf),
                                    anc_res_u,
                                    anc_gain,
                                    scale_fac,
                                ) else {
                                    continue;
                                };
                                up_checks.push((
                                    c.anchor_eid,
                                    c.max_gap_bp,
                                    c.is_long_read || c.is_snv_phased,
                                    base,
                                ));
                            }
                        }
                    }

                    // dn_checks is already sorted descending by base and deduplicated.
                    if up_checks.len() > 1 {
                        up_checks.sort_by(|a, b| b.3.total_cmp(&a.3));
                        let mut write_i = 0usize;
                        for read_i in 0..up_checks.len() {
                            let cand_u = up_checks[read_i];
                            let dup = up_checks[..write_i].iter().any(|&(a, g, lr, _)| {
                                a == cand_u.0 && g == cand_u.1 && lr == cand_u.2
                            });
                            if !dup {
                                up_checks[write_i] = cand_u;
                                write_i += 1;
                            }
                        }
                        up_checks.truncate(write_i);
                    }

                    ws.to_push.clear();
                    for (b_idx, st) in ws.beams[v].iter().enumerate() {
                        let mut new_recent = st.recent_non_contig.clone();
                        let mut phased_bonus = 0.0f64;
                        let mut best_gapped_bonus = 0.0f64;
                        let mut best_snv_bonus = 0.0f64;

                        if kind != EdgeKind::Contiguous {
                            new_recent.push(eid as u32);
                            if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                                new_recent.remove(0);
                            }
                        }

                        for &q_idx in matching_qs {
                            let q_gain = ws.row_gain[problem.phased_row_start + q_idx];
                            let mask = csr.phased_bloom_mask[q_idx];
                            if q_gain != 0.0
                                && (st.edge_bloom & mask) == mask
                                && matches_beam_subpath(
                                    problem,
                                    graph,
                                    csr.source_node,
                                    &ws.beams,
                                    v,
                                    b_idx,
                                    eid,
                                    &new_recent,
                                    q_idx,
                                )
                            {
                                let q = &graph.phased_subpaths[q_idx];
                                if q.is_snv_phased {
                                    best_snv_bonus = best_snv_bonus.max(q_gain);
                                } else if q.is_gapped && !q.is_long_read {
                                    best_gapped_bonus = best_gapped_bonus.max(q_gain);
                                } else {
                                    phased_bonus += q_gain;
                                }
                            }
                        }
                        phased_bonus += best_gapped_bonus + best_snv_bonus;

                        let contra_pen = eval_hoisted_contra_pen(
                            graph,
                            csr,
                            &ws.beams,
                            v,
                            b_idx,
                            eid,
                            st,
                            &trans_checks,
                            &dn_checks,
                            &up_checks,
                        );

                        ws.to_push.push(BeamState {
                            score: st.score + e_gain + u_gain + phased_bonus
                                - trans_pen
                                - contra_pen,
                            edge_bloom: st.edge_bloom | (1u64 << (eid & 63)),
                            node_bloom: st.node_bloom | (1u64 << (u & 63)),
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
    ws.dp_picked_hashes.clear();
    ws.dp_topo_counts.clear();
    ws.dp_deferred.clear();
    ws.dp_term_subchains.clear();
    for cand in &ws.sink_cands {
        if out.len() >= 10
            && ws.dp_deferred.len() >= 8
            && (ws.dp_term_subchains.len() >= 2 || cand.score <= 0.0)
        {
            break;
        }
        let edge_seq = reconstruct_edges(&ws.beams, csr.source_node, cand);
        let h_seq = hash_edge_seq(&edge_seq);
        if !ws.contains_existing(existing_paths, &edge_seq) && ws.dp_picked_hashes.insert(h_seq) {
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

            let cnt = ws.dp_topo_counts.entry(h_nc).or_insert(0);
            if *cnt < 2 {
                *cnt += 1;
                if out.len() < 10 {
                    out.push((cand.score, edge_seq));
                } else if is_dead_end_subchain && ws.dp_term_subchains.len() < 2 && cand.score > 0.0
                {
                    ws.dp_term_subchains.push((cand.score, edge_seq));
                }
            } else if ws.dp_deferred.len() < 8 {
                ws.dp_deferred.push((cand.score, edge_seq));
            }
        }
    }
    for item in ws.dp_term_subchains.drain(..) {
        if out.len() >= 12 {
            break;
        }
        out.push(item);
    }
    for item in ws.dp_deferred.drain(..) {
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
                    mu[r] += wks * problem.row_scale(s, r);
                }
            }
        }
        let target = &problem.targets[s];
        for r in 0..r_count {
            let c = target[r] as f64;
            let m = mu[r];
            if c > m {
                resid_mat[r][s] = (c - m) * problem.weights_omega[r] * problem.row_scale(s, r);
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
    ws.index_existing_rows(problem, graph, existing_paths);
    for s in 0..n {
        ws.mu.fill(0.0);
        for k in 0..existing_paths.len() {
            let wks = w.get(k).and_then(|row| row.get(s)).copied().unwrap_or(0.0);
            if wks > 0.0 {
                let rs = ws.existing_row_offsets[k];
                let re = ws.existing_row_offsets[k + 1];
                for &r in &ws.existing_flat_rows[rs..re] {
                    ws.mu[r] += wks * problem.row_scale(s, r);
                }
            }
        }
        let target = &problem.flat_targets[s * r_count..(s + 1) * r_count];
        for r in 0..r_count {
            let c = target[r];
            let m = ws.mu[r];
            if c > m {
                ws.resid_flat[r * n + s] =
                    (c - m) * problem.weights_omega[r] * problem.row_scale(s, r);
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
            if let Some(ext_seq) =
                extend_to_full_length_backbone_dir(graph, csr, &edge_seq, Some(&ws.u_dir))
            {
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
            if let Some(ext_seq) =
                extend_to_full_length_backbone_dir(graph, csr, &edge_seq, Some(&ws.u_dir))
            {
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

    let cov_u0 = dot_f64(&ws.u_dir, &csr.exon_cov_per_sample[u0 * n..(u0 + 1) * n]);
    let cov_v0 = dot_f64(&ws.u_dir, &csr.exon_cov_per_sample[v0 * n..(v0 + 1) * n]);
    let min_end_cov = cov_u0.min(cov_v0);
    // Reject cross-gene readthrough bridges: an unbridged strong TES (`p_end[w] >= 0.55` with no
    // canonical splice exiting `<= w` to `> w`) or strong TSS (`p_start[w] >= 0.55` with no
    // canonical splice entering `< w` to `>= w`) strictly between `u0` and `v0`. Intragenic
    // PRO-seq pause peaks or >25 kb introns inside one gene remain bridged by canonical introns.
    let mut crosses_unbridged_gene_split = false;
    if v0 > u0 + 1 {
        let canon_thr = (0.20 * min_end_cov).max(5.0 * ref_cov);
        for w in (u0 + 1)..v0 {
            if csr.node_p_end[w] >= 0.55 {
                let bridged_out = graph.edges.iter().any(|e| {
                    e.id != target_eid
                        && e.kind == EdgeKind::Splice
                        && e.from <= w
                        && e.to > w
                        && dot_f64(
                            &ws.u_dir,
                            &csr.edge_cov_per_sample_by_eid[e.id * n..(e.id + 1) * n],
                        ) >= canon_thr
                });
                if !bridged_out {
                    crosses_unbridged_gene_split = true;
                    break;
                }
            }
            if csr.node_p_start[w] >= 0.55 {
                let bridged_in = graph.edges.iter().any(|e| {
                    e.id != target_eid
                        && e.kind == EdgeKind::Splice
                        && e.from < w
                        && e.to >= w
                        && dot_f64(
                            &ws.u_dir,
                            &csr.edge_cov_per_sample_by_eid[e.id * n..(e.id + 1) * n],
                        ) >= canon_thr
                });
                if !bridged_in {
                    crosses_unbridged_gene_split = true;
                    break;
                }
            }
        }
    }
    let same_gene_minor = !crosses_unbridged_gene_split
        && csr.node_p_end[u0] < 0.45
        && csr.node_p_start[v0] < 0.45
        && min_end_cov >= 0.25 * cov_u0.max(cov_v0).max(1.0);
    let cap_cov = if same_gene_minor {
        ref_cov.max(min_end_cov)
    } else {
        ref_cov
    };

    // Precompute node_scores & edge_scores ONCE for this u_dir
    for v in 0..num_exons {
        let res_v = dot_f64(&ws.u_dir, &ws.resid_flat[v * n..(v + 1) * n]);
        let cov_v = dot_f64(&ws.u_dir, &csr.exon_cov_per_sample[v * n..(v + 1) * n]);
        let mut sc = 0.1 * res_v.min(ref_cov) + 0.02 * cov_v.min(ref_cov);
        if cov_v > 10.0 * cap_cov {
            sc -= 25.0 * (cov_v / cap_cov).ln();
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
            ws.edge_cov_u[eid] = cov_e;
            ws.edge_res_u[eid] = if r_edge >= 0 { res_e } else { cov_e };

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
            if cov_e > 10.0 * cap_cov {
                sc -= 50.0 * (cov_e / cap_cov).ln();
            } else if kind == EdgeKind::Splice && cov_e < 0.1 * ref_cov {
                sc -= 20.0;
            }
            ws.edge_scores[eid] = sc;
        }
    }

    let num_phased = graph.phased_subpaths.len();
    ws.q_eff_buf.resize(num_phased, 0.0);
    ws.q_strong_buf.resize(num_phased, 0);
    for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
        let rq = problem.phased_row_start + q_idx;
        ws.phased_res_u[q_idx] = dot_f64(&ws.u_dir, &ws.resid_flat[rq * n..(rq + 1) * n]);
        let q_proj = dot_f64(
            &ws.u_dir,
            &csr.phased_counts_flat[q_idx * n..(q_idx + 1) * n],
        );
        ws.phased_cnt_u[q_idx] = q_proj;
        let q_eff = if q.is_long_read {
            q_proj.max(csr.phased_q_max_sample[q_idx])
        } else {
            q_proj
        };
        let strong = (q.is_long_read && q_eff >= 1.0)
            || (q.is_snv_phased && q_eff >= 2.5)
            || (!q.is_long_read && !q.is_snv_phased && q_eff >= 1.5);
        ws.q_eff_buf[q_idx] = q_eff;
        ws.q_strong_buf[q_idx] = u8::from(strong);
    }

    for b in &mut ws.beams {
        b.clear();
    }

    // Helper closures for hoisting & deduplicating contradiction checks per node/edge.
    let build_dn_node = |v: usize,
                         edge_cov_u: &[f64],
                         edge_res_u: &[f64],
                         q_eff_buf: &[f64],
                         q_strong_buf: &[u8],
                         scale_fac: f64|
     -> SmallVec<[(usize, usize, u32, f64); 4]> {
        let mut out: SmallVec<[(usize, usize, u32, f64); 4]> = SmallVec::new();
        for c in &csr.phased_commit_at_node[v] {
            if edge_cov_u[c.expected_out_eid] < 0.5 {
                continue;
            }
            if let Some(base) = eval_commit_group_base(
                c,
                csr,
                q_eff_buf,
                q_strong_buf,
                None,
                edge_res_u[c.expected_out_eid],
                0.0,
                scale_fac,
            ) {
                out.push((c.anchor_eid, c.expected_out_eid, c.max_gap_bp, base));
            }
        }
        if out.len() > 1 {
            out.sort_by(|a, b| b.3.total_cmp(&a.3));
        }
        out
    };

    type TransCheckList = SmallVec<[(usize, f64); 4]>;
    type DnCheckList = SmallVec<[(usize, u32, f64); 4]>;
    type UpCheckList = SmallVec<[(usize, u32, bool, f64); 4]>;
    type EdgeContraChecks = (TransCheckList, DnCheckList, UpCheckList);

    let build_edge_contra = |eid: usize,
                             any_recent: bool,
                             dn_node_checks: &[(usize, usize, u32, f64)],
                             edge_cov_u: &[f64],
                             edge_res_u: &[f64],
                             q_eff_buf: &[f64],
                             q_strong_buf: &[u8],
                             anchor_seen_stamp: &mut [u32],
                             anchor_stamp_cur: &mut u32,
                             scale_fac: f64|
     -> EdgeContraChecks {
        let mut trans_checks: SmallVec<[(usize, f64); 4]> = SmallVec::new();
        for &(edge_a, tot, _) in &csr.snv_trans_for_edge[eid] {
            if tot < 3.0
                || csr
                    .phased_pair_support
                    .get(&(edge_a, eid))
                    .copied()
                    .unwrap_or(0.0)
                    >= 1.0
            {
                continue;
            }
            trans_checks.push((edge_a, 12.0 * tot.ln_1p() * scale_fac));
        }
        if trans_checks.len() > 1 {
            trans_checks.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        let mut dn_checks: SmallVec<[(usize, u32, f64); 4]> = SmallVec::new();
        if !dn_node_checks.is_empty() {
            *anchor_stamp_cur = anchor_stamp_cur.wrapping_add(1);
            if *anchor_stamp_cur == 0 {
                anchor_seen_stamp.fill(0);
                *anchor_stamp_cur = 1;
            }
            let st_dn = *anchor_stamp_cur;
            for &(anchor_eid, expected_out_eid, max_gap, base) in dn_node_checks {
                if expected_out_eid == eid {
                    continue;
                }
                if max_gap == u32::MAX {
                    if anchor_seen_stamp[anchor_eid] == st_dn {
                        continue;
                    }
                } else if dn_checks
                    .iter()
                    .any(|&(a, g, _)| a == anchor_eid && g == max_gap)
                {
                    continue;
                }
                if csr
                    .phased_pair_support
                    .get(&(anchor_eid, eid))
                    .copied()
                    .unwrap_or(0.0)
                    >= 1.0
                {
                    continue;
                }
                if max_gap == u32::MAX {
                    anchor_seen_stamp[anchor_eid] = st_dn;
                }
                dn_checks.push((anchor_eid, max_gap, base));
            }
        }

        let mut up_checks: SmallVec<[(usize, u32, bool, f64); 4]> = SmallVec::new();
        if any_recent {
            for c in &csr.phased_upstream_for_edge[eid] {
                if edge_cov_u[c.anchor_eid] < 0.5 {
                    continue;
                }
                if let Some(base) = eval_commit_group_base(
                    c,
                    csr,
                    q_eff_buf,
                    q_strong_buf,
                    None,
                    edge_res_u[c.anchor_eid],
                    0.0,
                    scale_fac,
                ) {
                    up_checks.push((
                        c.anchor_eid,
                        c.max_gap_bp,
                        c.is_long_read || c.is_snv_phased,
                        base,
                    ));
                }
            }
            if up_checks.len() > 1 {
                up_checks.sort_by(|a, b| b.3.total_cmp(&a.3));
                let mut write_i = 0usize;
                for read_i in 0..up_checks.len() {
                    let cand_u = up_checks[read_i];
                    let dup = up_checks[..write_i]
                        .iter()
                        .any(|&(a, g, lr, _)| a == cand_u.0 && g == cand_u.1 && lr == cand_u.2);
                    if !dup {
                        up_checks[write_i] = cand_u;
                        write_i += 1;
                    }
                }
                up_checks.truncate(write_i);
            }
        }

        (trans_checks, dn_checks, up_checks)
    };

    // Phase 1: Forward beam DP over 0..=u0 from SourceToExon to u0
    let u_dir_local = ws.u_dir.clone();
    let contra_scale = ref_cov.clamp(1.0, 20.0);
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
        let start_pen = csr.dir_source_pen_start(v, &u_dir_local);
        let score = ws.node_scores[v] - csr.source_mdl - start_pen;
        ws.beams[v].push(BeamState {
            score,
            edge_bloom: 1u64 << (eid & 63),
            node_bloom: 1u64 << (v & 63),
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
        let dn_node_checks = build_dn_node(
            v,
            &ws.edge_cov_u,
            &ws.edge_res_u,
            &ws.q_eff_buf,
            &ws.q_strong_buf,
            contra_scale,
        );
        let any_recent = ws.beams[v]
            .iter()
            .any(|st| !st.recent_non_contig.is_empty());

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
            let (trans_checks, dn_checks, up_checks) = if kind != EdgeKind::Contiguous
                && (!dn_node_checks.is_empty()
                    || (any_recent && !csr.phased_upstream_for_edge[eid].is_empty())
                    || !csr.snv_trans_for_edge[eid].is_empty())
            {
                build_edge_contra(
                    eid,
                    any_recent,
                    &dn_node_checks,
                    &ws.edge_cov_u,
                    &ws.edge_res_u,
                    &ws.q_eff_buf,
                    &ws.q_strong_buf,
                    &mut ws.anchor_seen_stamp,
                    &mut ws.anchor_stamp_cur,
                    contra_scale,
                )
            } else {
                (SmallVec::new(), SmallVec::new(), SmallVec::new())
            };

            ws.to_push.clear();
            for (b_idx, st) in ws.beams[v].iter().enumerate() {
                let mut new_recent = st.recent_non_contig.clone();
                let mut phased_bonus = 0.0f64;
                let mut best_gapped_bonus = 0.0f64;
                let mut best_snv_bonus = 0.0f64;
                if kind != EdgeKind::Contiguous {
                    new_recent.push(eid as u32);
                    if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                        new_recent.remove(0);
                    }
                }
                for &q_idx in matching_qs {
                    let mask = csr.phased_bloom_mask[q_idx];
                    let matched = (st.edge_bloom & mask) == mask
                        && matches_beam_subpath(
                            problem,
                            graph,
                            csr.source_node,
                            &ws.beams,
                            v,
                            b_idx,
                            eid,
                            &new_recent,
                            q_idx,
                        );
                    if matched {
                        let q = &graph.phased_subpaths[q_idx];
                        let q_res = ws.phased_res_u[q_idx];
                        let q_bonus = if q.is_long_read {
                            q_res.max(0.5 * ref_cov).min(2.0 * ref_cov)
                        } else {
                            q_res.min(ref_cov)
                        };
                        if q.is_snv_phased {
                            best_snv_bonus = best_snv_bonus.max(q_bonus);
                        } else if q.is_gapped && !q.is_long_read {
                            best_gapped_bonus = best_gapped_bonus.max(q_bonus);
                        } else {
                            phased_bonus += q_bonus;
                        }
                    }
                }
                phased_bonus += best_gapped_bonus + best_snv_bonus;
                let contra_pen = eval_hoisted_contra_pen(
                    graph,
                    csr,
                    &ws.beams,
                    v,
                    b_idx,
                    eid,
                    st,
                    &trans_checks,
                    &dn_checks,
                    &up_checks,
                );
                ws.to_push.push(BeamState {
                    score: st.score + es + ns + phased_bonus - trans_pen - contra_pen,
                    edge_bloom: st.edge_bloom | (1u64 << (eid & 63)),
                    node_bloom: st.node_bloom | (1u64 << (u & 63)),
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
    let dn_node_u0 = build_dn_node(
        u0,
        &ws.edge_cov_u,
        &ws.edge_res_u,
        &ws.q_eff_buf,
        &ws.q_strong_buf,
        contra_scale,
    );
    let any_recent_u0 = ws.beams[u0]
        .iter()
        .any(|st| !st.recent_non_contig.is_empty());
    let (trans_checks_t, dn_checks_t, up_checks_t) = if !dn_node_u0.is_empty()
        || (any_recent_u0 && !csr.phased_upstream_for_edge[target_eid].is_empty())
        || !csr.snv_trans_for_edge[target_eid].is_empty()
    {
        build_edge_contra(
            target_eid,
            any_recent_u0,
            &dn_node_u0,
            &ws.edge_cov_u,
            &ws.edge_res_u,
            &ws.q_eff_buf,
            &ws.q_strong_buf,
            &mut ws.anchor_seen_stamp,
            &mut ws.anchor_stamp_cur,
            contra_scale,
        )
    } else {
        (SmallVec::new(), SmallVec::new(), SmallVec::new())
    };

    ws.to_push.clear();
    for (b_idx, st) in ws.beams[u0].iter().enumerate() {
        let mut new_recent = st.recent_non_contig.clone();
        new_recent.push(target_eid as u32);
        if new_recent.len() > MAX_PHASING_SPAN_EXONS {
            new_recent.remove(0);
        }
        let mut phased_bonus = 0.0f64;
        let mut best_gapped_bonus = 0.0f64;
        let mut best_snv_bonus = 0.0f64;
        for &q_idx in matching_qs_target {
            let mask = csr.phased_bloom_mask[q_idx];
            let matched = (st.edge_bloom & mask) == mask
                && matches_beam_subpath(
                    problem,
                    graph,
                    csr.source_node,
                    &ws.beams,
                    u0,
                    b_idx,
                    target_eid,
                    &new_recent,
                    q_idx,
                );
            if matched {
                let q = &graph.phased_subpaths[q_idx];
                let q_res = ws.phased_res_u[q_idx];
                let q_bonus = if q.is_long_read {
                    q_res.max(0.5 * ref_cov).min(2.0 * ref_cov)
                } else {
                    q_res.min(ref_cov)
                };
                if q.is_snv_phased {
                    best_snv_bonus = best_snv_bonus.max(q_bonus);
                } else if q.is_gapped && !q.is_long_read {
                    best_gapped_bonus = best_gapped_bonus.max(q_bonus);
                } else {
                    phased_bonus += q_bonus;
                }
            }
        }
        phased_bonus += best_gapped_bonus + best_snv_bonus;
        let contra_pen = eval_hoisted_contra_pen(
            graph,
            csr,
            &ws.beams,
            u0,
            b_idx,
            target_eid,
            st,
            &trans_checks_t,
            &dn_checks_t,
            &up_checks_t,
        );
        ws.to_push.push(BeamState {
            score: st.score + es_target + ns_v0 + phased_bonus - u0_mdl - contra_pen,
            edge_bloom: st.edge_bloom | (1u64 << (target_eid & 63)),
            node_bloom: st.node_bloom | (1u64 << (v0 & 63)),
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
        let dn_node_checks = build_dn_node(
            v,
            &ws.edge_cov_u,
            &ws.edge_res_u,
            &ws.q_eff_buf,
            &ws.q_strong_buf,
            contra_scale,
        );
        let any_recent = ws.beams[v]
            .iter()
            .any(|st| !st.recent_non_contig.is_empty());

        for epos in es_start..es_end {
            let kind = csr.out_kind[epos];
            let eid = csr.out_eid[epos];
            match kind {
                EdgeKind::ExonToSink => {
                    let pen_end_total = csr.dir_sink_pen_end(v, &u_dir_local);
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
                    let (trans_checks, dn_checks, up_checks) = if kind != EdgeKind::Contiguous
                        && (!dn_node_checks.is_empty()
                            || (any_recent && !csr.phased_upstream_for_edge[eid].is_empty())
                            || !csr.snv_trans_for_edge[eid].is_empty())
                    {
                        build_edge_contra(
                            eid,
                            any_recent,
                            &dn_node_checks,
                            &ws.edge_cov_u,
                            &ws.edge_res_u,
                            &ws.q_eff_buf,
                            &ws.q_strong_buf,
                            &mut ws.anchor_seen_stamp,
                            &mut ws.anchor_stamp_cur,
                            contra_scale,
                        )
                    } else {
                        (SmallVec::new(), SmallVec::new(), SmallVec::new())
                    };

                    ws.to_push.clear();
                    for (b_idx, st) in ws.beams[v].iter().enumerate() {
                        let mut new_recent = st.recent_non_contig.clone();
                        let mut phased_bonus = 0.0f64;
                        let mut best_gapped_bonus = 0.0f64;
                        let mut best_snv_bonus = 0.0f64;
                        if kind != EdgeKind::Contiguous {
                            new_recent.push(eid as u32);
                            if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                                new_recent.remove(0);
                            }
                        }
                        for &q_idx in matching_qs {
                            let mask = csr.phased_bloom_mask[q_idx];
                            let matched = (st.edge_bloom & mask) == mask
                                && matches_beam_subpath(
                                    problem,
                                    graph,
                                    csr.source_node,
                                    &ws.beams,
                                    v,
                                    b_idx,
                                    eid,
                                    &new_recent,
                                    q_idx,
                                );
                            if matched {
                                let q = &graph.phased_subpaths[q_idx];
                                let q_res = ws.phased_res_u[q_idx];
                                let q_bonus = if q.is_long_read {
                                    q_res.max(0.5 * ref_cov).min(2.0 * ref_cov)
                                } else {
                                    q_res.min(ref_cov)
                                };
                                if q.is_snv_phased {
                                    best_snv_bonus = best_snv_bonus.max(q_bonus);
                                } else if q.is_gapped && !q.is_long_read {
                                    best_gapped_bonus = best_gapped_bonus.max(q_bonus);
                                } else {
                                    phased_bonus += q_bonus;
                                }
                            }
                        }
                        phased_bonus += best_gapped_bonus + best_snv_bonus;
                        let contra_pen = eval_hoisted_contra_pen(
                            graph,
                            csr,
                            &ws.beams,
                            v,
                            b_idx,
                            eid,
                            st,
                            &trans_checks,
                            &dn_checks,
                            &up_checks,
                        );
                        ws.to_push.push(BeamState {
                            score: st.score + es + ns + phased_bonus - trans_pen - contra_pen,
                            edge_bloom: st.edge_bloom | (1u64 << (eid & 63)),
                            node_bloom: st.node_bloom | (1u64 << (u & 63)),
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

#[allow(clippy::too_many_arguments)]
fn matches_beam_subpath(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    source_node: usize,
    beams: &[Vec<BeamState>],
    prev_node: usize,
    prev_beam_idx: usize,
    last_eid: usize,
    new_recent: &[u32],
    q_idx: usize,
) -> bool {
    let q = &graph.phased_subpaths[q_idx];
    let seq = q.edge_seq.as_slice();
    if seq.is_empty() || *seq.last().unwrap() != last_eid {
        return false;
    }
    if q.is_gapped {
        return matches_gapped_suffix(
            graph,
            beams,
            source_node,
            prev_node,
            prev_beam_idx,
            last_eid,
            seq,
            problem.phased_max_gap_bp[q_idx],
        );
    }
    if problem.phased_is_non_contig_only[q_idx] {
        if seq.len() <= MAX_PHASING_SPAN_EXONS {
            new_recent.len() >= seq.len()
                && new_recent[new_recent.len() - seq.len()..]
                    .iter()
                    .zip(seq.iter())
                    .all(|(&a, &b)| a as usize == b)
        } else {
            let tail = &seq[seq.len() - MAX_PHASING_SPAN_EXONS..];
            if new_recent.len() < MAX_PHASING_SPAN_EXONS
                || !new_recent[new_recent.len() - MAX_PHASING_SPAN_EXONS..]
                    .iter()
                    .zip(tail.iter())
                    .all(|(&a, &b)| a as usize == b)
            {
                return false;
            }
            matches_non_contig_suffix(
                graph,
                beams,
                source_node,
                prev_node,
                prev_beam_idx,
                last_eid,
                seq,
            )
        }
    } else {
        matches_full_edge_suffix(beams, prev_node, prev_beam_idx, last_eid, seq)
    }
}

#[allow(clippy::too_many_arguments)]
fn matches_gapped_suffix(
    graph: &SpliceGraph,
    beams: &[Vec<BeamState>],
    source_node: usize,
    prev_node: usize,
    prev_beam_idx: usize,
    last_eid: usize,
    needle: &[usize],
    max_gap_bp: u32,
) -> bool {
    if needle.is_empty() || *needle.last().unwrap() != last_eid {
        return false;
    }
    if needle.len() == 1 {
        return true;
    }
    let mut need_idx = needle.len() - 2;
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    let mut acc_bp = 0u32;
    while cur_node != source_node {
        if let Some(ex) = graph.exons.get(cur_node) {
            acc_bp = acc_bp.saturating_add(ex.end.saturating_sub(ex.start));
            if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                return false;
            }
        }
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, peid)) = st.prev else {
            return false;
        };
        if peid == needle[need_idx] {
            if need_idx == 0 {
                return true;
            }
            need_idx -= 1;
        } else if let Some(e) = graph.edges.get(peid) {
            if e.kind == EdgeKind::RetainedIntron {
                acc_bp = acc_bp.saturating_add(e.eff_len.round().max(0.0) as u32);
                if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                    return false;
                }
            }
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    false
}

fn matches_non_contig_suffix(
    graph: &SpliceGraph,
    beams: &[Vec<BeamState>],
    source_node: usize,
    prev_node: usize,
    prev_beam_idx: usize,
    last_eid: usize,
    needle: &[usize],
) -> bool {
    if needle.is_empty() || *needle.last().unwrap() != last_eid {
        return false;
    }
    if needle.len() == 1 {
        return true;
    }
    let mut need_idx = needle.len() - 2;
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    while cur_node != source_node {
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, peid)) = st.prev else {
            return false;
        };
        if let Some(e) = graph.edges.get(peid) {
            if e.kind != EdgeKind::Contiguous && e.kind != EdgeKind::SourceToExon {
                if peid != needle[need_idx] {
                    return false;
                }
                if need_idx == 0 {
                    return true;
                }
                need_idx -= 1;
            }
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    false
}

/// Checks if `anchor_eid` appears in the beam path ending at `(prev_node, prev_beam_idx)`
/// within intervening exonic span `<= max_gap_bp`.
#[allow(clippy::too_many_arguments)]
fn beam_has_anchor_within_gap(
    graph: &SpliceGraph,
    beams: &[Vec<BeamState>],
    source_node: usize,
    prev_node: usize,
    prev_beam_idx: usize,
    recent_non_contig: &[u32],
    anchor_eid: usize,
    max_gap_bp: u32,
) -> bool {
    if max_gap_bp == u32::MAX && recent_non_contig.contains(&(anchor_eid as u32)) {
        return true;
    }
    if let Some(st) = beams.get(prev_node).and_then(|b| b.get(prev_beam_idx)) {
        if (st.edge_bloom & (1u64 << (anchor_eid & 63))) == 0 {
            return false;
        }
    } else {
        return false;
    }
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    let mut acc_bp = 0u32;
    while cur_node != source_node {
        if let Some(ex) = graph.exons.get(cur_node) {
            acc_bp = acc_bp.saturating_add(ex.end.saturating_sub(ex.start));
            if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                return false;
            }
        }
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, peid)) = st.prev else {
            return false;
        };
        if peid == anchor_eid {
            return true;
        }
        if let Some(e) = graph.edges.get(peid) {
            if e.kind == EdgeKind::RetainedIntron {
                acc_bp = acc_bp.saturating_add(e.eff_len.round().max(0.0) as u32);
                if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                    return false;
                }
            }
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    false
}

/// Walks beam backpointers to detect a competing upstream branch sharing `anchor_eid.from`
/// or `anchor_eid.to` for long-read subpaths spanning `> MAX_PHASING_SPAN_EXONS` exons.
fn beam_has_competing_upstream(
    graph: &SpliceGraph,
    csr: &CsrGraph,
    beams: &[Vec<BeamState>],
    prev_node: usize,
    prev_beam_idx: usize,
    anchor_eid: usize,
    target_eid: usize,
) -> bool {
    let anc_edge = &graph.edges[anchor_eid];
    let stop_node = anc_edge.from;
    if let Some(st) = beams.get(prev_node).and_then(|b| b.get(prev_beam_idx)) {
        let mask = (1u64 << (anc_edge.from & 63)) | (1u64 << (anc_edge.to & 63));
        if (st.node_bloom & mask) == 0 {
            return false;
        }
    } else {
        return false;
    }
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    while cur_node != csr.source_node && cur_node > stop_node {
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, peid)) = st.prev else {
            return false;
        };
        if peid != anchor_eid {
            if let Some(ae) = graph.edges.get(peid) {
                if ae.kind != EdgeKind::Contiguous
                    && ae.kind != EdgeKind::SourceToExon
                    && (ae.from == anc_edge.from || ae.to == anc_edge.to)
                    && csr
                        .phased_pair_support
                        .get(&(peid, target_eid))
                        .copied()
                        .unwrap_or(0.0)
                        < 1.0
                {
                    return true;
                }
            }
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    false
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
    edge_bloom: u64,
    recent_non_contig: SmallVec<[u32; 6]>,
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
    // Scale bottleneck seed budget with cohort size N so every active sample s in 0..N
    // gets guaranteed per-sample bottleneck seeds (fixing old total_budget=24 starvation for s >= 3).
    let total_budget = if n > 1 && max_seeds > 1 {
        (max_seeds + 2 * n).clamp(24, MAX_LOCUS_PATHS_CAP)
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
        None,
        &mut beams,
        &mut deduped,
        &mut to_push,
        &mut out_seeds,
    );

    // 2. Fair per-sample bottleneck peeling for N > 1 cohorts:
    //    Rank active samples by descending unexplained residual energy (deterministic tie-break by s)
    //    and reserve >= 1 seed slot per active sample so 1-of-N rare isoforms in late samples (e.g. s=11)
    //    are never starved by earlier samples.
    if n > 1 && max_seeds > 1 && out_seeds.len() < total_budget {
        let mut active_samples: Vec<(f64, usize, Vec<f64>, Vec<f64>)> = Vec::with_capacity(n);
        for s in 0..n {
            let sample_has_splice = !csr.has_any_splice
                || graph.edges.iter().any(|e| {
                    e.kind == EdgeKind::Splice
                        && e.cov_per_sample.get(s).copied().unwrap_or(0.0) >= 1.0
                });
            if !sample_has_splice {
                continue;
            }
            let mut s_node_cap = vec![0.0f64; num_exons];
            for v in 0..num_exons {
                s_node_cap[v] = csr.exon_cov_per_sample[v * n + s];
            }
            let mut s_edge_cap = vec![0.0f64; graph.edges.len()];
            for (eid, e) in graph.edges.iter().enumerate() {
                s_edge_cap[eid] = e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
            }
            // Peel off capacities already represented by existing_paths or cohort seeds in sample s
            // in longest-first order, capping internal-start / internal-end paths by local flow surplus
            // so shorter nested seeds never steal incoming/outgoing flow from full-length rare isoforms!
            let mut pre_paths: Vec<&FlowPath> = existing_paths
                .iter()
                .chain(out_seeds.iter())
                .filter(|p| p.edges.len() >= 2 && !p.nodes.is_empty())
                .collect();
            pre_paths.sort_by(|a, b| {
                b.nodes
                    .len()
                    .cmp(&a.nodes.len())
                    .then_with(|| a.edges.cmp(&b.edges))
            });

            for p in pre_paths {
                let mut p_bn = f64::INFINITY;
                for &nid in &p.nodes {
                    p_bn = p_bn.min(s_node_cap[nid]);
                }
                for &eid in &p.edges[1..p.edges.len() - 1] {
                    p_bn = p_bn.min(s_edge_cap[eid]);
                }
                // Cap internal-start subtraction by remaining start flow surplus
                let first_v = p.nodes[0];
                if csr.in_non_src_deg[first_v] > 0 {
                    let in_rem: f64 = (csr.in_head[first_v]..csr.in_head[first_v + 1])
                        .map(|ipos| s_edge_cap[csr.in_eid[ipos]])
                        .sum();
                    p_bn = p_bn.min((s_node_cap[first_v] - in_rem).max(0.0));
                }
                // Cap internal-end subtraction by remaining end flow surplus
                let last_v = *p.nodes.last().unwrap();
                if csr.out_non_snk_deg[last_v] > 0 {
                    let out_rem: f64 = (csr.out_head[last_v]..csr.out_head[last_v + 1])
                        .filter(|&epos| csr.out_kind[epos] != EdgeKind::ExonToSink)
                        .map(|epos| s_edge_cap[csr.out_eid[epos]])
                        .sum();
                    p_bn = p_bn.min((s_node_cap[last_v] - out_rem).max(0.0));
                }
                if p_bn.is_finite() && p_bn >= 1.0 {
                    for &nid in &p.nodes {
                        s_node_cap[nid] = (s_node_cap[nid] - p_bn).max(0.0);
                    }
                    for &eid in &p.edges[1..p.edges.len() - 1] {
                        s_edge_cap[eid] = (s_edge_cap[eid] - p_bn).max(0.0);
                    }
                }
            }
            let residual_energy: f64 = if csr.has_any_splice {
                csr.splice_eids.iter().map(|&eid| s_edge_cap[eid]).sum()
            } else {
                s_node_cap.iter().sum()
            };
            if residual_energy >= 1.0 {
                active_samples.push((residual_energy, s, s_node_cap, s_edge_cap));
            }
        }

        // Prioritize high residual-energy samples deterministically
        active_samples.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let num_active = active_samples.len();
        for (idx, (_, s, mut s_node_cap, mut s_edge_cap)) in active_samples.into_iter().enumerate()
        {
            let budget_left = total_budget.saturating_sub(out_seeds.len());
            if budget_left == 0 {
                break;
            }
            let remaining_after = num_active - idx - 1;
            let per_sample_cap = budget_left.saturating_sub(remaining_after).clamp(1, 4);
            peel_bottleneck_with_caps(
                problem,
                graph,
                csr,
                existing_paths,
                &existing_hashes,
                &mut seen_hashes,
                &mut s_node_cap,
                &mut s_edge_cap,
                allow_retained,
                per_sample_cap,
                Some(s),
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
    sample_idx: Option<usize>,
    beams: &mut [Vec<BnState>],
    deduped: &mut Vec<BnState>,
    to_push: &mut Vec<BnState>,
    out_seeds: &mut Vec<FlowPath>,
) {
    let num_exons = csr.num_exons;
    let sample_unit_dir: Option<Vec<f64>> = sample_idx.map(|s| {
        let mut d = vec![0.0f64; csr.n_samples];
        if s < d.len() {
            d[s] = 1.0;
        }
        d
    });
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
            let weak_s = match sample_idx {
                Some(s) => csr.sample_is_weak_start(v, s),
                None => csr.node_is_weak_start[v],
            };
            let eff_bn = if weak_s { 0.25 * bn } else { bn };
            beams[v].push(BnState {
                score: eff_bn,
                raw_bn: bn,
                sum_cap: bn,
                step_cnt: 1,
                phased_cnt: 0,
                start_p: csr.node_p_start[v],
                weak_start: weak_s,
                edge_bloom: 1u64 << (eid & 63),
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
                        let weak_e = match sample_idx {
                            Some(s) => csr.sample_is_weak_end(v, s),
                            None => csr.node_is_weak_end[v],
                        };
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
                        // Hoist & deduplicate bottleneck contradiction checks OUT of the beam loop
                        // sorted ascending by discount (smallest/strongest discount first).
                        let mut bn_contra_checks: SmallVec<[(usize, u32, f64); 4]> =
                            SmallVec::new();
                        if kind != EdgeKind::Contiguous {
                            for c in &csr.phased_commit_at_node[v] {
                                if c.expected_out_eid == eid
                                    || rem_edge_cap[c.expected_out_eid] < 1.0
                                {
                                    continue;
                                }
                                if csr
                                    .phased_pair_support
                                    .get(&(c.anchor_eid, eid))
                                    .copied()
                                    .unwrap_or(0.0)
                                    >= 1.0
                                {
                                    continue;
                                }
                                let disc = if c.is_long_read {
                                    0.15
                                } else if c.is_snv_phased {
                                    0.22
                                } else {
                                    0.35
                                };
                                bn_contra_checks.push((c.anchor_eid, c.max_gap_bp, disc));
                            }
                            for &(edge_a, tot, _) in &csr.snv_trans_for_edge[eid] {
                                if tot < 3.0
                                    || csr
                                        .phased_pair_support
                                        .get(&(edge_a, eid))
                                        .copied()
                                        .unwrap_or(0.0)
                                        >= 1.0
                                {
                                    continue;
                                }
                                bn_contra_checks.push((edge_a, u32::MAX, 0.20));
                            }
                            if bn_contra_checks.len() > 1 {
                                bn_contra_checks.sort_by(|a, b| a.2.total_cmp(&b.2));
                                let mut write_i = 0usize;
                                for read_i in 0..bn_contra_checks.len() {
                                    let item = bn_contra_checks[read_i];
                                    let dup = bn_contra_checks[..write_i]
                                        .iter()
                                        .any(|&(a, g, _)| a == item.0 && g == item.1);
                                    if !dup {
                                        bn_contra_checks[write_i] = item;
                                        write_i += 1;
                                    }
                                }
                                bn_contra_checks.truncate(write_i);
                            }
                        }

                        to_push.clear();
                        for (b_idx, st) in beams[v].iter().enumerate() {
                            let new_raw_bn = st.raw_bn.min(step_cap);
                            let mut new_recent = st.recent_non_contig.clone();
                            let mut new_phased = st.phased_cnt;
                            let mut gapped_inc = 0u32;
                            let mut snv_inc = 0u32;
                            if kind != EdgeKind::Contiguous {
                                new_recent.push(eid as u32);
                                if new_recent.len() > MAX_PHASING_SPAN_EXONS {
                                    new_recent.remove(0);
                                }
                            }
                            for &q_idx in matching_qs {
                                let mask = csr.phased_bloom_mask[q_idx];
                                if (st.edge_bloom & mask) != mask {
                                    continue;
                                }
                                let q = &graph.phased_subpaths[q_idx];
                                let matched = if q.is_gapped {
                                    matches_bn_gapped_suffix(
                                        graph,
                                        beams,
                                        csr.source_node,
                                        v,
                                        b_idx,
                                        eid,
                                        q.edge_seq.as_slice(),
                                        problem.phased_max_gap_bp[q_idx],
                                    )
                                } else if problem.phased_is_non_contig_only[q_idx] {
                                    let seq = q.edge_seq.as_slice();
                                    if seq.len() <= MAX_PHASING_SPAN_EXONS {
                                        new_recent.len() >= seq.len()
                                            && new_recent[new_recent.len() - seq.len()..]
                                                .iter()
                                                .zip(seq.iter())
                                                .all(|(&a, &b)| a as usize == b)
                                    } else {
                                        let tail = &seq[seq.len() - MAX_PHASING_SPAN_EXONS..];
                                        new_recent.len() >= MAX_PHASING_SPAN_EXONS
                                            && new_recent
                                                [new_recent.len() - MAX_PHASING_SPAN_EXONS..]
                                                .iter()
                                                .zip(tail.iter())
                                                .all(|(&a, &b)| a as usize == b)
                                            && matches_bn_non_contig_suffix(
                                                graph,
                                                beams,
                                                csr.source_node,
                                                v,
                                                b_idx,
                                                eid,
                                                seq,
                                            )
                                    }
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
                                    if q.is_long_read {
                                        new_phased += 3;
                                    } else if q.is_snv_phased {
                                        snv_inc = snv_inc.max(2);
                                    } else if q.is_gapped {
                                        gapped_inc = gapped_inc.max(1);
                                    } else {
                                        new_phased += 1;
                                    }
                                }
                            }
                            new_phased += gapped_inc + snv_inc;

                            let mut contra_discount = 1.0f64;
                            for &(anchor_eid, max_gap, disc) in &bn_contra_checks {
                                if disc >= contra_discount {
                                    break;
                                }
                                if bn_has_anchor_within_gap(
                                    graph,
                                    beams,
                                    csr.source_node,
                                    v,
                                    b_idx,
                                    &st.recent_non_contig,
                                    anchor_eid,
                                    max_gap,
                                ) {
                                    contra_discount = disc;
                                    break;
                                }
                            }

                            let new_steps = st.step_cnt + 1;
                            let new_sum = st.sum_cap + edge_cap + node_cap;
                            let eff = (if st.weak_start {
                                0.25 * new_raw_bn
                            } else {
                                new_raw_bn
                            }) * contra_discount;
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
                                edge_bloom: st.edge_bloom | (1u64 << (eid & 63)),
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

        if let Some(ext_seq) =
            extend_to_full_length_backbone_dir(graph, csr, &rev_edges, sample_unit_dir.as_deref())
        {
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

#[allow(clippy::too_many_arguments)]
fn matches_bn_gapped_suffix(
    graph: &SpliceGraph,
    beams: &[Vec<BnState>],
    source_node: usize,
    prev_node: usize,
    prev_beam_idx: usize,
    last_eid: usize,
    needle: &[usize],
    max_gap_bp: u32,
) -> bool {
    if needle.is_empty() || *needle.last().unwrap() != last_eid {
        return false;
    }
    if needle.len() == 1 {
        return true;
    }
    let mut need_idx = needle.len() - 2;
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    let mut acc_bp = 0u32;
    while cur_node != source_node {
        if let Some(ex) = graph.exons.get(cur_node) {
            acc_bp = acc_bp.saturating_add(ex.end.saturating_sub(ex.start));
            if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                return false;
            }
        }
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, peid)) = st.prev else {
            return false;
        };
        if peid == needle[need_idx] {
            if need_idx == 0 {
                return true;
            }
            need_idx -= 1;
        } else if let Some(e) = graph.edges.get(peid) {
            if e.kind == EdgeKind::RetainedIntron {
                acc_bp = acc_bp.saturating_add(e.eff_len.round().max(0.0) as u32);
                if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                    return false;
                }
            }
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    false
}

fn matches_bn_non_contig_suffix(
    graph: &SpliceGraph,
    beams: &[Vec<BnState>],
    source_node: usize,
    prev_node: usize,
    prev_beam_idx: usize,
    last_eid: usize,
    needle: &[usize],
) -> bool {
    if needle.is_empty() || *needle.last().unwrap() != last_eid {
        return false;
    }
    if needle.len() == 1 {
        return true;
    }
    let mut need_idx = needle.len() - 2;
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    while cur_node != source_node {
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, peid)) = st.prev else {
            return false;
        };
        if let Some(e) = graph.edges.get(peid) {
            if e.kind != EdgeKind::Contiguous && e.kind != EdgeKind::SourceToExon {
                if peid != needle[need_idx] {
                    return false;
                }
                if need_idx == 0 {
                    return true;
                }
                need_idx -= 1;
            }
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn bn_has_anchor_within_gap(
    graph: &SpliceGraph,
    beams: &[Vec<BnState>],
    source_node: usize,
    prev_node: usize,
    prev_beam_idx: usize,
    recent_non_contig: &[u32],
    anchor_eid: usize,
    max_gap_bp: u32,
) -> bool {
    if max_gap_bp == u32::MAX && recent_non_contig.contains(&(anchor_eid as u32)) {
        return true;
    }
    if let Some(st) = beams.get(prev_node).and_then(|b| b.get(prev_beam_idx)) {
        if (st.edge_bloom & (1u64 << (anchor_eid & 63))) == 0 {
            return false;
        }
    } else {
        return false;
    }
    let mut cur_node = prev_node;
    let mut cur_bidx = prev_beam_idx;
    let mut acc_bp = 0u32;
    while cur_node != source_node {
        if let Some(ex) = graph.exons.get(cur_node) {
            acc_bp = acc_bp.saturating_add(ex.end.saturating_sub(ex.start));
            if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                return false;
            }
        }
        let Some(st) = beams.get(cur_node).and_then(|b| b.get(cur_bidx)) else {
            return false;
        };
        let Some((pn, pb, peid)) = st.prev else {
            return false;
        };
        if peid == anchor_eid {
            return true;
        }
        if let Some(e) = graph.edges.get(peid) {
            if e.kind == EdgeKind::RetainedIntron {
                acc_bp = acc_bp.saturating_add(e.eff_len.round().max(0.0) as u32);
                if max_gap_bp != u32::MAX && acc_bp > max_gap_bp {
                    return false;
                }
            }
        }
        cur_node = pn;
        cur_bidx = pb;
    }
    false
}

/// Extends a mid-gene path starting/ending at a weak internal node along the highest-support
/// spliced/contiguous upstream/downstream backbone to a genuine terminal.
#[allow(dead_code)]
fn extend_to_full_length_backbone(
    graph: &SpliceGraph,
    csr: &CsrGraph,
    edge_seq: &[usize],
) -> Option<Vec<usize>> {
    extend_to_full_length_backbone_dir(graph, csr, edge_seq, None)
}

/// Direction-aware backbone extension: uses active-sample flow surplus in `u_dir` when provided
/// (or max-over-sample `min_in_frac`/`min_out_frac` when `u_dir` is `None`), preventing 1-of-N
/// shorter nested isoforms from being forced into longer superchains.
fn extend_to_full_length_backbone_dir(
    graph: &SpliceGraph,
    csr: &CsrGraph,
    edge_seq: &[usize],
    u_dir: Option<&[f64]>,
) -> Option<Vec<usize>> {
    let num_exons = csr.num_exons;
    let n = csr.n_samples;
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

    let start_in_frac = match u_dir {
        Some(u) => {
            let ex_u = dot_f64(u, &csr.exon_cov_per_sample[start_v * n..(start_v + 1) * n]);
            if ex_u > 1e-6 {
                dot_f64(
                    u,
                    &csr.in_edge_cov_per_sample[start_v * n..(start_v + 1) * n],
                ) / ex_u
            } else {
                csr.min_in_frac[start_v]
            }
        }
        None => csr.min_in_frac[start_v],
    };
    let end_out_frac = match u_dir {
        Some(u) => {
            let ex_u = dot_f64(u, &csr.exon_cov_per_sample[end_v * n..(end_v + 1) * n]);
            if ex_u > 1e-6 {
                dot_f64(u, &csr.out_edge_cov_per_sample[end_v * n..(end_v + 1) * n]) / ex_u
            } else {
                csr.min_out_frac[end_v]
            }
        }
        None => csr.min_out_frac[end_v],
    };

    let mut need_left = csr.in_non_src_deg[start_v] > 0 && start_in_frac > 0.70;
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
            let contig_cov: f64 = match u_dir {
                Some(u) => dot_f64(u, &csr.edge_cov_per_sample_by_eid[eid * n..(eid + 1) * n]),
                None => graph.edges[eid]
                    .cov_per_sample
                    .iter()
                    .map(|&c| c.max(0.0) as f64)
                    .sum(),
            };
            let mut max_in_splice_cov = 0.0f64;
            for ipos in csr.in_head[m]..csr.in_head[m + 1] {
                if csr.in_kind[ipos] == EdgeKind::Splice {
                    let ieid = csr.in_eid[ipos];
                    let icov = match u_dir {
                        Some(u) => {
                            dot_f64(u, &csr.edge_cov_per_sample_by_eid[ieid * n..(ieid + 1) * n])
                        }
                        None => csr.in_cov_sum[ipos],
                    };
                    max_in_splice_cov = max_in_splice_cov.max(icov);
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

    let need_right = csr.out_non_snk_deg[end_v] > 0 && end_out_frac > 0.70;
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
            } else if csr.min_in_frac[v] <= 0.65 {
                2.5
            } else {
                0.0
            };
            let start_pen = match u_dir {
                Some(u) => csr.dir_source_pen_start(v, u),
                None => csr.source_pen_start[v],
            };
            let total_sc = sc_v - start_pen + term_bonus;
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
                } else if csr.min_out_frac[v] <= 0.65 {
                    2.5
                } else {
                    0.0
                };
                let end_pen = match u_dir {
                    Some(u) => csr.dir_sink_pen_end(v, u),
                    None => csr.sink_pen_end[v],
                };
                let total_sc = sc_v - end_pen + term_bonus;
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

    #[test]
    fn deep_locus_phasing_commitment_deduplication_and_speed_guard() {
        use crate::flow::solve_nmf_flow;
        use crate::types::{LongReadCalibration, PhasedSubpath};

        // Synthetic 32-exon deep PacBio locus with 4 overlapping multi-exon isoforms (two cassette
        // skips at exon 10 and exon 22 -> 2x2 combinations) and 160 redundant long-read
        // PhasedSubpath chains replicating the deep ALB/ITIH2/FLNA locus bottleneck.
        let n_ex = 32usize;
        let src = n_ex;
        let snk = n_ex + 1;
        let exons: Vec<ExonNode> = (0..n_ex)
            .map(|i| {
                let s = 100 + (i as u32) * 300;
                ExonNode {
                    id: i,
                    start: s,
                    end: s + 120,
                    is_tss_candidate: i == 0,
                    is_tes_candidate: i == n_ex - 1,
                    p_tss: if i == 0 { 0.9 } else { 0.05 },
                    p_tes: if i == n_ex - 1 { 0.9 } else { 0.05 },
                    cov_per_sample: vec![if i == 10 || i == 22 { 80.0 } else { 160.0 }],
                    cov_cv_per_sample: vec![0.0],
                    adj_intron_cov_per_sample: vec![0.0],
                }
            })
            .collect();

        let mut edges = Vec::new();
        let mut add_edge = |from: usize, to: usize, kind: EdgeKind, cov: f32| -> usize {
            let id = edges.len();
            edges.push(GraphEdge {
                id,
                from,
                to,
                kind,
                cov_per_sample: vec![cov],
                eff_len: 1.0,
                overhang_entropy: if kind == EdgeKind::Splice { 0.5 } else { 0.0 },
                junc_canonical_logodds: if kind == EdgeKind::Splice { 2.5 } else { 0.0 },
                junc_active_sample_frac: 1.0,
                junc_support: if kind == EdgeKind::Splice { cov } else { 0.0 },
                junc_phasing_ratio: 0.0,
            });
            id
        };
        add_edge(src, 0, EdgeKind::SourceToExon, 160.0);
        let mut step_eid = vec![0usize; n_ex - 1];
        for (i, slot) in step_eid.iter_mut().enumerate() {
            let cov = if i == 9 || i == 10 || i == 21 || i == 22 {
                80.0
            } else {
                160.0
            };
            *slot = add_edge(i, i + 1, EdgeKind::Splice, cov);
        }
        let skip10 = add_edge(9, 11, EdgeKind::Splice, 80.0);
        let skip22 = add_edge(21, 23, EdgeKind::Splice, 80.0);
        add_edge(n_ex - 1, snk, EdgeKind::ExonToSink, 160.0);

        let build_iso_edges = |use_skip10: bool, use_skip22: bool| -> Vec<usize> {
            let mut seq = Vec::new();
            let mut i = 0usize;
            while i < n_ex - 1 {
                if i == 9 && use_skip10 {
                    seq.push(skip10);
                    i = 11;
                } else if i == 21 && use_skip22 {
                    seq.push(skip22);
                    i = 23;
                } else {
                    seq.push(step_eid[i]);
                    i += 1;
                }
            }
            seq
        };

        // Populate 160 redundant long-read phased subpaths across the 4 isoforms (40 copies each
        // with distinct start slices, mimicking deep PacBio 5'-end variation).
        let mut phased_subpaths = Vec::new();
        let mut raw_commit_pairs = 0usize;
        for &(s10, s22) in &[(false, false), (false, true), (true, false), (true, true)] {
            let full_e = build_iso_edges(s10, s22);
            for rep in 0..40usize {
                let slice_start = rep % 5;
                let sub = full_e[slice_start..].to_vec();
                raw_commit_pairs += sub.len().saturating_sub(1);
                phased_subpaths.push(PhasedSubpath {
                    edge_seq: sub.into(),
                    counts_per_sample: vec![1.0],
                    expected_span_bp: 0,
                    is_gapped: false,
                    is_long_read: true,
                    is_snv_phased: false,
                });
            }
        }

        let graph = SpliceGraph {
            chrom_id: 0,
            strand: Strand::Plus,
            start: 100,
            end: exons.last().unwrap().end,
            source_node: src,
            sink_node: snk,
            exons,
            edges,
            phased_subpaths,
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.long_reads.push(LongReadCalibration::default());

        let problem = FlowProblem::from_graph(&graph, &calib);
        let csr = CsrGraph::from_problem(&problem, &graph);

        // Verify PhasingCommitment deduplication collapsed >=10x redundant (a, b, q) entries!
        let dedup_commits: usize = csr.phased_commit_at_node.iter().map(|v| v.len()).sum();
        assert!(
            dedup_commits * 10 < raw_commit_pairs,
            "expected >=10x deduplication of PhasingCommitments: dedup={dedup_commits}, raw={raw_commit_pairs}"
        );

        // Verify full NMF flow solve finishes fast and recovers all 4 phased isoforms cleanly!
        let t0 = std::time::Instant::now();
        let cands = solve_nmf_flow(&graph, &calib);
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "deep 32-exon locus took too long: {:.3}s",
            elapsed.as_secs_f64()
        );
        assert_eq!(
            cands.len(),
            4,
            "expected all 4 phased isoforms on 32-exon deep locus, got {}",
            cands.len()
        );
    }
}
