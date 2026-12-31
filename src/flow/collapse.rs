use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::Ordering;

use crate::flow::irls::{
    evaluate_loo_masked_comp_cached_ws, evaluate_objective_parts_indexed,
    evaluate_objective_parts_ws, prepare_loo_base_ws, solve_irls_nnls_ws, FlowPath, FlowProblem,
    IrlsWorkspace,
};
use crate::flow::safe_fdsc::{compute_identifiability_certs, path_contradicts_spanning_phasing};
use crate::graph::builder::{
    compute_cohort_polya_weights, is_polya_sample_active_in_cohort, CohortPolyaWeights,
};
use crate::graph::filters::nb_loglik_core;
use crate::types::{
    CandidateTranscript, CohortCalibration, EdgeKind, IdentifiabilityCert, RnaCalibration,
    SpliceGraph, Strand, TssSupport,
};

#[derive(Clone, Debug)]
struct SurvivingPath {
    path: FlowPath,
    weights: Vec<f64>,
    delta_mdl_on_removal: f64,
    exons: Vec<(u32, u32)>,
    p_tss: f32,
    p_tes: f32,
    identifiability: IdentifiabilityCert,
}

#[inline]
fn is_guide_internal_split_boundary(graph: &SpliceGraph, u: usize, w_node: usize) -> bool {
    let ue = &graph.exons[u];
    let we = &graph.exons[w_node];
    let split_left_end = ue.end;
    let split_right_start = we.start;
    graph
        .guide_transcripts
        .iter()
        .any(|g| g.end == split_left_end || g.start == split_right_start)
}

/// Returns `true` iff `(a, b)` (in either order) are two non-guide truncated subpaths of `full`
/// terminating and starting at a shared (or `Contiguous`-adjacent) internal boundary `(u, w)`
/// with weak boundary evidence (`p_end(u) < 0.55 || p_start(w) < 0.55`).
pub(crate) fn path_pair_splits_weak_internal(
    graph: &SpliceGraph,
    full: &FlowPath,
    a: &FlowPath,
    b: &FlowPath,
) -> bool {
    if full.introns.is_empty() || full.nodes.len() < 3 {
        return false;
    }

    for (left, right) in [(a, b), (b, a)] {
        if left.is_guide_seeded || right.is_guide_seeded {
            continue;
        }
        let ml = left.nodes.len();
        let mr = right.nodes.len();
        if ml == 0 || mr == 0 || ml >= full.nodes.len() || mr >= full.nodes.len() {
            continue;
        }

        for pos_l in 0..(full.nodes.len() - 1) {
            if full.nodes[pos_l] != left.nodes[ml - 1] || pos_l + 1 < ml {
                continue;
            }
            let l_start_in_full = pos_l + 1 - ml;
            if full.nodes[l_start_in_full..=pos_l] != left.nodes[..] {
                continue;
            }
            if ml >= 2 && full.edges[(l_start_in_full + 1)..=pos_l] != left.edges[1..ml] {
                continue;
            }

            let mut candidate_r_positions = [None, None];
            if pos_l > 0 {
                candidate_r_positions[0] = Some(pos_l);
            }
            if pos_l + 1 < full.nodes.len()
                && graph.edges[full.edges[pos_l + 1]].kind == EdgeKind::Contiguous
            {
                candidate_r_positions[1] = Some(pos_l + 1);
            }

            for opt_pr in candidate_r_positions {
                let Some(pos_r) = opt_pr else { continue };
                if pos_r == 0 || pos_r + mr > full.nodes.len() {
                    continue;
                }
                if pos_r == pos_l && mr <= 1 {
                    continue;
                }
                if full.nodes[pos_r..(pos_r + mr)] != right.nodes[..] {
                    continue;
                }
                if mr >= 2 && full.edges[(pos_r + 1)..(pos_r + mr)] != right.edges[1..mr] {
                    continue;
                }

                let u = full.nodes[pos_l];
                let w_node = full.nodes[pos_r];
                if is_guide_internal_split_boundary(graph, u, w_node) {
                    continue;
                }
                let p_end_u = match graph.strand {
                    Strand::Minus => graph.exons[u].p_tss,
                    Strand::Plus | Strand::Unstranded => graph.exons[u].p_tes,
                };
                let p_start_w = match graph.strand {
                    Strand::Minus => graph.exons[w_node].p_tes,
                    Strand::Plus | Strand::Unstranded => graph.exons[w_node].p_tss,
                };
                if p_end_u < 0.55 || p_start_w < 0.55 {
                    return true;
                }
            }
        }
    }

    false
}

#[inline]
fn pure_lr_path_lrs(graph: &SpliceGraph, path: &FlowPath) -> f32 {
    if path.is_guide_seeded {
        if let Some(gi) = path.guide_idx {
            if let Some(g) = graph.guide_transcripts.get(gi) {
                return compute_long_read_support(graph, g.start, g.end, &g.introns);
            }
        }
    }
    let start = path
        .nodes
        .first()
        .and_then(|&nid| graph.exons.get(nid))
        .map(|e| e.start)
        .unwrap_or(graph.start);
    let end = path
        .nodes
        .last()
        .and_then(|&nid| graph.exons.get(nid))
        .map(|e| e.end)
        .unwrap_or(graph.end);
    compute_long_read_support(graph, start, end, &path.introns)
}

/// Returns `Some(g_lrs)` when pure-`--long` guide `paths[idx]` has direct full-length FSM read
/// support (`>= 1.0`). Because `Tier 1` in `select_and_resolve_expressed_lr_guides` already
/// filters 5'-truncated sub-chain decoys before graph construction, rescuing admitted guides
/// with `g_lrs >= 1.0` prevents chimeric super-paths or longer siblings from zeroing out
/// verified expressed guides during NNLS flow allocation.
fn pure_lr_guide_needs_rescue(
    graph: &SpliceGraph,
    paths: &[FlowPath],
    _w: &[Vec<f64>],
    idx: usize,
) -> Option<f32> {
    if !graph.is_pure_long_read || !paths[idx].is_guide_seeded {
        return None;
    }
    let g_lrs = pure_lr_path_lrs(graph, &paths[idx]);
    if g_lrs >= 1.0 {
        Some(g_lrs)
    } else {
        None
    }
}

#[inline]
fn is_protected_guide(paths: &[FlowPath], w: &[Vec<f64>], idx: usize, graph: &SpliceGraph) -> bool {
    let path = &paths[idx];
    if !path.is_guide_seeded {
        return false;
    }
    if graph.is_pure_long_read && pure_lr_path_lrs(graph, path) >= 1.0 {
        return true;
    }
    w[idx].iter().any(|&v| v >= 0.25)
        && path.edges.iter().all(|&eid| {
            let e = &graph.edges[eid];
            e.kind != EdgeKind::Splice || e.cov_per_sample.iter().sum::<f32>() >= 1.0
        })
}

struct CrossoverPhasingIndex {
    q_cnts: Vec<f32>,
    strong_by_a: Vec<Vec<(usize, usize, usize)>>, // a -> (b, eb.from, q_idx)
    strong_by_b: Vec<Vec<(usize, usize, usize)>>, // b -> (a, ea.to, q_idx)
    trans_by_a: Vec<Vec<(usize, usize)>>,         // a -> (b, tc_idx)
}

impl CrossoverPhasingIndex {
    fn new(graph: &SpliceGraph) -> Self {
        let n_edges = graph.edges.len();
        let edge_cov_sum: Vec<f32> = graph
            .edges
            .iter()
            .map(|e| e.cov_per_sample.iter().sum())
            .collect();
        let mut q_cnts = Vec::with_capacity(graph.phased_subpaths.len());
        let mut strong_by_a: Vec<Vec<(usize, usize, usize)>> = Vec::new();
        let mut strong_by_b: Vec<Vec<(usize, usize, usize)>> = Vec::new();
        if !graph.phased_subpaths.is_empty() {
            strong_by_a.resize_with(n_edges, Vec::new);
            strong_by_b.resize_with(n_edges, Vec::new);
            let n_samp_max = graph
                .edges
                .first()
                .map(|e| e.cov_per_sample.len())
                .unwrap_or(1);
            let mut seen_uncond_pair: HashSet<(usize, usize)> = HashSet::new();
            for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
                let q_cnt: f32 = q.counts_per_sample.iter().sum();
                q_cnts.push(q_cnt);
                // SNV cis subpaths are positive-only; trans incompatibilities use `trans_by_a`.
                if q.is_snv_phased || q.edge_seq.len() < 2 {
                    continue;
                }
                let min_abs = if q.is_long_read { 1.0 } else { 2.0 };
                if q_cnt < min_abs {
                    continue;
                }
                let is_uncond = n_samp_max <= 1 || q.is_long_read;
                for i in 0..q.edge_seq.len() {
                    let a = q.edge_seq[i];
                    let Some(ea) = graph.edges.get(a) else {
                        continue;
                    };
                    if ea.kind == EdgeKind::Contiguous {
                        continue;
                    }
                    let ca = edge_cov_sum[a];
                    for &b in &q.edge_seq[(i + 1)..] {
                        let Some(eb) = graph.edges.get(b) else {
                            continue;
                        };
                        if eb.kind == EdgeKind::Contiguous {
                            continue;
                        }
                        let min_cov = ca.min(edge_cov_sum[b]).max(1.0);
                        if q.is_long_read || q.is_snv_phased || q_cnt >= 0.15 * min_cov {
                            if is_uncond && !seen_uncond_pair.insert((a, b)) {
                                continue;
                            }
                            strong_by_a[a].push((b, eb.from, q_idx));
                            strong_by_b[b].push((a, ea.to, q_idx));
                        }
                    }
                }
            }
        }
        let mut trans_by_a: Vec<Vec<(usize, usize)>> = Vec::new();
        if !graph.snv_trans_conflicts.is_empty() {
            trans_by_a.resize_with(n_edges, Vec::new);
            for (tc_idx, tc) in graph.snv_trans_conflicts.iter().enumerate() {
                if tc.edge_a < n_edges && tc.edge_b < n_edges {
                    trans_by_a[tc.edge_a].push((tc.edge_b, tc_idx));
                }
            }
        }
        Self {
            q_cnts,
            strong_by_a,
            strong_by_b,
            trans_by_a,
        }
    }

    fn status(
        &self,
        problem: &FlowProblem,
        graph: &SpliceGraph,
        cand: &FlowPath,
        cross_node_idx: usize,
    ) -> (bool, bool) {
        if (graph.phased_subpaths.is_empty() && graph.snv_trans_conflicts.is_empty())
            || cross_node_idx == 0
            || cross_node_idx + 1 >= cand.edges.len()
        {
            return (true, false);
        }
        let left_edges = &cand.edges[1..=cross_node_idx];
        let right_edges = &cand.edges[(cross_node_idx + 1)..cand.edges.len().saturating_sub(1)];
        if left_edges.is_empty() || right_edges.is_empty() {
            return (true, false);
        }

        // 1. Direct positive support across crossover (last edge of any matching subpath lies in cand[cross+1..])
        for &eid in &cand.edges[(cross_node_idx + 1)..] {
            if let Some(q_list) = problem.phased_by_last_edge_vec.get(eid) {
                for &q_idx in q_list {
                    let q = &graph.phased_subpaths[q_idx];
                    if self.q_cnts[q_idx] < 1.0 || q.edge_seq.len() < 2 {
                        continue;
                    }
                    if problem.subpath_matches_path(graph, q_idx, cand) {
                        let hits_l = q.edge_seq.iter().any(|e| left_edges.contains(e));
                        let hits_r = q.edge_seq.iter().any(|e| right_edges.contains(e));
                        if hits_l && hits_r {
                            return (true, true);
                        }
                    }
                }
            }
        }

        // 1b. Reject explicit SNV trans-haplotype incompatibilities across the crossover
        if !self.trans_by_a.is_empty() {
            for &a in left_edges {
                if let Some(tlist) = self.trans_by_a.get(a) {
                    for &(b, tc_idx) in tlist {
                        if right_edges.contains(&b) {
                            let tc = &graph.snv_trans_conflicts[tc_idx];
                            let n_samp = problem.n_samples;
                            let tc_tot: f32 = tc.counts_per_sample.iter().sum();
                            let all_trans = tc_tot >= 4.0
                                && (n_samp <= 1
                                    || (0..n_samp).all(|s| {
                                        let ca = graph.edges[a]
                                            .cov_per_sample
                                            .get(s)
                                            .copied()
                                            .unwrap_or(0.0);
                                        let cb = graph.edges[b]
                                            .cov_per_sample
                                            .get(s)
                                            .copied()
                                            .unwrap_or(0.0);
                                        let ct =
                                            tc.counts_per_sample.get(s).copied().unwrap_or(0.0);
                                        ca < 1.0 || cb < 1.0 || ct >= 3.0
                                    }));
                            if all_trans {
                                return (false, false);
                            }
                        }
                    }
                }
            }
        }

        let left_nodes = &cand.nodes[..=cross_node_idx];
        let right_nodes = &cand.nodes[cross_node_idx..];

        // 2. Reject crossover if it contradicts any strongly supported contiguous, gapped, or long-read subpath
        for &a in left_edges {
            if let Some(pairs) = self.strong_by_a.get(a) {
                for &(b, eb_from, q_idx) in pairs {
                    if !right_edges.contains(&b) && right_nodes.contains(&eb_from) {
                        let pos_eb = cand.nodes.iter().position(|&nid| nid == eb_from);
                        if let Some(cand_e) = pos_eb.and_then(|p| cand.edges.get(p + 1).copied()) {
                            let q = &graph.phased_subpaths[q_idx];
                            let n_samp = graph.edges[cand_e].cov_per_sample.len();
                            let all_covered = n_samp <= 1
                                || q.is_long_read
                                || (0..n_samp).all(|s| {
                                    let cov_cand = graph.edges[cand_e]
                                        .cov_per_sample
                                        .get(s)
                                        .copied()
                                        .unwrap_or(0.0);
                                    let cov_q = q.counts_per_sample.get(s).copied().unwrap_or(0.0);
                                    cov_cand < 1.0 || cov_q >= 0.5
                                });
                            if all_covered {
                                return (false, false);
                            }
                        }
                    }
                }
            }
        }
        for &b in right_edges {
            if let Some(pairs) = self.strong_by_b.get(b) {
                for &(a, ea_to, q_idx) in pairs {
                    if !left_edges.contains(&a) && left_nodes.contains(&ea_to) {
                        let pos_ea = cand.nodes.iter().position(|&nid| nid == ea_to);
                        if let Some(cand_e) = pos_ea.and_then(|p| cand.edges.get(p).copied()) {
                            let q = &graph.phased_subpaths[q_idx];
                            let n_samp = graph.edges[cand_e].cov_per_sample.len();
                            let all_covered = n_samp <= 1
                                || q.is_long_read
                                || (0..n_samp).all(|s| {
                                    let cov_cand = graph.edges[cand_e]
                                        .cov_per_sample
                                        .get(s)
                                        .copied()
                                        .unwrap_or(0.0);
                                    let cov_q = q.counts_per_sample.get(s).copied().unwrap_or(0.0);
                                    cov_cand < 1.0 || cov_q >= 0.5
                                });
                            if all_covered {
                                return (false, false);
                            }
                        }
                    }
                }
            }
        }

        (true, false)
    }
}

/// Prunes low-weight non-guide crossover chimeras whose non-contiguous splice edges are already
/// 100% covered by two strongly supported parent isoforms `(a, b)` when the crossover contradicts
/// spanning `PhasedSubpath` / `LongReadChain` phasing across the shared merge node and carries
/// tiny noise-level weight (`< 8%` of parent isoforms, with zero independent 1-of-N sample support).
fn prune_phasing_contradicting_chimeras(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut IrlsWorkspace,
    paths: &mut Vec<FlowPath>,
    w: &mut Vec<Vec<f64>>,
    last_deltas: &mut Vec<f64>,
    j_cur: &mut f64,
) {
    let k = paths.len();
    if k < 3
        || (graph.phased_subpaths.is_empty()
            && graph.long_read_chains.is_empty()
            && graph.snv_trans_conflicts.is_empty())
    {
        return;
    }
    let n = problem.n_samples;

    let valid_lr_chains: Vec<&crate::types::LongReadChain> = graph
        .long_read_chains
        .iter()
        .filter(|c| {
            !c.is_internal_priming_suspect
                && c.support >= 1.0
                && !c.introns.is_empty()
                && (graph.strand == Strand::Unstranded
                    || c.strand == Strand::Unstranded
                    || c.strand == graph.strand)
        })
        .collect();

    let max_ws: Vec<f64> = w
        .iter()
        .map(|row| row.iter().copied().fold(0.0f64, f64::max))
        .collect();

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| max_ws[a].total_cmp(&max_ws[b]).then_with(|| a.cmp(&b)));

    let mut drop_mask = vec![false; k];
    let mut dropped_any = false;

    for i in order {
        if drop_mask[i] || paths[i].is_guide_seeded || paths[i].non_contig_edges.len() < 2 {
            continue;
        }
        let pi = &paths[i];
        let mw_i = max_ws[i];

        let mut is_contradicting_chimera = false;
        'node_scan: for &v in pi
            .nodes
            .iter()
            .skip(1)
            .take(pi.nodes.len().saturating_sub(2))
        {
            let left_nc: Vec<usize> = pi
                .non_contig_edges
                .iter()
                .copied()
                .filter(|&eid| graph.edges[eid].to <= v)
                .collect();
            let right_nc: Vec<usize> = pi
                .non_contig_edges
                .iter()
                .copied()
                .filter(|&eid| graph.edges[eid].from >= v)
                .collect();
            if left_nc.is_empty() || right_nc.is_empty() {
                continue;
            }
            if !path_contradicts_spanning_phasing(
                problem,
                graph,
                &valid_lr_chains,
                pi,
                &left_nc,
                &right_nc,
            ) {
                continue;
            }

            // Look for two active surviving parent isoforms (a, b) that cover left_nc and right_nc
            // respectively while taking competing branches across v.
            for a in 0..k {
                if a == i || drop_mask[a] || max_ws[a] <= mw_i {
                    continue;
                }
                let pa = &paths[a];
                if !left_nc.iter().all(|e| pa.non_contig_edges.contains(e)) {
                    continue;
                }
                let a_has_alt_right = pa
                    .non_contig_edges
                    .iter()
                    .any(|&e| graph.edges[e].from >= v && !right_nc.contains(&e));
                if !a_has_alt_right {
                    continue;
                }
                for b in 0..k {
                    if b == i || b == a || drop_mask[b] || max_ws[b] <= mw_i {
                        continue;
                    }
                    let pb = &paths[b];
                    if !right_nc.iter().all(|e| pb.non_contig_edges.contains(e)) {
                        continue;
                    }
                    let b_has_alt_left = pb
                        .non_contig_edges
                        .iter()
                        .any(|&e| graph.edges[e].to <= v && !left_nc.contains(&e));
                    if !b_has_alt_left {
                        continue;
                    }

                    // Strict low-weight noise check protecting 1-of-N tissue-specific isoforms:
                    let parent_peak = max_ws[a].max(max_ws[b]);
                    if mw_i >= 0.10 * parent_peak {
                        continue;
                    }
                    let has_independent_sample = (0..n).any(|s| {
                        let wi = w[i][s];
                        let wp = w[a][s].max(w[b][s]);
                        (wi >= 1.0 && wp < 0.5) || wi >= 0.15 * wp.max(1.0)
                    });
                    if has_independent_sample {
                        continue;
                    }

                    is_contradicting_chimera = true;
                    break 'node_scan;
                }
            }
        }

        if is_contradicting_chimera {
            drop_mask[i] = true;
            dropped_any = true;
        }
    }

    if !dropped_any {
        return;
    }

    let mut next_paths = Vec::with_capacity(k);
    let mut next_w_init = Vec::with_capacity(k);
    let mut next_deltas = Vec::with_capacity(k);
    for i in 0..k {
        if !drop_mask[i] {
            next_paths.push(paths[i].clone());
            next_w_init.push(w[i].clone());
            next_deltas.push(last_deltas[i]);
        }
    }
    if next_paths.is_empty() {
        return;
    }

    let refit_w = solve_irls_nnls_ws(ws, problem, graph, &next_paths, Some(&next_w_init));
    *j_cur = evaluate_objective_parts_indexed(ws, problem, &next_paths, &refit_w).0;
    *paths = next_paths;
    *w = refit_w;
    *last_deltas = next_deltas;
}

fn expand_rank_degenerate_crossovers(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut IrlsWorkspace,
    paths: &mut Vec<FlowPath>,
    w: &mut Vec<Vec<f64>>,
    last_deltas: &mut Vec<f64>,
    j_cur: &mut f64,
) {
    let k = paths.len();
    let (max_k_expand, max_seeds, max_cands) = (256, 48, 64);
    if k < 2 || k >= max_k_expand {
        return;
    }
    let n = problem.n_samples;

    let has_retained_intron = |p: &FlowPath| -> bool {
        p.edges
            .iter()
            .any(|&eid| graph.edges[eid].kind == EdgeKind::RetainedIntron)
    };

    let mut active_multi: Vec<(f64, usize)> = (0..k)
        .filter_map(|idx| {
            if paths[idx].introns.is_empty()
                || paths[idx].nodes.len() < 3
                || has_retained_intron(&paths[idx])
            {
                return None;
            }
            let mw = w[idx].iter().copied().fold(0.0f64, f64::max);
            if mw >= 0.20 {
                Some((mw, idx))
            } else {
                None
            }
        })
        .collect();
    if active_multi.is_empty() {
        return;
    }
    active_multi.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    active_multi.truncate(max_seeds);

    let mut existing_edges: HashSet<Vec<usize>> = paths.iter().map(|p| p.edges.clone()).collect();
    let mut existing_nodes: HashSet<Vec<usize>> = paths.iter().map(|p| p.nodes.clone()).collect();
    let mut existing_introns: HashSet<Vec<(u32, u32)>> = paths
        .iter()
        .filter(|p| !p.introns.is_empty())
        .map(|p| p.introns.clone())
        .collect();

    struct ExpandCand {
        prio: f32,
        min_w_keep: f64,
        bypass_kkt: bool,
        cand: FlowPath,
        seed_w: Vec<f64>,
    }
    let mut cands: Vec<ExpandCand> = Vec::new();
    let mut tmp_nodes: Vec<usize> = Vec::new();
    let active_norms: Vec<f64> = active_multi
        .iter()
        .map(|&(_, idx)| w[idx].iter().map(|&v| v * v).sum::<f64>().sqrt())
        .collect();
    let phasing_idx = CrossoverPhasingIndex::new(graph);

    for (pos_a, &(_, a)) in active_multi.iter().enumerate() {
        let na = active_norms[pos_a];
        let pa_nodes = &paths[a].nodes;
        let pa_min = pa_nodes[1];
        let pa_max = pa_nodes[pa_nodes.len() - 2];
        for (pos_b, &(_, b)) in active_multi.iter().enumerate() {
            if a == b {
                continue;
            }
            let pb_nodes = &paths[b].nodes;
            if pa_max < pb_nodes[1] || pb_nodes[pb_nodes.len() - 2] < pa_min {
                continue;
            }
            let shared_active = (0..n)
                .filter(|&s| w[a][s] >= 0.20 && w[b][s] >= 0.20)
                .count();
            if shared_active == 0 {
                continue;
            }

            let dot: f64 = (0..n).map(|s| w[a][s] * w[b][s]).sum();
            let nb = active_norms[pos_b];
            let cos = dot / (na * nb).max(1e-12);
            let is_rank_degenerate = shared_active <= 1 || cos >= 0.85;

            for idx_a in 1..paths[a].nodes.len() - 1 {
                let v = paths[a].nodes[idx_a];
                for idx_b in 1..paths[b].nodes.len() - 1 {
                    if paths[b].nodes[idx_b] != v {
                        continue;
                    }
                    if paths[a].edges[idx_a] == paths[b].edges[idx_b]
                        && paths[a].edges[idx_a + 1] == paths[b].edges[idx_b + 1]
                    {
                        continue;
                    }

                    tmp_nodes.clear();
                    tmp_nodes.extend_from_slice(&paths[a].nodes[..=idx_a]);
                    tmp_nodes.extend_from_slice(&paths[b].nodes[idx_b + 1..]);
                    if existing_nodes.contains(&tmp_nodes) {
                        continue;
                    }

                    let mut new_edges =
                        Vec::with_capacity(idx_a + 1 + paths[b].edges.len() - (idx_b + 1));
                    new_edges.extend_from_slice(&paths[a].edges[..=idx_a]);
                    new_edges.extend_from_slice(&paths[b].edges[idx_b + 1..]);

                    if existing_edges.contains(&new_edges) {
                        continue;
                    }
                    existing_edges.insert(new_edges.clone());
                    let Some(cand) = problem.build_flow_path(graph, new_edges, false, None) else {
                        continue;
                    };
                    if !cand.introns.is_empty() && existing_introns.contains(&cand.introns) {
                        continue;
                    }
                    let (passes_phasing, has_direct_bridge) =
                        phasing_idx.status(problem, graph, &cand, idx_a);
                    if !passes_phasing || (!is_rank_degenerate && !has_direct_bridge) {
                        continue;
                    }

                    let min_sup = cand.edges[1..cand.edges.len() - 1]
                        .iter()
                        .map(|&eid| graph.edges[eid].cov_per_sample.iter().sum::<f32>())
                        .fold(f32::INFINITY, f32::min);

                    existing_nodes.insert(cand.nodes.clone());
                    if !cand.introns.is_empty() {
                        existing_introns.insert(cand.introns.clone());
                    }

                    let prio = if has_direct_bridge {
                        min_sup * 4.0 + 10.0
                    } else if is_rank_degenerate {
                        min_sup
                    } else {
                        0.5 * min_sup
                    };
                    let min_w_keep = if cand.introns.is_empty() {
                        1.0
                    } else if is_rank_degenerate || has_direct_bridge {
                        0.35
                    } else {
                        0.50
                    };
                    let mut seed_w = vec![0.0f64; n];
                    for s in 0..n {
                        if w[a][s] >= 0.20 && w[b][s] >= 0.20 {
                            seed_w[s] = 0.35 * w[a][s].min(w[b][s]);
                        }
                    }
                    cands.push(ExpandCand {
                        prio,
                        min_w_keep,
                        bypass_kkt: false,
                        cand,
                        seed_w,
                    });
                }
            }
        }
    }

    // Non-destructive same-gene overlapping-fragment stitching:
    // Reconnects high-coverage spliced halves (e.g. TUBA1B, MARS1, CS) that share >=1 identical
    // Splice edge across a weak internal boundary, bypassing the KKT residual filter because the
    // two halves already saturate the edges, and letting batched IRLS redistribute weight cleanly
    // without prematurely deleting any genuine shorter isoform!
    for &(mw_a, a) in active_multi.iter().take(24) {
        if mw_a < 1.0 {
            break;
        }
        let pa = &paths[a];
        let a_first = pa.nodes[0];
        let a_last = *pa.nodes.last().unwrap();
        let p_end_a = match graph.strand {
            Strand::Minus => graph.exons[a_last].p_tss,
            Strand::Plus | Strand::Unstranded => graph.exons[a_last].p_tes,
        };
        for &(mw_b, b) in active_multi.iter().take(24) {
            if a == b || mw_b < 1.0 {
                continue;
            }
            let pb = &paths[b];
            let b_first = pb.nodes[0];
            let b_last = *pb.nodes.last().unwrap();
            if !(a_first < b_first && b_first <= a_last && a_last < b_last) {
                continue;
            }
            let p_start_b = match graph.strand {
                Strand::Minus => graph.exons[b_first].p_tes,
                Strand::Plus | Strand::Unstranded => graph.exons[b_first].p_tss,
            };
            if (p_end_a >= 0.50 && p_start_b >= 0.50) || p_end_a >= 0.65 || p_start_b >= 0.65 {
                continue;
            }
            if mw_a.min(mw_b) < 0.10 * mw_a.max(mw_b) {
                continue;
            }
            if !(0..n).any(|s| w[a][s] >= 0.5 && w[b][s] >= 0.5) {
                continue;
            }
            let Some(pos_b_in_a) = pa.nodes.iter().position(|&nid| nid == b_first) else {
                continue;
            };
            let Some(pos_a_in_b) = pb.nodes.iter().position(|&nid| nid == a_last) else {
                continue;
            };
            let ov_nodes = pa.nodes.len() - pos_b_in_a;
            if ov_nodes != pos_a_in_b + 1 || ov_nodes < 2 {
                continue;
            }
            if pa.nodes[pos_b_in_a..] != pb.nodes[..=pos_a_in_b]
                || pa.edges[(pos_b_in_a + 1)..(pa.edges.len() - 1)] != pb.edges[1..=pos_a_in_b]
            {
                continue;
            }
            let has_shared_splice = pb.edges[1..=pos_a_in_b]
                .iter()
                .any(|&eid| graph.edges[eid].kind == EdgeKind::Splice);
            if !has_shared_splice {
                continue;
            }
            let mut stitched_edges =
                Vec::with_capacity(pa.edges.len() - 1 + pb.edges.len() - (pos_a_in_b + 1));
            stitched_edges.extend_from_slice(&pa.edges[..pa.edges.len() - 1]);
            stitched_edges.extend_from_slice(&pb.edges[(pos_a_in_b + 1)..]);
            if !existing_edges.insert(stitched_edges.clone()) {
                continue;
            }
            let Some(cand) = problem.build_flow_path(graph, stitched_edges, false, None) else {
                continue;
            };
            if existing_nodes.contains(&cand.nodes)
                || (!cand.introns.is_empty() && existing_introns.contains(&cand.introns))
            {
                continue;
            }
            let (passes_phasing, _) = phasing_idx.status(problem, graph, &cand, pa.nodes.len() - 1);
            if !passes_phasing {
                continue;
            }
            existing_nodes.insert(cand.nodes.clone());
            if !cand.introns.is_empty() {
                existing_introns.insert(cand.introns.clone());
            }
            let seed_w: Vec<f64> = (0..n).map(|s| 0.50 * w[a][s].min(w[b][s])).collect();
            cands.push(ExpandCand {
                prio: (mw_a.min(mw_b) as f32) * 2.0 + 15.0,
                min_w_keep: 0.35,
                bypass_kkt: true,
                cand,
                seed_w,
            });
        }
    }

    // Single-bubble 1-hop & 2-hop splice-substitution repair: recover spliced alternatives
    // (alt-5'SS/3'SS, NAGNAG, cassette skip/insertion) on top dominant full-length backbones.
    let mut splice_lookup: HashMap<(usize, usize), (usize, f32)> = HashMap::new();
    let mut out_splices: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); graph.exons.len()];
    let mut out_sc: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); graph.exons.len()];
    for e in &graph.edges {
        if e.from >= graph.exons.len() || e.to >= graph.exons.len() || e.from >= e.to {
            continue;
        }
        let cov: f32 = e.cov_per_sample.iter().sum();
        if e.kind == EdgeKind::Splice && cov >= 2.0 {
            splice_lookup
                .entry((e.from, e.to))
                .and_modify(|cur| {
                    if cov > cur.1 {
                        *cur = (e.id, cov);
                    }
                })
                .or_insert((e.id, cov));
            out_splices[e.from].push((e.to, e.id, cov));
            out_sc[e.from].push((e.to, e.id, cov));
        } else if e.kind == EdgeKind::Contiguous && cov >= 2.0 {
            out_sc[e.from].push((e.to, e.id, cov));
        }
    }
    if !splice_lookup.is_empty() {
        let mut used_splice_edges: HashSet<usize> = HashSet::new();
        let mut max_len_for_splice = vec![0usize; graph.edges.len()];
        for p in paths.iter() {
            let plen = p.nodes.len();
            for &eid in &p.edges {
                if graph.edges[eid].kind == EdgeKind::Splice {
                    used_splice_edges.insert(eid);
                    if plen > max_len_for_splice[eid] {
                        max_len_for_splice[eid] = plen;
                    }
                }
            }
        }
        for &(mw, a) in active_multi.iter().take(12) {
            if mw < 1.0 {
                break;
            }
            let p = &paths[a];
            let m_nodes = p.nodes.len();
            for i in 0..m_nodes {
                let u = p.nodes[i];
                for j in (i + 1)..m_nodes {
                    let v = p.nodes[j];
                    if j == i + 1 && graph.edges[p.edges[j]].kind == EdgeKind::Splice {
                        continue;
                    }
                    if let Some(&(eid_s, cov_s)) = splice_lookup.get(&(u, v)) {
                        let mut new_edges = Vec::with_capacity(p.edges.len());
                        new_edges.extend_from_slice(&p.edges[..=i]);
                        new_edges.push(eid_s);
                        new_edges.extend_from_slice(&p.edges[j + 1..]);
                        if !existing_edges.insert(new_edges.clone()) {
                            continue;
                        }
                        let Some(cand) = problem.build_flow_path(graph, new_edges, false, None)
                        else {
                            continue;
                        };
                        if !existing_nodes.contains(&cand.nodes)
                            && (cand.introns.is_empty()
                                || !existing_introns.contains(&cand.introns))
                        {
                            let (passes_phasing, _) =
                                phasing_idx.status(problem, graph, &cand, i + 1);
                            if !passes_phasing {
                                continue;
                            }
                            existing_nodes.insert(cand.nodes.clone());
                            if !cand.introns.is_empty() {
                                existing_introns.insert(cand.introns.clone());
                            }
                            let stub_only = max_len_for_splice[eid_s] * 2 < m_nodes
                                && m_nodes >= 4
                                && cov_s >= 4.0;
                            let seed_w: Vec<f64> = w[a].iter().map(|&v| 0.35 * v).collect();
                            let min_w_keep = if cand.introns.is_empty() { 1.0 } else { 0.35 };
                            let prio = if !used_splice_edges.contains(&eid_s) {
                                cov_s * 4.0 + 25.0
                            } else if stub_only {
                                cov_s * 2.0 + 10.0
                            } else {
                                cov_s
                            };
                            cands.push(ExpandCand {
                                prio,
                                min_w_keep,
                                bypass_kkt: stub_only,
                                cand,
                                seed_w,
                            });
                        }
                    }
                    // 2-hop cassette-exon / alt-SS local bubble substitution (u -> w -> v) on top-8 backbones
                    if j <= i + 3 && i < m_nodes.saturating_sub(1) && mw >= 2.0 {
                        for &(w_node, e1, c1) in &out_splices[u] {
                            if w_node <= u || w_node >= v || p.nodes[i..=j].contains(&w_node) {
                                continue;
                            }
                            for &(to_v, e2, c2) in &out_sc[w_node] {
                                if to_v != v {
                                    continue;
                                }
                                let min_c = c1.min(c2);
                                if min_c < 3.0 {
                                    continue;
                                }
                                let stub_only = (max_len_for_splice[e1] * 2 < m_nodes
                                    || (graph.edges[e2].kind == EdgeKind::Splice
                                        && max_len_for_splice[e2] * 2 < m_nodes))
                                    && m_nodes >= 4;
                                if !stub_only && used_splice_edges.contains(&e1) {
                                    continue;
                                }
                                let mut new_edges = Vec::with_capacity(p.edges.len() + 2);
                                new_edges.extend_from_slice(&p.edges[..=i]);
                                new_edges.push(e1);
                                new_edges.push(e2);
                                new_edges.extend_from_slice(&p.edges[j + 1..]);
                                if !existing_edges.insert(new_edges.clone()) {
                                    continue;
                                }
                                let Some(cand) =
                                    problem.build_flow_path(graph, new_edges, false, None)
                                else {
                                    continue;
                                };
                                if existing_nodes.contains(&cand.nodes)
                                    || (!cand.introns.is_empty()
                                        && existing_introns.contains(&cand.introns))
                                {
                                    continue;
                                }
                                let (passes_phasing, _) =
                                    phasing_idx.status(problem, graph, &cand, i + 1);
                                if !passes_phasing {
                                    continue;
                                }
                                existing_nodes.insert(cand.nodes.clone());
                                if !cand.introns.is_empty() {
                                    existing_introns.insert(cand.introns.clone());
                                }
                                let seed_w: Vec<f64> = w[a].iter().map(|&v| 0.30 * v).collect();
                                cands.push(ExpandCand {
                                    prio: min_c * 2.0 + 10.0,
                                    min_w_keep: 0.35,
                                    bypass_kkt: stub_only,
                                    cand,
                                    seed_w,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    if cands.is_empty() {
        return;
    }

    cands.sort_by(|x, y| {
        y.prio
            .partial_cmp(&x.prio)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.cand.edges.cmp(&y.cand.edges))
    });
    cands.truncate(max_cands * 2);

    crate::flow::irls::prepare_base_mu_ws(ws, problem, graph, paths, w);
    let mut bypass_kept = 0usize;
    cands.retain(|ec| {
        if ec.bypass_kkt && bypass_kept < 16 {
            bypass_kept += 1;
            true
        } else {
            crate::flow::irls::cand_has_positive_kkt_ws(ws, problem, graph, &ec.cand)
        }
    });
    if cands.is_empty() {
        return;
    }
    cands.truncate(max_cands);

    let old_w = w.clone();
    let mut all_paths = paths.clone();
    let mut w_init = w.clone();
    for ec in &cands {
        all_paths.push(ec.cand.clone());
        w_init.push(ec.seed_w.clone());
    }

    let all_k = all_paths.len();
    ws.index_paths(problem, graph, &all_paths);
    let all_comps = crate::flow::irls::compute_path_components_ws(ws, all_k, problem.num_rows);
    let mut dirty_c = vec![false; all_k];
    for &c in &all_comps[k..all_k] {
        if c < dirty_c.len() {
            dirty_c[c] = true;
        }
    }
    let sub_indices: Vec<usize> = (0..all_k)
        .filter(|&i| all_comps[i] < dirty_c.len() && dirty_c[all_comps[i]])
        .collect();

    let mut w_refit = w_init;
    if sub_indices.len() == all_k {
        ws.cand_w_flat.resize(n * all_k, 0.0);
        for (i, row) in w_refit.iter().enumerate().take(all_k) {
            for (s, &val) in row.iter().enumerate().take(n) {
                ws.cand_w_flat[s * all_k + i] = val.max(0.0);
            }
        }
        crate::flow::irls::solve_irls_nnls_indexed_iters_flat_ws(ws, problem, all_k, all_k, 3);
        for s in 0..n {
            let src = &ws.cand_w_flat[s * all_k..(s + 1) * all_k];
            for i in 0..all_k {
                w_refit[i][s] = src[i];
            }
        }
    } else if !sub_indices.is_empty() {
        let sub_paths: Vec<FlowPath> = sub_indices.iter().map(|&i| all_paths[i].clone()).collect();
        let sub_k = sub_paths.len();
        ws.index_paths(problem, graph, &sub_paths);
        ws.cand_w_flat.resize(n * sub_k, 0.0);
        for (pos, &gi) in sub_indices.iter().enumerate() {
            let row = &w_refit[gi];
            for (s, &val) in row.iter().enumerate().take(n) {
                ws.cand_w_flat[s * sub_k + pos] = val.max(0.0);
            }
        }
        crate::flow::irls::solve_irls_nnls_indexed_iters_flat_ws(ws, problem, sub_k, sub_k, 3);
        for s in 0..n {
            let src = &ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            for (pos, &gi) in sub_indices.iter().enumerate() {
                w_refit[gi][s] = src[pos];
            }
        }
    }

    let mut added_any = false;
    let mut max_dropped_w = 0.0f64;
    let mut kept_w_init = w_refit[..k].to_vec();
    let mut kept_sub_indices: Vec<usize> = sub_indices.iter().copied().filter(|&i| i < k).collect();
    for (j, ec) in cands.into_iter().enumerate() {
        let row = &w_refit[k + j];
        let max_w = row.iter().copied().fold(0.0f64, f64::max);
        if max_w >= ec.min_w_keep {
            kept_sub_indices.push(paths.len());
            paths.push(ec.cand);
            kept_w_init.push(row.clone());
            added_any = true;
        } else {
            max_dropped_w = max_dropped_w.max(max_w);
        }
    }

    if !added_any {
        return;
    }

    if max_dropped_w < 1e-3 {
        *w = kept_w_init;
        *j_cur = crate::flow::irls::evaluate_objective_parts_ws(ws, problem, graph, paths, w).0;
    } else if kept_sub_indices.len() == paths.len() {
        let pk = paths.len();
        ws.index_paths(problem, graph, paths);
        ws.cand_w_flat.resize(n * pk, 0.0);
        for (i, row) in kept_w_init.iter().enumerate().take(pk) {
            for (s, &val) in row.iter().enumerate().take(n) {
                ws.cand_w_flat[s * pk + i] = val.max(0.0);
            }
        }
        crate::flow::irls::solve_irls_nnls_indexed_iters_flat_ws(ws, problem, pk, pk, 3);
        for s in 0..n {
            let src = &ws.cand_w_flat[s * pk..(s + 1) * pk];
            for i in 0..pk {
                kept_w_init[i][s] = src[i];
            }
        }
        *w = kept_w_init;
        *j_cur = evaluate_objective_parts_indexed(ws, problem, paths, w).0;
    } else {
        let sub_paths: Vec<FlowPath> = kept_sub_indices.iter().map(|&i| paths[i].clone()).collect();
        let sub_k = sub_paths.len();
        ws.index_paths(problem, graph, &sub_paths);
        ws.cand_w_flat.resize(n * sub_k, 0.0);
        for (pos, &gi) in kept_sub_indices.iter().enumerate() {
            let row = &kept_w_init[gi];
            for (s, &val) in row.iter().enumerate().take(n) {
                ws.cand_w_flat[s * sub_k + pos] = val.max(0.0);
            }
        }
        crate::flow::irls::solve_irls_nnls_indexed_iters_flat_ws(ws, problem, sub_k, sub_k, 3);
        for s in 0..n {
            let src = &ws.cand_w_flat[s * sub_k..(s + 1) * sub_k];
            for (pos, &gi) in kept_sub_indices.iter().enumerate() {
                kept_w_init[gi][s] = src[pos];
            }
        }
        *w = kept_w_init;
        *j_cur = crate::flow::irls::evaluate_objective_parts_ws(ws, problem, graph, paths, w).0;
    }
    let sample_nb_cur = ws.sample_nb.clone();
    let new_k = paths.len();
    last_deltas.resize(new_k, 0.0);
    let new_comps = crate::flow::irls::compute_path_components_ws(ws, new_k, problem.num_rows);
    let mut dirty_comps = vec![false; new_k];
    for i in k..new_k {
        if new_comps[i] < dirty_comps.len() {
            dirty_comps[new_comps[i]] = true;
        }
    }
    let mut row_dirty = vec![false; problem.num_rows];
    for (i, wi) in w.iter().enumerate().take(new_k).skip(k) {
        if wi.iter().any(|&v| v > 1e-4) {
            for &r in ws.path_row_slice(i) {
                row_dirty[r] = true;
            }
        }
    }
    for i in 0..k {
        if (0..n).any(|s| (w[i][s] - old_w[i][s]).abs() > 1e-3) {
            for &r in ws.path_row_slice(i) {
                row_dirty[r] = true;
            }
        }
    }
    let mut need_loo = Vec::new();
    for i in 0..new_k {
        if !w[i].iter().any(|&v| v > 1e-4) {
            last_deltas[i] = paths[i].pen_end + 0.35 * paths[i].struct_mdl;
            continue;
        }
        if i < k {
            if new_comps[i] < dirty_comps.len() && !dirty_comps[new_comps[i]] {
                continue;
            }
            if !ws.path_row_slice(i).iter().any(|&r| row_dirty[r]) {
                continue;
            }
            let max_old_w = old_w[i].iter().copied().fold(0.0f64, f64::max);
            let max_dw = (0..n)
                .map(|s| (w[i][s] - old_w[i][s]).abs())
                .fold(0.0f64, f64::max);
            if last_deltas[i] < -15.0 && max_dw <= 0.05 * max_old_w.max(1.0) {
                continue;
            }
        }
        need_loo.push(i);
    }
    if !need_loo.is_empty() {
        let loo_cache_ready = prepare_loo_base_ws(ws, problem, paths, w, &new_comps);
        for i in need_loo {
            let j_minus_i = crate::flow::irls::evaluate_loo_masked_comp_cached_iters_ws(
                ws,
                problem,
                graph,
                paths,
                w,
                i,
                &sample_nb_cur,
                &new_comps,
                loo_cache_ready,
                2,
            );
            last_deltas[i] = *j_cur - j_minus_i;
        }
    }
}

/// Computes connected-component ID for each path based on shared likelihood rows.
fn compute_path_components(ws: &IrlsWorkspace, k: usize, num_rows: usize) -> Vec<usize> {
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
            for &r in ws.path_row_slice(p) {
                if row_seen[r] {
                    continue;
                }
                row_seen[r] = true;
                for &q in ws.row_path_slice(r) {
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

/// Performs backward leave-one-out MDL pruning, dropping any non-essential path whose
/// removal does not worsen `\mathcal{J}` (`J(P \ {k}) <= J(P)`), and computes
/// `delta_mdl_on_removal = J(P) - J(P \ {k})` (`< 0` when keeping `k` reduces `J`).
pub fn prune_and_collapse(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    paths: Vec<FlowPath>,
    w: Vec<Vec<f64>>,
    calib: &CohortCalibration,
) -> Vec<CandidateTranscript> {
    let mut ws = IrlsWorkspace::new();
    prune_and_collapse_ws(problem, graph, &mut ws, paths, w, calib)
}

/// Workspace-reusing version of `prune_and_collapse` with connected-component delta caching.
pub fn prune_and_collapse_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut IrlsWorkspace,
    paths: Vec<FlowPath>,
    w: Vec<Vec<f64>>,
    calib: &CohortCalibration,
) -> Vec<CandidateTranscript> {
    prune_and_collapse_with_certs_ws(problem, graph, ws, paths, w, calib, false)
}

/// Workspace-reusing `prune_and_collapse` that also computes deterministic `IdentifiabilityCert`
/// certificates (with `solver_exact`) and propagates `long_read_support` onto candidates.
pub fn prune_and_collapse_with_certs_ws(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut IrlsWorkspace,
    mut paths: Vec<FlowPath>,
    mut w: Vec<Vec<f64>>,
    calib: &CohortCalibration,
    solver_exact: bool,
) -> Vec<CandidateTranscript> {
    if paths.is_empty() {
        return Vec::new();
    }

    // 1. Immediately drop strictly zero / ultra-negligible paths (< 0.05 on large loci)
    let min_keep_w = if paths.len() > 24 { 0.05 } else { 1e-4 };
    let mut keep_idx = Vec::with_capacity(paths.len());
    for (i, row) in w.iter().enumerate() {
        if row.iter().any(|&v| v > min_keep_w)
            || paths[i].is_guide_seeded && row.iter().any(|&v| v > 1e-4)
            || pure_lr_guide_needs_rescue(graph, &paths, &w, i).is_some()
        {
            keep_idx.push(i);
        }
    }
    if keep_idx.is_empty() {
        return Vec::new();
    }
    let mut j_cur = if keep_idx.len() < paths.len() {
        paths = keep_idx.iter().map(|&i| paths[i].clone()).collect();
        let w_sub: Vec<Vec<f64>> = keep_idx.iter().map(|&i| w[i].clone()).collect();
        w = solve_irls_nnls_ws(ws, problem, graph, &paths, Some(&w_sub));
        evaluate_objective_parts_indexed(ws, problem, &paths, &w).0
    } else {
        evaluate_objective_parts_ws(ws, problem, graph, &paths, &w).0
    };
    let mut sample_nb_cur = ws.sample_nb.clone();
    let mut last_deltas = vec![0.0f64; paths.len()];
    let mut valid_delta = vec![false; paths.len()];
    let mut has_prior_delta = vec![false; paths.len()];
    let last_comps: Vec<usize>;

    let mut has_non_src_in = vec![false; graph.exons.len()];
    let mut has_non_snk_out = vec![false; graph.exons.len()];
    for e in &graph.edges {
        if matches!(
            e.kind,
            EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
        ) {
            if e.to < has_non_src_in.len() {
                has_non_src_in[e.to] = true;
            }
            if e.from < has_non_snk_out.len() {
                has_non_snk_out[e.from] = true;
            }
        }
    }

    let mut loo_cache_ready;
    let t_loo = crate::flow::flow_prof_now();
    loop {
        if paths.is_empty() {
            return Vec::new();
        }
        let k = paths.len();
        let mut worst_idx: Option<usize> = None;
        let mut worst_excess = f64::NEG_INFINITY;
        last_deltas.resize(k, 0.0);
        valid_delta.resize(k, false);
        has_prior_delta.resize(k, false);

        ws.index_paths(problem, graph, &paths);
        let comps = compute_path_components(ws, k, problem.num_rows);
        let mut loo_cache_built = false;
        loo_cache_ready = false;

        let mut splice_cover_count = vec![0usize; graph.edges.len()];
        let mut node_cover_count = vec![0usize; graph.exons.len()];
        for p in &paths {
            for &eid in &p.edges {
                if graph.edges[eid].kind == EdgeKind::Splice {
                    splice_cover_count[eid] += 1;
                }
            }
            for &nid in &p.nodes {
                if nid < node_cover_count.len() {
                    node_cover_count[nid] += 1;
                }
            }
        }

        let num_exons = graph.exons.len();
        let active_non_guide: Vec<bool> = (0..k)
            .map(|j| {
                !paths[j].is_guide_seeded
                    && !paths[j].nodes.is_empty()
                    && w[j].iter().any(|&v| v > 1e-4)
            })
            .collect();
        let mut by_first_node: Vec<Vec<usize>> = vec![Vec::new(); num_exons];
        let mut by_last_node: Vec<Vec<usize>> = vec![Vec::new(); num_exons];
        for j in 0..k {
            if active_non_guide[j] {
                let f = paths[j].nodes[0];
                let l = *paths[j].nodes.last().unwrap();
                if f < num_exons {
                    by_first_node[f].push(j);
                }
                if l < num_exons {
                    by_last_node[l].push(j);
                }
            }
        }

        let mut zero_drop: Vec<usize> = Vec::new();
        let mut deferred_loo: Vec<usize> = Vec::new();

        let shallow_alpha = calib.low_depth_alpha() as f64;
        let unique_splice_min_w = 0.25 * (1.0 - 0.8 * shallow_alpha);
        for i in 0..k {
            let protect_guide = is_protected_guide(&paths, &w, i, graph);
            let max_w = w[i].iter().copied().fold(0.0f64, f64::max);
            let protect_unique_splice = !protect_guide
                && max_w >= unique_splice_min_w
                && paths[i].edges.iter().any(|&eid| {
                    graph.edges[eid].kind == EdgeKind::Splice
                        && splice_cover_count[eid] == 1
                        && graph.edges[eid].cov_per_sample.iter().sum::<f32>() >= 1.0
                });
            let has_retained = paths[i]
                .edges
                .iter()
                .any(|&eid| graph.edges[eid].kind == EdgeKind::RetainedIntron);
            let protect_unique_terminal = !protect_guide
                && !protect_unique_splice
                && !has_retained
                && max_w >= 1.50
                && paths[i].introns.len() >= 2
                && ({
                    let fv = paths[i].nodes.first().copied().unwrap_or(usize::MAX);
                    let lv = paths[i].nodes.last().copied().unwrap_or(usize::MAX);
                    let f_ok = fv < graph.exons.len()
                        && !has_non_src_in[fv]
                        && node_cover_count[fv] == 1
                        && graph.exons[fv].cov_per_sample.iter().sum::<f32>() >= 4.0;
                    let l_ok = lv < graph.exons.len()
                        && !has_non_snk_out[lv]
                        && node_cover_count[lv] == 1
                        && graph.exons[lv].cov_per_sample.iter().sum::<f32>() >= 4.0;
                    f_ok || l_ok
                });
            let protect_weak_split = !protect_guide
                && !protect_unique_splice
                && !protect_unique_terminal
                && max_w >= 0.25
                && !paths[i].introns.is_empty()
                && paths[i].nodes.len() >= 3
                && (0..(paths[i].nodes.len() - 1)).any(|pos_l| {
                    let u = paths[i].nodes[pos_l];
                    if u >= num_exons || by_last_node[u].is_empty() {
                        return false;
                    }
                    let mut r_nodes = [usize::MAX, usize::MAX];
                    if pos_l > 0 {
                        r_nodes[0] = u;
                    }
                    if pos_l + 1 < paths[i].nodes.len()
                        && paths[i]
                            .edges
                            .get(pos_l + 1)
                            .copied()
                            .is_some_and(|eid| graph.edges[eid].kind == EdgeKind::Contiguous)
                    {
                        r_nodes[1] = paths[i].nodes[pos_l + 1];
                    }
                    by_last_node[u].iter().any(|&l| {
                        l != i
                            && r_nodes.iter().any(|&wn| {
                                wn < num_exons
                                    && by_first_node[wn].iter().any(|&r| {
                                        r != i
                                            && r != l
                                            && path_pair_splits_weak_internal(
                                                graph, &paths[i], &paths[l], &paths[r],
                                            )
                                    })
                            })
                    })
                });
            if protect_guide
                || protect_unique_splice
                || protect_unique_terminal
                || protect_weak_split
            {
                continue;
            }

            if !valid_delta[i] && w[i].iter().all(|&v| v <= 0.0) {
                let d = paths[i].pen_end + 0.35 * paths[i].struct_mdl;
                last_deltas[i] = d;
                valid_delta[i] = true;
                has_prior_delta[i] = true;
                zero_drop.push(i);
                continue;
            }

            if !zero_drop.is_empty() {
                continue;
            }

            if !valid_delta[i] && has_prior_delta[i] && last_deltas[i] < -5.0 {
                deferred_loo.push(i);
                continue;
            }

            let delta = if valid_delta[i] {
                last_deltas[i]
            } else {
                if crate::flow::flow_prof_enabled() {
                    crate::flow::FLOW_SOLVE_PROFILE
                        .n_prune_loo_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
                if !loo_cache_built {
                    loo_cache_ready = prepare_loo_base_ws(ws, problem, &paths, &w, &comps);
                    loo_cache_built = true;
                }
                let j_minus_i = evaluate_loo_masked_comp_cached_ws(
                    ws,
                    problem,
                    graph,
                    &paths,
                    &w,
                    i,
                    &sample_nb_cur,
                    &comps,
                    loo_cache_ready,
                );
                let d = j_cur - j_minus_i;
                last_deltas[i] = d;
                valid_delta[i] = true;
                has_prior_delta[i] = true;
                d
            };

            if delta > worst_excess {
                worst_excess = delta;
                worst_idx = Some(i);
            }
        }

        if !zero_drop.is_empty() {
            let mut drop_pen = 0.0f64;
            for &zi in zero_drop.iter().rev() {
                drop_pen += paths[zi].pen_end + 0.35 * paths[zi].struct_mdl;
                paths.remove(zi);
                w.remove(zi);
                last_deltas.remove(zi);
                valid_delta.remove(zi);
                has_prior_delta.remove(zi);
            }
            if paths.is_empty() {
                return Vec::new();
            }
            j_cur -= drop_pen;
            continue;
        }

        if worst_excess < 0.0 && !deferred_loo.is_empty() {
            for &i in &deferred_loo {
                if crate::flow::flow_prof_enabled() {
                    crate::flow::FLOW_SOLVE_PROFILE
                        .n_prune_loo_calls
                        .fetch_add(1, Ordering::Relaxed);
                }
                if !loo_cache_built {
                    loo_cache_ready = prepare_loo_base_ws(ws, problem, &paths, &w, &comps);
                    loo_cache_built = true;
                }
                let j_minus_i = evaluate_loo_masked_comp_cached_ws(
                    ws,
                    problem,
                    graph,
                    &paths,
                    &w,
                    i,
                    &sample_nb_cur,
                    &comps,
                    loo_cache_ready,
                );
                let d = j_cur - j_minus_i;
                last_deltas[i] = d;
                valid_delta[i] = true;
                has_prior_delta[i] = true;
                if d > worst_excess {
                    worst_excess = d;
                    worst_idx = Some(i);
                }
            }
        }

        if worst_excess >= 0.0 {
            if let Some(rm) = worst_idx {
                let rm_comp = comps[rm];
                paths.remove(rm);
                w.remove(rm);
                last_deltas.remove(rm);
                valid_delta.remove(rm);
                has_prior_delta.remove(rm);
                if paths.is_empty() {
                    return Vec::new();
                }
                let sub_indices: Vec<usize> = (0..k)
                    .filter(|&j| j != rm && comps[j] == rm_comp)
                    .map(|j| if j > rm { j - 1 } else { j })
                    .collect();
                if sub_indices.len() == paths.len() || sub_indices.is_empty() {
                    w = solve_irls_nnls_ws(ws, problem, graph, &paths, Some(&w));
                    j_cur = evaluate_objective_parts_indexed(ws, problem, &paths, &w).0;
                } else {
                    let sub_paths: Vec<FlowPath> =
                        sub_indices.iter().map(|&idx| paths[idx].clone()).collect();
                    let sub_w_init: Vec<Vec<f64>> =
                        sub_indices.iter().map(|&idx| w[idx].clone()).collect();
                    let sub_w =
                        solve_irls_nnls_ws(ws, problem, graph, &sub_paths, Some(&sub_w_init));
                    for (pos, &idx) in sub_indices.iter().enumerate() {
                        w[idx] = sub_w[pos].clone();
                    }
                    j_cur = evaluate_objective_parts_ws(ws, problem, graph, &paths, &w).0;
                }
                sample_nb_cur = ws.sample_nb.clone();
                for (idx, vd) in valid_delta.iter_mut().enumerate().take(paths.len()) {
                    let orig = if idx >= rm { idx + 1 } else { idx };
                    if comps[orig] == rm_comp {
                        *vd = false;
                    }
                }
                continue;
            }
        }
        last_comps = comps;
        break;
    }
    if let Some(t) = t_loo {
        crate::flow::FLOW_SOLVE_PROFILE
            .prune_loo_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    // Compute exact delta_mdl_on_removal for any protected paths skipped during the removal loop
    let t_prot = crate::flow::flow_prof_now();
    let mut prot_cache_checked = false;
    for i in 0..paths.len() {
        if !valid_delta[i] {
            if crate::flow::flow_prof_enabled() {
                crate::flow::FLOW_SOLVE_PROFILE
                    .n_prune_prot_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            if !prot_cache_checked {
                if !loo_cache_ready {
                    loo_cache_ready = prepare_loo_base_ws(ws, problem, &paths, &w, &last_comps);
                }
                prot_cache_checked = true;
            }
            let j_minus_i = evaluate_loo_masked_comp_cached_ws(
                ws,
                problem,
                graph,
                &paths,
                &w,
                i,
                &sample_nb_cur,
                &last_comps,
                loo_cache_ready,
            );
            last_deltas[i] = j_cur - j_minus_i;
            valid_delta[i] = true;
        }
    }
    if let Some(t) = t_prot {
        crate::flow::FLOW_SOLVE_PROFILE
            .prune_prot_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    // 2a. Prune low-weight phasing-contradicting crossover chimeras (e.g. cov=0.20 noise crossover
    // whose splice edges are already 100% covered by two strongly phased parent isoforms)
    let t_chim = crate::flow::flow_prof_now();
    prune_phasing_contradicting_chimeras(
        problem,
        graph,
        ws,
        &mut paths,
        &mut w,
        &mut last_deltas,
        &mut j_cur,
    );
    if let Some(t) = t_chim {
        crate::flow::FLOW_SOLVE_PROFILE
            .prune_chimera_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    // 2b. Bounded single-crossover rank-degeneracy expansion + non-destructive fragment stitching
    //     + 1-hop/2-hop local alternative-splicing bubble substitution
    let t_exp = crate::flow::flow_prof_now();
    expand_rank_degenerate_crossovers(
        problem,
        graph,
        ws,
        &mut paths,
        &mut w,
        &mut last_deltas,
        &mut j_cur,
    );
    if let Some(t) = t_exp {
        crate::flow::FLOW_SOLVE_PROFILE
            .prune_expand_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    // Drop any path whose weights collapsed to 0 after pruning
    let mut active_paths: Vec<FlowPath> = Vec::with_capacity(paths.len());
    let mut active_w: Vec<Vec<f64>> = Vec::with_capacity(paths.len());
    let mut active_deltas: Vec<f64> = Vec::with_capacity(paths.len());
    let mut active_exons: Vec<Vec<(u32, u32)>> = Vec::with_capacity(paths.len());
    let mut active_rescued_added: Vec<f64> = Vec::with_capacity(paths.len());

    // Precompute pure-LR expressed-guide rescue targets before consuming `paths`.
    // Note: NNLS can leave a tiny numerical residual (`1e-4 < w < 0.05`) on a verified FSM guide
    // when a longer sibling steals its flow; rescue whenever `max_s w < 0.05` so expressed guides
    // with direct `g_lrs >= 1.0` never drop below the scorer's expression floor.
    let guide_rescue_lrs: Vec<Option<f32>> = (0..paths.len())
        .map(|i| {
            if graph.is_pure_long_read && !w[i].iter().any(|&v| v >= 0.05) {
                pure_lr_guide_needs_rescue(graph, &paths, &w, i)
            } else {
                None
            }
        })
        .collect();

    let mut any_guide_rescued = false;
    for (i, path) in paths.into_iter().enumerate() {
        let mut weights = w[i].clone();
        let mut rescued_added = 0.0f64;
        if let Some(g_lrs) = guide_rescue_lrs[i] {
            if !weights.is_empty() {
                let before_sum: f64 = weights.iter().sum();
                let per_s = (g_lrs as f64) / (weights.len() as f64);
                for v in &mut weights {
                    if *v < per_s {
                        *v = per_s;
                    }
                }
                let after_sum: f64 = weights.iter().sum();
                rescued_added = (after_sum - before_sum).max(0.0);
                any_guide_rescued = true;
            } else {
                continue;
            }
        } else if !weights.iter().any(|&v| v > 1e-4) {
            continue;
        }
        let exons = extract_exons(graph, &path);
        if exons.is_empty() {
            continue;
        }
        active_paths.push(path);
        active_w.push(weights);
        active_deltas.push(last_deltas[i]);
        active_exons.push(exons);
        active_rescued_added.push(rescued_added);
    }

    // Mass-conserving rebalance for pure-LR rescued multi-UTR siblings: when rescuing an expressed
    // guide pushes total same-IC weight above total IC long-read support, subtract the rescued
    // excess proportionally from over-allocated un-rescued siblings sharing the same intron chain.
    if graph.is_pure_long_read && any_guide_rescued {
        let mut ic_active_groups: BTreeMap<Vec<(u32, u32)>, Vec<usize>> = BTreeMap::new();
        for (ai, p) in active_paths.iter().enumerate() {
            if !p.introns.is_empty() {
                ic_active_groups
                    .entry(p.introns.clone())
                    .or_default()
                    .push(ai);
            }
        }
        for (ic_introns, idxs) in ic_active_groups {
            if idxs.len() < 2 {
                continue;
            }
            let rescued_added_total: f64 = idxs.iter().map(|&ai| active_rescued_added[ai]).sum();
            if rescued_added_total <= 1e-6 {
                continue;
            }
            let total_ic_lrs: f64 = graph
                .long_read_chains
                .iter()
                .filter(|c| {
                    !c.is_internal_priming_suspect
                        && c.support > 0.0
                        && (graph.strand == Strand::Unstranded
                            || c.strand == Strand::Unstranded
                            || c.strand == graph.strand)
                        && c.introns.as_slice() == ic_introns.as_slice()
                })
                .map(|c| c.support as f64)
                .sum();
            if total_ic_lrs <= 0.0 {
                continue;
            }
            let sum_w_total: f64 = idxs.iter().map(|&ai| active_w[ai].iter().sum::<f64>()).sum();
            let excess = sum_w_total - total_ic_lrs;
            if excess <= 1e-6 {
                continue;
            }
            let mut over_alloc: Vec<(usize, f64, f64)> = Vec::new();
            let mut sum_over = 0.0f64;
            for &ai in &idxs {
                if active_rescued_added[ai] > 0.0 {
                    continue;
                }
                let w_ai: f64 = active_w[ai].iter().sum();
                let target_ai: f64 = if active_paths[ai].is_guide_seeded {
                    pure_lr_path_lrs(graph, &active_paths[ai]) as f64
                } else {
                    0.0
                };
                let over = (w_ai - target_ai).max(0.0);
                if over > 1e-9 && w_ai > 1e-9 {
                    over_alloc.push((ai, w_ai, over));
                    sum_over += over;
                }
            }
            if sum_over > 1e-9 {
                let to_rebalance = excess.min(rescued_added_total).min(sum_over);
                for (ai, w_ai, over) in over_alloc {
                    let take = to_rebalance * (over / sum_over);
                    let scale = ((w_ai - take) / w_ai).clamp(0.0, 1.0);
                    for v in &mut active_w[ai] {
                        *v *= scale;
                    }
                }
            }
        }
    }

    if active_paths.is_empty() {
        return Vec::new();
    }

    // 2c. Compute deterministic bubble safety & covariation identifiability certificates
    let t_cert = crate::flow::flow_prof_now();
    let certs =
        compute_identifiability_certs(problem, graph, ws, &active_paths, &active_w, solver_exact);
    if let Some(t) = t_cert {
        crate::flow::FLOW_SOLVE_PROFILE
            .prune_cert_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let t_col = crate::flow::flow_prof_now();

    let mut surviving: Vec<SurvivingPath> = Vec::with_capacity(active_paths.len());
    for (i, path) in active_paths.into_iter().enumerate() {
        let (p_tss, p_tes) = path_boundary_probs(graph, &path);
        surviving.push(SurvivingPath {
            path,
            weights: active_w[i].clone(),
            delta_mdl_on_removal: active_deltas[i],
            exons: active_exons[i].clone(),
            p_tss,
            p_tes,
            identifiability: certs[i].clone(),
        });
    }

    // 3. Separate multi-exon vs single-exon surviving paths
    let mut multi_groups: BTreeMap<Vec<(u32, u32)>, Vec<SurvivingPath>> = BTreeMap::new();
    let mut single_exon_paths: Vec<SurvivingPath> = Vec::new();

    for sp in surviving {
        if sp.path.introns.is_empty() {
            single_exon_paths.push(sp);
        } else {
            multi_groups
                .entry(sp.path.introns.clone())
                .or_default()
                .push(sp);
        }
    }

    let mut candidates: Vec<CandidateTranscript> = Vec::new();

    // 4. Same-intron-chain collapsing & -G precedence for multi-exon paths
    for (introns, group) in multi_groups {
        collapse_multi_exon_group(graph, calib, introns, group, &mut candidates);
    }

    // 5. Single-exon -G guide preservation & overlapping de-novo collapsing
    collapse_single_exon_paths(graph, calib, single_exon_paths, &mut candidates);

    // 6. Deterministic sort
    candidates.sort_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.introns.cmp(&b.introns))
            .then_with(|| a.exons.cmp(&b.exons))
            .then_with(|| a.reference_id.cmp(&b.reference_id))
    });
    if let Some(t) = t_col {
        crate::flow::FLOW_SOLVE_PROFILE
            .prune_collapse_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    candidates
}

fn extract_exons(graph: &SpliceGraph, path: &FlowPath) -> Vec<(u32, u32)> {
    if let Some(gi) = path.guide_idx {
        if let Some(g) = graph.guide_transcripts.get(gi) {
            return g.exons.clone();
        }
    }
    let mut exons: Vec<(u32, u32)> = Vec::new();
    for (idx, &nid) in path.nodes.iter().enumerate() {
        let n = &graph.exons[nid];
        if idx == 0 {
            exons.push((n.start, n.end));
            continue;
        }
        // Edge index connecting nodes[idx-1] -> nodes[idx] is edges[idx]
        let eid = path.edges[idx];
        let kind = graph.edges[eid].kind;
        match kind {
            EdgeKind::Contiguous | EdgeKind::RetainedIntron => {
                if let Some(last) = exons.last_mut() {
                    last.1 = n.end;
                }
            }
            EdgeKind::Splice => {
                exons.push((n.start, n.end));
            }
            _ => {}
        }
    }
    exons
}

fn path_boundary_probs(graph: &SpliceGraph, path: &FlowPath) -> (f32, f32) {
    let first = &graph.exons[*path.nodes.first().unwrap()];
    let last = &graph.exons[*path.nodes.last().unwrap()];
    match graph.strand {
        Strand::Minus => (last.p_tss, first.p_tes),
        Strand::Plus | Strand::Unstranded => (first.p_tss, last.p_tes),
    }
}

#[inline]
fn tss_tes_coords(strand: Strand, start: u32, end: u32) -> (u32, u32) {
    match strand {
        Strand::Minus => (end, start),
        Strand::Plus | Strand::Unstranded => (start, end),
    }
}

fn collapse_multi_exon_group(
    graph: &SpliceGraph,
    calib: &CohortCalibration,
    introns: Vec<(u32, u32)>,
    group: Vec<SurvivingPath>,
    out: &mut Vec<CandidateTranscript>,
) {
    let n = calib.rna.len().max(group[0].weights.len());
    let mut guide_paths: Vec<SurvivingPath> = Vec::new();
    let mut denovo_paths: Vec<SurvivingPath> = Vec::new();

    for sp in group {
        if sp.path.is_guide_seeded {
            guide_paths.push(sp);
        } else {
            denovo_paths.push(sp);
        }
    }

    if !guide_paths.is_empty() {
        // Keep each distinct expressed -G guide transcript separate with its exact ref.gtf coordinates
        // Absorb any de-novo duplicate sharing the intron chain into the closest guide transcript.
        let mut alt_tss_per_guide: Vec<Vec<u32>> = vec![Vec::new(); guide_paths.len()];
        let mut alt_tes_per_guide: Vec<Vec<u32>> = vec![Vec::new(); guide_paths.len()];
        let (emitted_tss, emitted_tes): (Vec<u32>, Vec<u32>) =
            if graph.is_pure_long_read && guide_paths.len() >= 2 {
                guide_paths
                    .iter()
                    .map(|gp| {
                        tss_tes_coords(
                            graph.strand,
                            gp.exons.first().unwrap().0,
                            gp.exons.last().unwrap().1,
                        )
                    })
                    .unzip()
            } else {
                (Vec::new(), Vec::new())
            };

        for dn in denovo_paths {
            let dn_start = dn.exons.first().unwrap().0;
            let dn_end = dn.exons.last().unwrap().1;

            let best_g_idx = guide_paths
                .iter()
                .enumerate()
                .min_by_key(|(_, gp)| {
                    let gs = gp.exons.first().unwrap().0;
                    let ge = gp.exons.last().unwrap().1;
                    gs.abs_diff(dn_start) + ge.abs_diff(dn_end)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);

            for s in 0..n {
                guide_paths[best_g_idx].weights[s] += dn.weights[s];
            }
            guide_paths[best_g_idx].delta_mdl_on_removal = guide_paths[best_g_idx]
                .delta_mdl_on_removal
                .min(dn.delta_mdl_on_removal);

            let (dn_tss, dn_tes) = tss_tes_coords(graph.strand, dn_start, dn_end);
            let (g_tss, g_tes) = tss_tes_coords(
                graph.strand,
                guide_paths[best_g_idx].exons.first().unwrap().0,
                guide_paths[best_g_idx].exons.last().unwrap().1,
            );
            let tss_already_emitted = graph.is_pure_long_read
                && emitted_tss.iter().any(|&et| et.abs_diff(dn_tss) <= 25);
            let tes_already_emitted = graph.is_pure_long_read
                && emitted_tes.iter().any(|&et| et.abs_diff(dn_tes) <= 25);
            if !tss_already_emitted
                && dn_tss != g_tss
                && dn.p_tss >= 0.5
                && dn.weights.iter().any(|&v| v > 0.1)
            {
                alt_tss_per_guide[best_g_idx].push(dn_tss);
            }
            if !tes_already_emitted
                && dn_tes != g_tes
                && dn.p_tes >= 0.5
                && dn.weights.iter().any(|&v| v > 0.1)
            {
                alt_tes_per_guide[best_g_idx].push(dn_tes);
            }
        }

        for (i, gp) in guide_paths.into_iter().enumerate() {
            let mut alt_tss = alt_tss_per_guide[i].clone();
            let mut alt_tes = alt_tes_per_guide[i].clone();
            alt_tss.sort_unstable();
            alt_tss.dedup();
            alt_tes.sort_unstable();
            alt_tes.dedup();

            let guide_meta = gp
                .path
                .guide_idx
                .and_then(|gi| graph.guide_transcripts.get(gi));

            out.push(finalize_candidate(
                graph,
                calib,
                gp.exons,
                introns.clone(),
                gp.weights,
                gp.delta_mdl_on_removal,
                gp.p_tss,
                gp.p_tes,
                alt_tss,
                alt_tes,
                true,
                guide_meta
                    .and_then(|g| (!g.reference_id.is_empty()).then(|| g.reference_id.clone())),
                guide_meta.map(|g| g.ref_gene_name.clone()),
                gp.identifiability,
            ));
        }
        return;
    }

    // Novel intron chain: collapse into ONE canonical (TSS, TES) transcript
    let mut w_sum = vec![0.0f64; n];
    let mut best_delta = 0.0f64;

    for (i, sp) in denovo_paths.iter().enumerate() {
        for s in 0..n {
            w_sum[s] += sp.weights[s];
        }
        if i == 0 || sp.delta_mdl_on_removal < best_delta {
            best_delta = sp.delta_mdl_on_removal;
        }
    }

    let polya_ctx = compute_cohort_polya_weights(calib, n);
    let use_polya = group_has_active_polya(&w_sum, calib, &polya_ctx);
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, sp) in denovo_paths.iter().enumerate() {
        let sc = boundary_evidence_score(sp, calib, &polya_ctx, use_polya);
        if sc > best_score {
            best_score = sc;
            best_idx = i;
        }
    }

    let rep = &denovo_paths[best_idx];
    let rep_start = rep.exons.first().unwrap().0;
    let rep_end = rep.exons.last().unwrap().1;

    // Check if an overlapping -G guide transcript shares the exact same intron chain
    // (recovering exact ref.gtf TSS/TES coordinates even when 5'/3' coverage drops off inside UTR tips)
    let matching_guide = graph
        .guide_transcripts
        .iter()
        .filter(|g| {
            g.introns == introns
                && g.exons.len() == rep.exons.len()
                && g.exons.first().unwrap().0 < rep.exons.first().unwrap().1
                && g.exons.first().unwrap().1 > rep.exons.first().unwrap().0
                && g.exons.last().unwrap().0 < rep.exons.last().unwrap().1
                && g.exons.last().unwrap().1 > rep.exons.last().unwrap().0
        })
        .min_by_key(|g| g.start.abs_diff(rep_start) + g.end.abs_diff(rep_end));

    if let Some(mg) = matching_guide {
        let (g_tss, g_tes) = tss_tes_coords(graph.strand, mg.start, mg.end);
        let mut alt_tss = Vec::new();
        let mut alt_tes = Vec::new();
        for sp in &denovo_paths {
            let s_pos = sp.exons.first().unwrap().0;
            let e_pos = sp.exons.last().unwrap().1;
            let (t_tss, t_tes) = tss_tes_coords(graph.strand, s_pos, e_pos);
            let has_support = sp.weights.iter().any(|&v| v > 0.1);
            if has_support && t_tss != g_tss && sp.p_tss >= 0.5 {
                alt_tss.push(t_tss);
            }
            if has_support && t_tes != g_tes && sp.p_tes >= 0.5 {
                alt_tes.push(t_tes);
            }
        }
        alt_tss.sort_unstable();
        alt_tss.dedup();
        alt_tes.sort_unstable();
        alt_tes.dedup();

        out.push(finalize_candidate(
            graph,
            calib,
            mg.exons.clone(),
            introns,
            w_sum,
            best_delta,
            rep.p_tss,
            rep.p_tes,
            alt_tss,
            alt_tes,
            true,
            Some(mg.reference_id.clone()),
            Some(mg.ref_gene_name.clone()),
            rep.identifiability.clone(),
        ));
        return;
    }

    // In pure standalone `--long` de novo mode (`graph.is_pure_long_read`), align outer terminal
    // 5'/3' exon boundaries back to the 2D truncation-aware chain-specific consensus `(start, end)`
    // in `graph.long_read_chains` matching this exact intron chain so sibling isoforms sharing a
    // first or last exon never swap TSS/TES or get dragged onto a truncated internal cut.
    let mut final_exons = rep.exons.clone();
    if graph.is_pure_long_read && !final_exons.is_empty() && !graph.long_read_chains.is_empty() {
        let best_chain = graph
            .long_read_chains
            .iter()
            .filter(|c| {
                c.introns.as_slice() == introns.as_slice()
                    && c.support > 0.0
                    && (graph.strand == Strand::Unstranded
                        || c.strand == Strand::Unstranded
                        || c.strand == graph.strand)
            })
            .max_by(|a, b| {
                a.support
                    .total_cmp(&b.support)
                    .then_with(|| a.polya_support.total_cmp(&b.polya_support))
                    .then_with(|| a.start.cmp(&b.start))
                    .then_with(|| a.end.cmp(&b.end))
            });
        if let Some(mc) = best_chain {
            let first_donor = introns.first().map(|&(d, _)| d);
            let last_acc = introns.last().map(|&(_, a)| a);
            if first_donor.is_none_or(|fd| mc.start < fd) && mc.start < final_exons[0].1 {
                final_exons[0].0 = mc.start;
            }
            let last_idx = final_exons.len() - 1;
            if last_acc.is_none_or(|la| mc.end > la) && mc.end > final_exons[last_idx].0 {
                final_exons[last_idx].1 = mc.end;
            }
        }
    }

    let (canon_tss, canon_tes) = tss_tes_coords(
        graph.strand,
        final_exons.first().unwrap().0,
        final_exons.last().unwrap().1,
    );

    let mut alt_tss = Vec::new();
    let mut alt_tes = Vec::new();
    for sp in &denovo_paths {
        let s_pos = sp.exons.first().unwrap().0;
        let e_pos = sp.exons.last().unwrap().1;
        let (t_tss, t_tes) = tss_tes_coords(graph.strand, s_pos, e_pos);
        let has_support = sp.weights.iter().any(|&v| v > 0.1);
        if has_support && t_tss != canon_tss && sp.p_tss >= 0.5 {
            alt_tss.push(t_tss);
        }
        if has_support && t_tes != canon_tes && sp.p_tes >= 0.5 {
            alt_tes.push(t_tes);
        }
    }
    // Also check validated secondary TSS/TES nodes along the canonical first/last exons
    collect_node_alt_boundaries(graph, rep, canon_tss, canon_tes, &mut alt_tss, &mut alt_tes);

    alt_tss.sort_unstable();
    alt_tss.dedup();
    alt_tes.sort_unstable();
    alt_tes.dedup();

    out.push(finalize_candidate(
        graph,
        calib,
        final_exons,
        introns,
        w_sum,
        best_delta,
        rep.p_tss,
        rep.p_tes,
        alt_tss,
        alt_tes,
        false,
        None,
        None,
        rep.identifiability.clone(),
    ));
}

fn collapse_single_exon_paths(
    graph: &SpliceGraph,
    calib: &CohortCalibration,
    single_paths: Vec<SurvivingPath>,
    out: &mut Vec<CandidateTranscript>,
) {
    if single_paths.is_empty() {
        return;
    }
    let n = calib.rna.len().max(single_paths[0].weights.len());

    let mut guide_single: Vec<SurvivingPath> = Vec::new();
    let mut denovo_single: Vec<SurvivingPath> = Vec::new();
    for sp in single_paths {
        if sp.path.is_guide_seeded {
            guide_single.push(sp);
        } else {
            denovo_single.push(sp);
        }
    }

    let has_surviving_guide_single = !guide_single.is_empty();
    let mut unabsorbed_denovo: Vec<SurvivingPath> = Vec::new();
    if !guide_single.is_empty() {
        for dn in denovo_single {
            let ds = dn.exons[0].0;
            let de = dn.exons[0].1;
            let dlen = (de - ds).max(1) as f32;

            let mut best_match: Option<(usize, f32)> = None;
            for (gi, gp) in guide_single.iter().enumerate() {
                let gs = gp.exons[0].0;
                let ge = gp.exons[0].1;
                let ov = de.min(ge).saturating_sub(ds.max(gs)) as f32;
                let frac = ov / dlen;
                if frac >= 0.5 && best_match.map(|(_, bf)| frac > bf).unwrap_or(true) {
                    best_match = Some((gi, frac));
                }
            }
            if let Some((gi, _)) = best_match {
                for s in 0..n {
                    guide_single[gi].weights[s] += dn.weights[s];
                }
                guide_single[gi].delta_mdl_on_removal = guide_single[gi]
                    .delta_mdl_on_removal
                    .min(dn.delta_mdl_on_removal);
            } else {
                unabsorbed_denovo.push(dn);
            }
        }

        for gp in guide_single {
            let guide_meta = gp
                .path
                .guide_idx
                .and_then(|gi| graph.guide_transcripts.get(gi));
            out.push(finalize_candidate(
                graph,
                calib,
                gp.exons,
                Vec::new(),
                gp.weights,
                gp.delta_mdl_on_removal,
                gp.p_tss,
                gp.p_tes,
                Vec::new(),
                Vec::new(),
                true,
                guide_meta.map(|g| g.reference_id.clone()),
                guide_meta.map(|g| g.ref_gene_name.clone()),
                gp.identifiability,
            ));
        }
    } else {
        unabsorbed_denovo = denovo_single;
    }

    // Cluster remaining overlapping de-novo single-exon paths (Jaccard >= 0.5)
    let mut clusters: Vec<Vec<SurvivingPath>> = Vec::new();
    for sp in unabsorbed_denovo {
        let s = sp.exons[0].0;
        let e = sp.exons[0].1;
        let mut placed = false;
        for cl in &mut clusters {
            let cs = cl[0].exons[0].0;
            let ce = cl[0].exons[0].1;
            let ov = e.min(ce).saturating_sub(s.max(cs)) as f32;
            let union = (e.max(ce) - s.min(cs)).max(1) as f32;
            if ov / union >= 0.5 {
                cl.push(sp.clone());
                placed = true;
                break;
            }
        }
        if !placed {
            clusters.push(vec![sp]);
        }
    }

    let polya_ctx = compute_cohort_polya_weights(calib, n);
    for cl in clusters {
        let mut w_sum = vec![0.0f64; n];
        let mut best_delta = 0.0f64;

        for (i, sp) in cl.iter().enumerate() {
            for s in 0..n {
                w_sum[s] += sp.weights[s];
            }
            if i == 0 || sp.delta_mdl_on_removal < best_delta {
                best_delta = sp.delta_mdl_on_removal;
            }
        }

        let use_polya = group_has_active_polya(&w_sum, calib, &polya_ctx);
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (i, sp) in cl.iter().enumerate() {
            let sc = boundary_evidence_score(sp, calib, &polya_ctx, use_polya);
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }

        let rep = &cl[best_idx];
        // Check if an overlapping single-exon -G guide transcript matches this cluster
        let rep_s = rep.exons[0].0;
        let rep_e = rep.exons[0].1;
        let rep_len = (rep_e - rep_s).max(1) as f32;
        let matching_single_guide = if !has_surviving_guide_single {
            graph
                .guide_transcripts
                .iter()
                .filter(|g| g.introns.is_empty() && g.exons.len() == 1)
                .filter(|g| {
                    let ov = rep_e.min(g.end).saturating_sub(rep_s.max(g.start)) as f32;
                    let glen = (g.end - g.start).max(1) as f32;
                    ov / rep_len >= 0.5 && ov / glen >= 0.5
                })
                .min_by_key(|g| g.start.abs_diff(rep_s) + g.end.abs_diff(rep_e))
        } else {
            None
        };

        if let Some(mg) = matching_single_guide {
            out.push(finalize_candidate(
                graph,
                calib,
                mg.exons.clone(),
                Vec::new(),
                w_sum,
                best_delta,
                rep.p_tss,
                rep.p_tes,
                Vec::new(),
                Vec::new(),
                true,
                Some(mg.reference_id.clone()),
                Some(mg.ref_gene_name.clone()),
                rep.identifiability.clone(),
            ));
            continue;
        }

        let (canon_tss, canon_tes) = tss_tes_coords(graph.strand, rep.exons[0].0, rep.exons[0].1);
        let mut alt_tss = Vec::new();
        let mut alt_tes = Vec::new();
        for sp in &cl {
            let (t_tss, t_tes) = tss_tes_coords(graph.strand, sp.exons[0].0, sp.exons[0].1);
            let has_support = sp.weights.iter().any(|&v| v > 0.1);
            if has_support && t_tss != canon_tss && sp.p_tss >= 0.5 {
                alt_tss.push(t_tss);
            }
            if has_support && t_tes != canon_tes && sp.p_tes >= 0.5 {
                alt_tes.push(t_tes);
            }
        }
        alt_tss.sort_unstable();
        alt_tss.dedup();
        alt_tes.sort_unstable();
        alt_tes.dedup();

        out.push(finalize_candidate(
            graph,
            calib,
            rep.exons.clone(),
            Vec::new(),
            w_sum,
            best_delta,
            rep.p_tss,
            rep.p_tes,
            alt_tss,
            alt_tes,
            false,
            None,
            None,
            rep.identifiability.clone(),
        ));
    }
}

fn group_has_active_polya(
    w_sum: &[f64],
    calib: &CohortCalibration,
    polya_ctx: &CohortPolyaWeights,
) -> bool {
    if !polya_ctx.is_mixed_cohort {
        return false;
    }
    let covs_f32: Vec<f32> = w_sum.iter().map(|&w| w as f32).collect();
    (0..covs_f32.len()).any(|s| {
        polya_ctx.is_polya_like.get(s).copied().unwrap_or(false)
            && is_polya_sample_active_in_cohort(&covs_f32, s, calib, polya_ctx)
    })
}

fn boundary_evidence_score(
    sp: &SurvivingPath,
    calib: &CohortCalibration,
    polya_ctx: &CohortPolyaWeights,
    use_polya: bool,
) -> f64 {
    let default_rc = RnaCalibration::default();
    let mut norm_w = 0.0f64;
    for (s, &v) in sp.weights.iter().enumerate() {
        let nf = calib.rna.get(s).unwrap_or(&default_rc).norm_factor.max(1.0) as f64;
        let pw = if use_polya {
            polya_ctx.polya_weight.get(s).copied().unwrap_or(1.0) as f64
        } else {
            1.0
        };
        norm_w += pw * (v / nf);
    }
    let bp_bonus = 0.5 * ((sp.p_tss as f64) + (sp.p_tes as f64));
    norm_w * (0.5 + 0.5 * (sp.p_tss as f64) * (sp.p_tes as f64)) + 0.25 * bp_bonus
}

fn collect_node_alt_boundaries(
    graph: &SpliceGraph,
    rep: &SurvivingPath,
    canon_tss: u32,
    canon_tes: u32,
    alt_tss: &mut Vec<u32>,
    alt_tes: &mut Vec<u32>,
) {
    let first_exon = rep.exons.first().unwrap();
    let last_exon = rep.exons.last().unwrap();
    for node in &graph.exons {
        let has_cov = node.cov_per_sample.iter().any(|&c| c >= 1.0);
        if !has_cov {
            continue;
        }
        match graph.strand {
            Strand::Minus => {
                if node.start >= last_exon.0
                    && node.end <= last_exon.1
                    && node.p_tss >= 0.5
                    && node.end != canon_tss
                    && node.is_tss_candidate
                {
                    alt_tss.push(node.end);
                }
                if node.start >= first_exon.0
                    && node.end <= first_exon.1
                    && node.p_tes >= 0.5
                    && node.start != canon_tes
                    && node.is_tes_candidate
                {
                    alt_tes.push(node.start);
                }
            }
            Strand::Plus | Strand::Unstranded => {
                if node.start >= first_exon.0
                    && node.end <= first_exon.1
                    && node.p_tss >= 0.5
                    && node.start != canon_tss
                    && node.is_tss_candidate
                {
                    alt_tss.push(node.start);
                }
                if node.start >= last_exon.0
                    && node.end <= last_exon.1
                    && node.p_tes >= 0.5
                    && node.end != canon_tes
                    && node.is_tes_candidate
                {
                    alt_tes.push(node.end);
                }
            }
        }
    }
}

fn compute_long_read_support(
    graph: &SpliceGraph,
    start: u32,
    end: u32,
    introns: &[(u32, u32)],
) -> f32 {
    if graph.long_read_chains.is_empty() {
        return 0.0;
    }
    // In pure `--long` mode with >=2 multi-UTR guides sharing the same intron chain, partition
    // each matching long-read chain strictly to its nearest guide `(g.start, g.end)` so same-IC
    // UTR siblings never double-count each other's read support.
    let same_ic_partition: Option<(Vec<(u32, u32)>, usize)> =
        if graph.is_pure_long_read && !introns.is_empty() {
            let mut guides: Vec<(u32, u32)> = graph
                .guide_transcripts
                .iter()
                .filter(|g| g.introns.as_slice() == introns)
                .map(|g| (g.start, g.end))
                .collect();
            if guides.len() >= 2 {
                guides.sort_unstable();
                guides.dedup();
                if guides.len() >= 2 {
                    let target_gi = guides
                        .iter()
                        .enumerate()
                        .min_by_key(|&(i, &(gs, ge))| {
                            (
                                (gs.abs_diff(start) as u64) + (ge.abs_diff(end) as u64),
                                i,
                            )
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    Some((guides, target_gi))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

    let tx_len = end.saturating_sub(start).max(1) as f32;
    let mut sup = 0.0f32;
    for c in &graph.long_read_chains {
        if c.is_internal_priming_suspect || c.support <= 0.0 {
            continue;
        }
        if graph.strand != Strand::Unstranded
            && c.strand != Strand::Unstranded
            && c.strand != graph.strand
        {
            continue;
        }
        if !introns.is_empty() {
            if c.introns.as_slice() == introns {
                if let Some((ref guides, target_gi)) = same_ic_partition {
                    let best_gi = guides
                        .iter()
                        .enumerate()
                        .min_by_key(|&(i, &(gs, ge))| {
                            (
                                (gs.abs_diff(c.start) as u64) + (ge.abs_diff(c.end) as u64),
                                i,
                            )
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    if best_gi == target_gi {
                        sup += c.support;
                    }
                } else {
                    sup += c.support;
                }
            }
        } else if c.introns.is_empty() {
            let ov = end.min(c.end).saturating_sub(start.max(c.start)) as f32;
            let clen = c.end.saturating_sub(c.start).max(1) as f32;
            if ov / tx_len >= 0.5 && ov / clen >= 0.5 {
                sup += c.support;
            }
        }
    }
    sup
}

#[allow(clippy::too_many_arguments)]
fn finalize_candidate(
    graph: &SpliceGraph,
    calib: &CohortCalibration,
    exons: Vec<(u32, u32)>,
    introns: Vec<(u32, u32)>,
    weights_f64: Vec<f64>,
    delta_mdl_on_removal: f64,
    p_tss: f32,
    p_tes: f32,
    alt_tss: Vec<u32>,
    alt_tes: Vec<u32>,
    is_guide_seeded: bool,
    reference_id: Option<String>,
    ref_gene_name: Option<String>,
    identifiability: IdentifiabilityCert,
) -> CandidateTranscript {
    let start = exons.first().map(|e| e.0).unwrap_or(graph.start);
    let end = exons.last().map(|e| e.1).unwrap_or(graph.end);
    let tx_exonic_len: u32 = exons.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    let omega_tx = ((tx_exonic_len.max(1) as f64) / 200.0).clamp(1.0, 10.0);

    let is_stranded_spliced_multi_exon =
        graph.strand != Strand::Unstranded && exons.len() >= 2 && !introns.is_empty();

    let n = weights_f64.len();
    let default_rc = RnaCalibration::default();
    let mut weights_per_sample = Vec::with_capacity(n);
    let mut present_prob_per_sample = Vec::with_capacity(n);

    for (s, &ws) in weights_f64.iter().enumerate() {
        let w_f32 = ws.max(0.0) as f32;
        weights_per_sample.push(w_f32);
        if ws <= 1e-4 {
            present_prob_per_sample.push(0.0);
            continue;
        }
        let rc = calib.rna.get(s).unwrap_or(&default_rc);
        let mu0 = if is_stranded_spliced_multi_exon {
            (rc.mu_bg as f64).max(1e-3)
        } else {
            let loc_bg = graph
                .locus_bg_per_sample
                .get(s)
                .copied()
                .unwrap_or(rc.mu_bg);
            (loc_bg.max(rc.mu_bg) as f64).max(1e-3)
        };
        let alpha = rc.alpha_bg.clamp(0.05, 20.0) as f64;
        let y = mu0 + ws;
        let llr = omega_tx * (nb_loglik_core(y, y, alpha) - nb_loglik_core(y, mu0, alpha)).max(0.0);
        let present_offset = if !introns.is_empty() {
            1.5 * (1.0 - 0.6 * calib.low_depth_alpha() as f64)
        } else {
            1.5
        };
        let prob = sigmoid((llr - present_offset) as f32);
        present_prob_per_sample.push(prob);
    }

    let samples_active = present_prob_per_sample
        .iter()
        .filter(|&&p| p >= 0.5)
        .count();

    let cov_mean = if samples_active > 0 {
        let sum: f32 = weights_per_sample
            .iter()
            .zip(present_prob_per_sample.iter())
            .filter_map(|(&w, &p)| if p >= 0.5 { Some(w) } else { None })
            .sum();
        sum / (samples_active as f32)
    } else if n > 0 {
        weights_per_sample.iter().sum::<f32>() / (n as f32)
    } else {
        0.0
    };

    let locus_bg_ratio = if is_stranded_spliced_multi_exon || n == 0 {
        1.0
    } else {
        let mut active_indices: Vec<usize> = (0..n)
            .filter(|&s| present_prob_per_sample[s] >= 0.5)
            .collect();
        if active_indices.is_empty() {
            active_indices = (0..n).filter(|&s| weights_per_sample[s] > 0.0).collect();
        }
        if active_indices.is_empty() {
            active_indices = (0..n).collect();
        }
        let mut ratios = Vec::with_capacity(active_indices.len());
        for s in active_indices {
            let rc = calib.rna.get(s).unwrap_or(&default_rc);
            let loc_bg = graph.locus_bg_per_sample.get(s).copied().unwrap_or(0.0);
            let gen_bg = rc.mu_bg.max(0.05);
            let w_s = weights_per_sample[s].max(0.0);
            if !loc_bg.is_finite() || loc_bg <= 0.0 || w_s >= 4.0 * loc_bg || loc_bg <= 2.0 * gen_bg
            {
                ratios.push(1.0);
            } else {
                ratios.push((loc_bg / gen_bg).max(1.0));
            }
        }
        median_f32(&mut ratios).max(1.0)
    };

    let nascent_matched = graph.has_nascent_locus;
    let (nascent_rate, pause_index, ttz_end, nascent_tss, tss_support) = if nascent_matched {
        let (tss_coord, _) = tss_tes_coords(graph.strand, start, end);
        let ntss = if graph.tss_pause_dist_locus > 0.0 {
            let off = graph.tss_pause_dist_locus.round() as u32;
            match graph.strand {
                Strand::Minus => Some(tss_coord.saturating_sub(off)),
                Strand::Plus | Strand::Unstranded => Some(tss_coord.saturating_add(off)),
            }
        } else if p_tss >= 0.15 {
            Some(tss_coord)
        } else {
            None
        };
        let tss_sup = if graph.pause_index_locus >= 1.5 || graph.tss_pause_dist_locus > 0.0 {
            TssSupport::NascentPause
        } else if graph.nascent_rate_locus > 0.0 {
            TssSupport::NascentDivergent
        } else {
            TssSupport::RnaOnly
        };
        (
            graph.nascent_rate_locus,
            graph.pause_index_locus,
            graph.ttz_end_locus,
            ntss,
            tss_sup,
        )
    } else {
        (0.0, 0.0, None, None, TssSupport::RnaOnly)
    };

    let long_read_support = compute_long_read_support(graph, start, end, &introns);

    CandidateTranscript {
        chrom_id: graph.chrom_id,
        start,
        end,
        strand: graph.strand,
        exons,
        introns,
        weights_per_sample,
        present_prob_per_sample,
        samples_active,
        delta_mdl_on_removal: delta_mdl_on_removal as f32,
        p_tss,
        p_tes,
        alt_tss,
        alt_tes,
        is_guide_seeded,
        reference_id,
        ref_gene_name,
        nascent_matched,
        nascent_rate,
        pause_index,
        ttz_end,
        tss_support,
        nascent_tss,
        locus_bg_ratio,
        cov_mean,
        token_features: Vec::new(),
        global_features: [0.0; crate::types::PATH_GLOBAL_DIM],
        fpkm: 0.0,
        tpm_mean: 0.0,
        tpm_per_sample: Vec::new(),
        identifiability,
        long_read_support,
        overlaps_guide_locus: graph.has_guide_locus_overlap,
        ..Default::default()
    }
}

#[inline]
fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ExonNode, GraphEdge, GuideTranscript};

    fn mk_exon(id: usize, start: u32, end: u32, p_tss: f32, p_tes: f32) -> ExonNode {
        ExonNode {
            id,
            start,
            end,
            is_tss_candidate: p_tss >= 0.4,
            is_tes_candidate: p_tes >= 0.4,
            p_tss,
            p_tes,
            cov_per_sample: vec![20.0],
            cov_cv_per_sample: vec![0.1],
            adj_intron_cov_per_sample: vec![0.05],
        }
    }

    fn mk_edge(id: usize, from: usize, to: usize, kind: EdgeKind) -> GraphEdge {
        GraphEdge {
            id,
            from,
            to,
            kind,
            cov_per_sample: vec![20.0],
            eff_len: 1.0,
            overhang_entropy: 0.8,
            junc_canonical_logodds: 2.5,
            junc_active_sample_frac: 1.0,
            junc_support: 20.0,
            junc_phasing_ratio: 0.0,
        }
    }

    #[test]
    fn minus_strand_guide_internal_split_boundary_checks_split_not_outer_bounds() {
        // Minus-strand graph:
        // node 0: [100, 200) (outer TES at 100)
        // node 1: [200, 300) (Contiguous with node 0 at internal boundary 200)
        // node 2: [500, 700)
        // node 3: [900, 1100) (outer TSS at 1100)
        // With an outer full-length guide [100, 1100), internal split at 200 is NOT a guide boundary,
        // so path_pair_splits_weak_internal must return true (protect full path against weak split).
        let exons = vec![
            mk_exon(0, 100, 200, 0.05, 0.9),
            mk_exon(1, 200, 300, 0.05, 0.10),
            mk_exon(2, 500, 700, 0.05, 0.05),
            mk_exon(3, 900, 1100, 0.9, 0.05),
        ];
        let edges = vec![
            mk_edge(0, 4, 0, EdgeKind::SourceToExon),
            mk_edge(1, 0, 1, EdgeKind::Contiguous),
            mk_edge(2, 1, 2, EdgeKind::Splice),
            mk_edge(3, 2, 3, EdgeKind::Splice),
            mk_edge(4, 3, 5, EdgeKind::ExonToSink),
            mk_edge(5, 0, 5, EdgeKind::ExonToSink),
            mk_edge(6, 4, 1, EdgeKind::SourceToExon),
        ];
        let mut graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1100,
            strand: Strand::Minus,
            source_node: 4,
            sink_node: 5,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![GuideTranscript {
                chrom_id: 0,
                start: 100,
                end: 1100,
                strand: Strand::Minus,
                reference_id: "G_FULL".into(),
                ref_gene_name: "G".into(),
                exons: vec![(100, 300), (500, 700), (900, 1100)],
                introns: vec![(300, 500), (700, 900)],
            }],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration::default());
        let problem = FlowProblem::from_graph(&graph, &calib);

        let full = problem
            .build_flow_path(&graph, vec![0, 1, 2, 3, 4], false, None)
            .unwrap();
        let left = problem
            .build_flow_path(&graph, vec![0, 5], false, None)
            .unwrap();
        let right = problem
            .build_flow_path(&graph, vec![6, 2, 3, 4], false, None)
            .unwrap();

        // Outer guide [100, 1100) must NOT match internal split boundary 200 (0 -> 1)
        assert!(!is_guide_internal_split_boundary(&graph, 0, 1));
        assert!(
            path_pair_splits_weak_internal(&graph, &full, &left, &right),
            "outer guide bounds must not disable weak-split protection at internal cut 200"
        );

        // When a real Minus-strand guide actually starts/ends at internal boundary 200 (e.g. [200, 1100)),
        // is_guide_internal_split_boundary must recognize 200 cleanly on Minus strand.
        graph.guide_transcripts.push(GuideTranscript {
            chrom_id: 0,
            start: 200,
            end: 1100,
            strand: Strand::Minus,
            reference_id: "G_ALT_TES_AT_200".into(),
            ref_gene_name: "G".into(),
            exons: vec![(200, 300), (500, 700), (900, 1100)],
            introns: vec![(300, 500), (700, 900)],
        });
        assert!(is_guide_internal_split_boundary(&graph, 0, 1));
        assert!(
            !path_pair_splits_weak_internal(&graph, &full, &left, &right),
            "true guide boundary at 200 must allow splitting at 200"
        );
    }

    #[test]
    fn non_destructive_fragment_stitcher_recovers_full_length_isoform_without_fusing_strong_genes()
    {
        // Two overlapping fragments sharing an internal splice edge (E1 -> E2):
        //   Frag A: E0 -> E1 -> E2 (weak p_tes=0.05 at E2)
        //   Frag B: E1 -> E2 -> E3 (weak p_tss=0.05 at E1)
        // Must non-destructively recover stitched full-length E0 -> E1 -> E2 -> E3!
        let mk_exon = |id: usize, start: u32, end: u32, p_tss: f32, p_tes: f32| ExonNode {
            id,
            start,
            end,
            is_tss_candidate: p_tss >= 0.5,
            is_tes_candidate: p_tes >= 0.5,
            p_tss,
            p_tes,
            cov_per_sample: vec![40.0],
            cov_cv_per_sample: vec![0.1],
            adj_intron_cov_per_sample: vec![0.0],
        };
        let mk_edge = |id: usize, from: usize, to: usize, kind: EdgeKind| GraphEdge {
            id,
            from,
            to,
            kind,
            cov_per_sample: vec![40.0],
            eff_len: 100.0,
            overhang_entropy: 2.0,
            junc_canonical_logodds: 4.0,
            junc_active_sample_frac: 1.0,
            junc_support: 40.0,
            junc_phasing_ratio: 0.0,
        };

        let build_case = |p_tes_e2: f32, p_tss_e1: f32| {
            let exons = vec![
                mk_exon(0, 100, 300, 0.95, 0.02),
                mk_exon(1, 500, 700, p_tss_e1, 0.02),
                mk_exon(2, 900, 1100, 0.02, p_tes_e2),
                mk_exon(3, 1300, 1500, 0.02, 0.95),
            ];
            // Source=4, Sink=5
            let edges = vec![
                mk_edge(0, 4, 0, EdgeKind::SourceToExon),
                mk_edge(1, 4, 1, EdgeKind::SourceToExon),
                mk_edge(2, 0, 1, EdgeKind::Splice),
                mk_edge(3, 1, 2, EdgeKind::Splice),
                mk_edge(4, 2, 3, EdgeKind::Splice),
                mk_edge(5, 2, 5, EdgeKind::ExonToSink),
                mk_edge(6, 3, 5, EdgeKind::ExonToSink),
            ];
            let graph = SpliceGraph {
                chrom_id: 0,
                start: 100,
                end: 1500,
                strand: Strand::Plus,
                source_node: 4,
                sink_node: 5,
                exons,
                edges,
                locus_bg_per_sample: vec![0.05],
                ..Default::default()
            };
            let mut calib = CohortCalibration::default();
            calib.rna.push(RnaCalibration::default());
            let problem = FlowProblem::from_graph(&graph, &calib);
            let frag_a = problem
                .build_flow_path(&graph, vec![0, 2, 3, 5], false, None)
                .unwrap();
            let frag_b = problem
                .build_flow_path(&graph, vec![1, 3, 4, 6], false, None)
                .unwrap();
            let mut paths = vec![frag_a, frag_b];
            let mut w = vec![vec![20.0], vec![20.0]];
            let mut deltas = vec![10.0, 10.0];
            let mut ws = crate::flow::irls::IrlsWorkspace::new();
            let mut j_cur = evaluate_objective_parts_ws(&mut ws, &problem, &graph, &paths, &w).0;
            expand_rank_degenerate_crossovers(
                &problem,
                &graph,
                &mut ws,
                &mut paths,
                &mut w,
                &mut deltas,
                &mut j_cur,
            );
            paths
        };

        // Case 1: weak internal boundaries -> MUST recover full-length [0, 2, 3, 4, 6]!
        let stitched_paths = build_case(0.05, 0.05);
        assert!(
            stitched_paths.iter().any(|p| p.edges == vec![0, 2, 3, 4, 6]),
            "overlapping fragments with weak internal boundaries must stitch into full-length isoform, got {:?}",
            stitched_paths.iter().map(|p| &p.edges).collect::<Vec<_>>()
        );

        // Case 2: strong TES/TSS boundaries -> MUST NOT fuse two distinct genes!
        let strong_paths = build_case(0.85, 0.85);
        assert!(
            !strong_paths.iter().any(|p| p.edges == vec![0, 2, 3, 4, 6]),
            "overlapping transcripts with strong TSS/TES boundaries must NOT fuse"
        );
    }

    #[test]
    fn pure_lr_multi_utr_lrs_partition_and_rescue_mass_conservation() {
        use crate::types::{GuideTranscript, LongReadCalibration, LongReadChain};
        use smallvec::SmallVec;

        let mk_exon = |id: usize, s: u32, e: u32, cov: f32, p_tss: f32, p_tes: f32| ExonNode {
            id,
            start: s,
            end: e,
            is_tss_candidate: p_tss >= 0.5,
            is_tes_candidate: p_tes >= 0.5,
            p_tss,
            p_tes,
            cov_per_sample: vec![cov],
            cov_cv_per_sample: vec![0.1],
            adj_intron_cov_per_sample: vec![0.0],
        };
        let mk_edge = |id: usize, from: usize, to: usize, kind: EdgeKind, cov: f32| GraphEdge {
            id,
            from,
            to,
            kind,
            cov_per_sample: vec![cov],
            eff_len: 100.0,
            overhang_entropy: 2.0,
            junc_canonical_logodds: 4.0,
            junc_active_sample_frac: 1.0,
            junc_support: cov,
            junc_phasing_ratio: 0.0,
        };

        // Two multi-UTR guides sharing intron (200, 400):
        //   G_PROX: [(100, 200), (400, 600)]  (20 reads)
        //   G_DIST: [(100, 200), (400, 900)]  (10 reads)
        // Topology mimics un-split distal flow where NNLS puts all 30.0 onto G_DIST and 0.0 onto
        // G_PROX so `guide_rescue_lrs` must rescue G_PROX and rebalance G_DIST down to 10.0!
        // Nodes: 0=[100,200], 1=[400,600], 2=[600,900], Source=3, Sink=4.
        let mut graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 900,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons: vec![
                mk_exon(0, 100, 200, 30.0, 0.95, 0.02),
                mk_exon(1, 400, 600, 30.0, 0.02, 0.90),
                mk_exon(2, 600, 900, 30.0, 0.02, 0.95),
            ],
            edges: vec![
                mk_edge(0, 3, 0, EdgeKind::SourceToExon, 30.0),
                mk_edge(1, 0, 1, EdgeKind::Splice, 30.0),
                mk_edge(2, 1, 4, EdgeKind::ExonToSink, 0.0),
                mk_edge(3, 1, 2, EdgeKind::Contiguous, 30.0),
                mk_edge(4, 2, 4, EdgeKind::ExonToSink, 30.0),
            ],
            locus_bg_per_sample: vec![0.01],
            is_pure_long_read: true,
            guide_transcripts: vec![
                GuideTranscript {
                    chrom_id: 0,
                    start: 100,
                    end: 600,
                    strand: Strand::Plus,
                    reference_id: "G_PROX".into(),
                    ref_gene_name: "GENE1".into(),
                    exons: vec![(100, 200), (400, 600)],
                    introns: vec![(200, 400)],
                },
                GuideTranscript {
                    chrom_id: 0,
                    start: 100,
                    end: 900,
                    strand: Strand::Plus,
                    reference_id: "G_DIST".into(),
                    ref_gene_name: "GENE1".into(),
                    exons: vec![(100, 200), (400, 900)],
                    introns: vec![(200, 400)],
                },
            ],
            long_read_chains: vec![
                LongReadChain {
                    start: 100,
                    end: 600,
                    strand: Strand::Plus,
                    introns: SmallVec::from_vec(vec![(200, 400)]),
                    support: 20.0,
                    polya_support: 15.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                },
                LongReadChain {
                    start: 100,
                    end: 900,
                    strand: Strand::Plus,
                    introns: SmallVec::from_vec(vec![(200, 400)]),
                    support: 10.0,
                    polya_support: 8.0,
                    five_prime_complete: 1.0,
                    is_internal_priming_suspect: false,
                },
            ],
            ..Default::default()
        };

        // 1) Pure-LR partitioned LRS: zero double-counting!
        let lrs_prox = compute_long_read_support(&graph, 100, 600, &[(200, 400)]);
        let lrs_dist = compute_long_read_support(&graph, 100, 900, &[(200, 400)]);
        assert!((lrs_prox - 20.0).abs() < 1e-4, "G_PROX lrs={lrs_prox}");
        assert!((lrs_dist - 10.0).abs() < 1e-4, "G_DIST lrs={lrs_dist}");

        // 2) Non-pure-LR (hybrid/RNA) remains 100% invariant (sums all matching-IC chains).
        graph.is_pure_long_read = false;
        let lrs_hybrid = compute_long_read_support(&graph, 100, 600, &[(200, 400)]);
        assert!((lrs_hybrid - 30.0).abs() < 1e-4, "non-pure-LR must stay invariant");
        graph.is_pure_long_read = true;

        // 3) Rescue rebalance: NNLS assigns 30.0 to G_DIST and 0.0 to G_PROX -> rescuing G_PROX
        // (20.0) must subtract excess 20.0 from over-allocated G_DIST -> 10.0!
        let mut calib = CohortCalibration {
            is_pure_long_read: true,
            ..Default::default()
        };
        calib.long_reads.push(LongReadCalibration::default());
        let problem = FlowProblem::from_graph(&graph, &calib);
        let p_prox = problem
            .build_flow_path(&graph, vec![0, 1, 2], true, Some(0))
            .unwrap();
        let p_dist = problem
            .build_flow_path(&graph, vec![0, 1, 3, 4], true, Some(1))
            .unwrap();
        let cands = prune_and_collapse(
            &problem,
            &graph,
            vec![p_prox, p_dist],
            vec![vec![0.0], vec![30.0]],
            &calib,
        );
        let c_prox = cands
            .iter()
            .find(|c| c.reference_id.as_deref() == Some("G_PROX"))
            .expect("G_PROX must survive");
        let c_dist = cands
            .iter()
            .find(|c| c.reference_id.as_deref() == Some("G_DIST"))
            .expect("G_DIST must survive");
        assert!((c_prox.long_read_support - 20.0).abs() < 1e-4);
        assert!((c_dist.long_read_support - 10.0).abs() < 1e-4);
        let sum_cov = c_prox.cov_mean + c_dist.cov_mean;
        assert!(
            (c_prox.cov_mean - 20.0).abs() < 1.0 && (c_dist.cov_mean - 10.0).abs() < 1.0,
            "mass-conserving rebalance expected ~20 and ~10, got prox={} dist={}",
            c_prox.cov_mean,
            c_dist.cov_mean
        );
        assert!(
            (sum_cov - 30.0).abs() < 1.0,
            "total same-IC coverage must conserve mass (=30.0), got {sum_cov}"
        );
    }
}
