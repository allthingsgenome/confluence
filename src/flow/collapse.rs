use std::collections::{BTreeMap, HashMap, HashSet};

use crate::flow::irls::{
    evaluate_objective_parts_ws, solve_irls_nnls_ws, FlowPath, FlowProblem, IrlsWorkspace,
};
use crate::flow::safe_fdsc::{compute_identifiability_certs, path_contradicts_spanning_phasing};
use crate::graph::builder::{
    compute_cohort_polya_weights, is_polya_sample_active, CohortPolyaWeights,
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
fn is_protected_guide(path: &FlowPath, weights: &[f64], graph: &SpliceGraph) -> bool {
    path.is_guide_seeded
        && weights.iter().any(|&v| v >= 0.25)
        && path.edges.iter().all(|&eid| {
            let e = &graph.edges[eid];
            e.kind != EdgeKind::Splice || e.cov_per_sample.iter().sum::<f32>() >= 1.0
        })
}

fn crossover_respects_phasing(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    cand: &FlowPath,
    cross_node_idx: usize,
) -> bool {
    if graph.phased_subpaths.is_empty()
        || cross_node_idx == 0
        || cross_node_idx + 1 >= cand.edges.len()
    {
        return true;
    }
    let left_edges = &cand.edges[1..=cross_node_idx];
    let right_edges = &cand.edges[(cross_node_idx + 1)..cand.edges.len().saturating_sub(1)];
    if left_edges.is_empty() || right_edges.is_empty() {
        return true;
    }

    // 1. Direct positive support across crossover (supports contiguous, gapped, and long-read subpaths)
    for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
        let cnt: f32 = q.counts_per_sample.iter().sum();
        if cnt < 1.0 || q.edge_seq.len() < 2 {
            continue;
        }
        if problem.subpath_matches_path(graph, q_idx, cand) {
            let hits_l = q.edge_seq.iter().any(|e| left_edges.contains(e));
            let hits_r = q.edge_seq.iter().any(|e| right_edges.contains(e));
            if hits_l && hits_r {
                return true;
            }
        }
    }

    let min_cov_pair = |el: usize, er: usize| -> f32 {
        let cl: f32 = graph.edges[el].cov_per_sample.iter().sum();
        let cr: f32 = graph.edges[er].cov_per_sample.iter().sum();
        cl.min(cr).max(1.0)
    };

    let left_nodes = &cand.nodes[..=cross_node_idx];
    let right_nodes = &cand.nodes[cross_node_idx..];

    // 2. Reject crossover if it contradicts any strongly supported contiguous, gapped, or long-read subpath
    for q in &graph.phased_subpaths {
        let q_cnt: f32 = q.counts_per_sample.iter().sum();
        if q.edge_seq.len() < 2 {
            continue;
        }
        let min_abs = if q.is_long_read { 1.0 } else { 2.0 };
        if q_cnt < min_abs {
            continue;
        }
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
                let strong = q.is_long_read || q_cnt >= 0.15 * min_cov_pair(a, b);
                if !strong {
                    continue;
                }
                // Downstream contradiction: cand took anchor `a` on left, arrived at fork `eb.from` on right,
                // yet did NOT take `b`!
                if left_edges.contains(&a)
                    && !right_edges.contains(&b)
                    && right_nodes.contains(&eb.from)
                {
                    return false;
                }
                // Upstream contradiction: cand took `b` on right, traversed `ea.to` on left,
                // yet did NOT take `a`!
                if right_edges.contains(&b)
                    && !left_edges.contains(&a)
                    && left_nodes.contains(&ea.to)
                {
                    return false;
                }
            }
        }
    }

    true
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
    if k < 3 || (graph.phased_subpaths.is_empty() && graph.long_read_chains.is_empty()) {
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
    *j_cur = evaluate_objective_parts_ws(ws, problem, graph, &next_paths, &refit_w).0;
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
    let (max_k_expand, max_seeds, max_cands) = if graph.exons.len() > 80 {
        (96, 16, 16)
    } else {
        (96, 32, 32)
    };
    if k < 2 || k >= max_k_expand {
        return;
    }
    let n = problem.n_samples;

    let mut existing_edges: HashSet<Vec<usize>> = paths.iter().map(|p| p.edges.clone()).collect();
    let mut existing_nodes: HashSet<Vec<usize>> = paths.iter().map(|p| p.nodes.clone()).collect();
    let mut existing_introns: HashSet<Vec<(u32, u32)>> = paths
        .iter()
        .filter(|p| !p.introns.is_empty())
        .map(|p| p.introns.clone())
        .collect();

    let mut cands: Vec<(f32, FlowPath, Vec<f64>)> = Vec::new();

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
    active_multi.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    active_multi.truncate(max_seeds);

    for &(_, a) in &active_multi {
        for &(_, b) in &active_multi {
            if a == b {
                continue;
            }
            let shared_active = (0..n)
                .filter(|&s| w[a][s] >= 0.20 && w[b][s] >= 0.20)
                .count();
            if shared_active == 0 {
                continue;
            }

            let dot: f64 = (0..n).map(|s| w[a][s] * w[b][s]).sum();
            let na: f64 = w[a].iter().map(|&v| v * v).sum::<f64>().sqrt();
            let nb: f64 = w[b].iter().map(|&v| v * v).sum::<f64>().sqrt();
            let cos = dot / (na * nb).max(1e-12);
            let is_rank_degenerate = shared_active <= 1 || cos >= 0.85;
            // Do NOT inject crossover chimeras between paths already separated by
            // non-degenerate multi-sample covariation (shared_active >= 2 && cos < 0.85).
            if !is_rank_degenerate {
                continue;
            }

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

                    let mut new_edges =
                        Vec::with_capacity(idx_a + 1 + paths[b].edges.len() - (idx_b + 1));
                    new_edges.extend_from_slice(&paths[a].edges[..=idx_a]);
                    new_edges.extend_from_slice(&paths[b].edges[idx_b + 1..]);

                    if !existing_edges.insert(new_edges.clone()) {
                        continue;
                    }
                    let Some(cand) = problem.build_flow_path(graph, new_edges, false, None) else {
                        continue;
                    };
                    if existing_nodes.contains(&cand.nodes) {
                        continue;
                    }
                    if !cand.introns.is_empty() && existing_introns.contains(&cand.introns) {
                        continue;
                    }
                    if !crossover_respects_phasing(problem, graph, &cand, idx_a) {
                        continue;
                    }

                    existing_nodes.insert(cand.nodes.clone());
                    if !cand.introns.is_empty() {
                        existing_introns.insert(cand.introns.clone());
                    }

                    let min_sup = cand.edges[1..cand.edges.len() - 1]
                        .iter()
                        .map(|&eid| graph.edges[eid].cov_per_sample.iter().sum::<f32>())
                        .fold(f32::INFINITY, f32::min);
                    let mut seed_w = vec![0.0f64; n];
                    for s in 0..n {
                        if w[a][s] >= 0.20 && w[b][s] >= 0.20 {
                            seed_w[s] = 0.35 * w[a][s].min(w[b][s]);
                        }
                    }
                    cands.push((min_sup, cand, seed_w));
                }
            }
        }
    }

    // Single-bubble splice-substitution repair: recover spliced alternatives across Contiguous exon spans
    let mut splice_lookup: HashMap<(usize, usize), (usize, f32)> = HashMap::new();
    for e in &graph.edges {
        if e.kind == EdgeKind::Splice {
            let cov: f32 = e.cov_per_sample.iter().sum();
            if cov >= 2.0 {
                splice_lookup
                    .entry((e.from, e.to))
                    .and_modify(|cur| {
                        if cov > cur.1 {
                            *cur = (e.id, cov);
                        }
                    })
                    .or_insert((e.id, cov));
            }
        }
    }
    if !splice_lookup.is_empty() {
        for &(mw, a) in active_multi.iter().take(12) {
            if mw < 1.0 {
                break;
            }
            let p = &paths[a];
            let m_nodes = p.nodes.len();
            for i in 0..m_nodes {
                for j in (i + 1)..m_nodes {
                    if j == i + 1 && graph.edges[p.edges[j]].kind == EdgeKind::Splice {
                        continue;
                    }
                    if let Some(&(eid_s, cov_s)) = splice_lookup.get(&(p.nodes[i], p.nodes[j])) {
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
                            existing_nodes.insert(cand.nodes.clone());
                            if !cand.introns.is_empty() {
                                existing_introns.insert(cand.introns.clone());
                            }
                            let seed_w: Vec<f64> = w[a].iter().map(|&v| 0.35 * v).collect();
                            cands.push((cov_s, cand, seed_w));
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
        y.0.partial_cmp(&x.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.1.edges.cmp(&y.1.edges))
    });
    cands.truncate(max_cands);

    let mut all_paths = paths.clone();
    let mut w_init = w.clone();
    for (_, cand, seed_w) in &cands {
        all_paths.push(cand.clone());
        w_init.push(seed_w.clone());
    }

    let w_refit = solve_irls_nnls_ws(ws, problem, graph, &all_paths, Some(&w_init));

    let mut added_any = false;
    let mut kept_w_init = w_refit[..k].to_vec();
    for (j, (_, cand, _)) in cands.into_iter().enumerate() {
        let row = &w_refit[k + j];
        let max_w = row.iter().copied().fold(0.0f64, f64::max);
        let min_w_keep = if cand.introns.is_empty() { 1.0 } else { 0.35 };
        if max_w >= min_w_keep {
            paths.push(cand);
            kept_w_init.push(row.clone());
            added_any = true;
        }
    }

    if !added_any {
        return;
    }

    *w = solve_irls_nnls_ws(ws, problem, graph, paths, Some(&kept_w_init));
    *j_cur = evaluate_objective_parts_ws(ws, problem, graph, paths, w).0;
    let new_k = paths.len();
    last_deltas.resize(new_k, 0.0);
    ws.index_paths(problem, graph, paths);
    let new_comps = compute_path_components(ws, new_k, problem.num_rows);
    let mut dirty_comps = vec![false; new_k];
    for i in k..new_k {
        if new_comps[i] < dirty_comps.len() {
            dirty_comps[new_comps[i]] = true;
        }
    }
    let mut sub_paths: Vec<FlowPath> = Vec::with_capacity(new_k);
    let mut sub_w_init: Vec<Vec<f64>> = Vec::with_capacity(new_k);
    for i in 0..new_k {
        if i < k && new_comps[i] < dirty_comps.len() && !dirty_comps[new_comps[i]] {
            continue;
        }
        sub_paths.clear();
        sub_w_init.clear();
        for (idx, p) in paths.iter().enumerate() {
            if idx != i {
                sub_paths.push(p.clone());
                sub_w_init.push(w[idx].clone());
            }
        }
        let j_minus_i = if sub_paths.is_empty() {
            evaluate_objective_parts_ws(ws, problem, graph, &[], &[]).0
        } else {
            let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_paths, Some(&sub_w_init));
            evaluate_objective_parts_ws(ws, problem, graph, &sub_paths, &sw).0
        };
        last_deltas[i] = *j_cur - j_minus_i;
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
        {
            keep_idx.push(i);
        }
    }
    if keep_idx.is_empty() {
        return Vec::new();
    }
    if keep_idx.len() < paths.len() {
        paths = keep_idx.iter().map(|&i| paths[i].clone()).collect();
        let w_sub: Vec<Vec<f64>> = keep_idx.iter().map(|&i| w[i].clone()).collect();
        w = solve_irls_nnls_ws(ws, problem, graph, &paths, Some(&w_sub));
    }

    // 2. Backward leave-one-out MDL pruning with connected-component delta caching
    let mut j_cur = evaluate_objective_parts_ws(ws, problem, graph, &paths, &w).0;
    let mut last_deltas = vec![0.0f64; paths.len()];
    let mut valid_delta = vec![false; paths.len()];
    let mut sub_paths: Vec<FlowPath> = Vec::with_capacity(paths.len());
    let mut sub_w_init: Vec<Vec<f64>> = Vec::with_capacity(paths.len());

    loop {
        if paths.is_empty() {
            return Vec::new();
        }
        let k = paths.len();
        let mut worst_idx: Option<usize> = None;
        let mut worst_excess = f64::NEG_INFINITY;
        last_deltas.resize(k, 0.0);
        valid_delta.resize(k, false);

        ws.index_paths(problem, graph, &paths);
        let comps = compute_path_components(ws, k, problem.num_rows);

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

        for i in 0..k {
            let protect_guide = is_protected_guide(&paths[i], &w[i], graph);
            let max_w = w[i].iter().copied().fold(0.0f64, f64::max);
            let protect_unique_splice = !protect_guide
                && max_w >= 0.25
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
                && (0..k).any(|l| {
                    l != i
                        && w[l].iter().any(|&v| v > 1e-4)
                        && (0..k).any(|r| {
                            r != i
                                && r != l
                                && w[r].iter().any(|&v| v > 1e-4)
                                && path_pair_splits_weak_internal(
                                    graph, &paths[i], &paths[l], &paths[r],
                                )
                        })
                });
            if protect_guide
                || protect_unique_splice
                || protect_unique_terminal
                || protect_weak_split
            {
                continue;
            }

            let delta = if valid_delta[i] {
                last_deltas[i]
            } else {
                sub_paths.clear();
                sub_w_init.clear();
                for (idx, p) in paths.iter().enumerate() {
                    if idx != i {
                        sub_paths.push(p.clone());
                        sub_w_init.push(w[idx].clone());
                    }
                }
                let j_minus_i = if sub_paths.is_empty() {
                    evaluate_objective_parts_ws(ws, problem, graph, &[], &[]).0
                } else {
                    let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_paths, Some(&sub_w_init));
                    evaluate_objective_parts_ws(ws, problem, graph, &sub_paths, &sw).0
                };
                let d = j_cur - j_minus_i;
                last_deltas[i] = d;
                valid_delta[i] = true;
                d
            };

            if delta > worst_excess {
                worst_excess = delta;
                worst_idx = Some(i);
            }
        }

        if worst_excess >= 0.0 {
            if let Some(rm) = worst_idx {
                let rm_comp = comps[rm];
                for j in 0..k {
                    if comps[j] == rm_comp {
                        valid_delta[j] = false;
                    }
                }
                paths.remove(rm);
                w.remove(rm);
                last_deltas.remove(rm);
                valid_delta.remove(rm);
                if paths.is_empty() {
                    return Vec::new();
                }
                w = solve_irls_nnls_ws(ws, problem, graph, &paths, Some(&w));
                j_cur = evaluate_objective_parts_ws(ws, problem, graph, &paths, &w).0;
                continue;
            }
        }
        break;
    }

    // Compute exact delta_mdl_on_removal for any protected paths skipped during the removal loop
    for i in 0..paths.len() {
        if !valid_delta[i] {
            sub_paths.clear();
            sub_w_init.clear();
            for (idx, p) in paths.iter().enumerate() {
                if idx != i {
                    sub_paths.push(p.clone());
                    sub_w_init.push(w[idx].clone());
                }
            }
            let j_minus_i = if sub_paths.is_empty() {
                evaluate_objective_parts_ws(ws, problem, graph, &[], &[]).0
            } else {
                let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_paths, Some(&sub_w_init));
                evaluate_objective_parts_ws(ws, problem, graph, &sub_paths, &sw).0
            };
            last_deltas[i] = j_cur - j_minus_i;
            valid_delta[i] = true;
        }
    }

    // 2a. Prune low-weight phasing-contradicting crossover chimeras (e.g. cov=0.20 noise crossover
    // whose splice edges are already 100% covered by two strongly phased parent isoforms)
    prune_phasing_contradicting_chimeras(
        problem,
        graph,
        ws,
        &mut paths,
        &mut w,
        &mut last_deltas,
        &mut j_cur,
    );

    // 2b. Bounded single-crossover rank-degeneracy expansion
    expand_rank_degenerate_crossovers(
        problem,
        graph,
        ws,
        &mut paths,
        &mut w,
        &mut last_deltas,
        &mut j_cur,
    );

    // Drop any path whose weights collapsed to 0 after pruning
    let mut active_paths: Vec<FlowPath> = Vec::with_capacity(paths.len());
    let mut active_w: Vec<Vec<f64>> = Vec::with_capacity(paths.len());
    let mut active_deltas: Vec<f64> = Vec::with_capacity(paths.len());
    let mut active_exons: Vec<Vec<(u32, u32)>> = Vec::with_capacity(paths.len());

    for (i, path) in paths.into_iter().enumerate() {
        let weights = w[i].clone();
        if !weights.iter().any(|&v| v > 1e-4) {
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
    }

    if active_paths.is_empty() {
        return Vec::new();
    }

    // 2c. Compute deterministic bubble safety & covariation identifiability certificates
    let certs =
        compute_identifiability_certs(problem, graph, ws, &active_paths, &active_w, solver_exact);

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
            if dn_tss != g_tss && dn.p_tss >= 0.5 && dn.weights.iter().any(|&v| v > 0.1) {
                alt_tss_per_guide[best_g_idx].push(dn_tss);
            }
            if dn_tes != g_tes && dn.p_tes >= 0.5 && dn.weights.iter().any(|&v| v > 0.1) {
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
                guide_meta.map(|g| g.reference_id.clone()),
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

    let (canon_tss, canon_tes) = tss_tes_coords(graph.strand, rep_start, rep_end);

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
        rep.exons.clone(),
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
    let default_rc = RnaCalibration::default();
    (0..w_sum.len()).any(|s| {
        polya_ctx.is_polya_like.get(s).copied().unwrap_or(false)
            && is_polya_sample_active(w_sum[s] as f32, calib.rna.get(s).unwrap_or(&default_rc))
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
                sup += c.support;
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
        let prob = sigmoid((llr - 1.5) as f32);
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
}
