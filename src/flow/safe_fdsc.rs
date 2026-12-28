//! Provably Safe, Identifiability-Aware Multi-Sample Flow Decomposition (`Safe-NMF-Flow`).
//!
//! Provides two core breakthroughs for Track C Pillar 2:
//! 1. **Exact Small/Medium-Locus FDSC Solver (`solve_exact_fdsc`):**
//!    For loci with `|V| <= 40` and bounded valid DAG path space (`<= 256` source-to-sink paths),
//!    enumerates valid subpath-consistent paths and performs exact low-cardinality subset selection
//!    plus 1-for-1 and 2-for-2 bubble-crossover swap refinement against the exact NB+MDL objective
//!    `\mathcal{J}(P, W)`, escaping greedy column-generation local optima.
//! 2. **Cross-Sample Covariation Rank & Bubble Safety Certification (`compute_identifiability_certs`):**
//!    Identifies alternative-splicing bubbles along every surviving transcript, certifies whether
//!    consecutive bubble pairings are uniquely resolved by direct read/long-read phasing OR
//!    non-degenerate multi-sample covariation rank (`\Delta NB_swap > \delta`), and computes
//!    safe-core flowtig coverage (`safe_core_frac`) and `IdentifiabilityCert`.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::flow::collapse::path_pair_splits_weak_internal;
use crate::flow::irls::{
    evaluate_objective_parts_indexed, evaluate_sub_nb_comp_ws, prepare_cert_base_ws,
    solve_irls_nnls_ws, FlowPath, FlowProblem, IrlsWorkspace,
};
use crate::flow::pricing::CsrGraph;
use crate::types::{EdgeKind, IdentifiabilityCert, SpliceGraph, Strand, MAX_LOCUS_PATHS_CAP};

pub const EXACT_FDSC_MAX_EXONS: usize = 40;
pub const EXACT_FDSC_MAX_PATHS: usize = 48;
pub const EXACT_FDSC_IRLS_BUDGET: usize = 32;
const IDENTIFIABILITY_SWAP_DELTA: f64 = 1.0;
const CERT_IRLS_BUDGET: usize = 48;

type ExactNextMove = Option<(Vec<usize>, Vec<Vec<f64>>, f64, f64)>;

/// Exact small/medium-locus FDSC solution returned when the locus falls within exact bounds.
#[derive(Clone, Debug)]
pub struct ExactFdscResult {
    pub paths: Vec<FlowPath>,
    pub weights: Vec<Vec<f64>>,
    pub objective: f64,
    pub nb_deviance: f64,
    pub irls_solves_used: usize,
}

/// Attempts exact FDSC basis selection on small/medium splice DAGs (`|V| <= 24` and bounded
/// valid path count `<= 48`) under a strict per-locus IRLS solve budget (`<= 32` solves).
/// Returns `None` on larger/complex loci so `solve_nmf_flow` seamlessly falls back to
/// multi-sample column generation.
pub fn solve_exact_fdsc(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    ws: &mut IrlsWorkspace,
    seed_paths: &[FlowPath],
) -> Option<ExactFdscResult> {
    let num_exons = graph.exons.len();
    if num_exons == 0 || num_exons > EXACT_FDSC_MAX_EXONS || problem.n_samples == 0 {
        return None;
    }

    let universe = enumerate_valid_universe(problem, graph, csr, seed_paths)?;
    if universe.is_empty() {
        return None;
    }

    let u_len = universe.len();
    let max_k = MAX_LOCUS_PATHS_CAP.min(4 * num_exons + 64).min(u_len);
    let mut irls_used = 0usize;

    // Fast pre-check: can any subset of `universe` possibly have a weak internal split?
    let locus_can_weak_split = num_exons >= 3
        && universe.iter().any(|p| {
            !p.is_guide_seeded
                && !p.nodes.is_empty()
                && ({
                    let fv = p.nodes[0];
                    let lv = *p.nodes.last().unwrap();
                    let p_s = match graph.strand {
                        Strand::Minus => graph.exons[fv].p_tes,
                        Strand::Plus | Strand::Unstranded => graph.exons[fv].p_tss,
                    };
                    let p_e = match graph.strand {
                        Strand::Minus => graph.exons[lv].p_tss,
                        Strand::Plus | Strand::Unstranded => graph.exons[lv].p_tes,
                    };
                    (fv > 0 && p_s < 0.55) || (lv + 1 < num_exons && p_e < 0.55)
                })
        });

    // Build deterministic edge-sequence -> universe index lookup
    let mut edge_to_uidx: HashMap<&[usize], usize> = HashMap::with_capacity(u_len);
    for (i, p) in universe.iter().enumerate() {
        edge_to_uidx.insert(p.edges.as_slice(), i);
    }

    // Solve 1 full-universe IRLS-NNLS screen (`u_len <= 48` -> tiny Gram matrix!)
    let screen_w = solve_irls_nnls_ws(ws, problem, graph, &universe, None);
    let (screen_j, screen_nb) = evaluate_objective_parts_indexed(ws, problem, &universe, &screen_w);
    irls_used += 1;

    if u_len == 1 {
        return Some(ExactFdscResult {
            paths: universe,
            weights: screen_w,
            objective: screen_j,
            nb_deviance: screen_nb,
            irls_solves_used: irls_used,
        });
    }

    let mut full_max_w = vec![0.0f64; u_len];
    for (i, row) in screen_w.iter().enumerate() {
        full_max_w[i] = row.iter().copied().fold(0.0f64, f64::max);
    }

    // Expressed -G guides are protected so exact FDSC never strips valid reference guides
    let required_guides: Vec<usize> = (0..u_len)
        .filter(|&i| {
            let p = &universe[i];
            if !p.is_guide_seeded {
                return false;
            }
            let splices_ok = p.edges.iter().all(|&eid| {
                let e = &graph.edges[eid];
                e.kind != EdgeKind::Splice || e.cov_per_sample.iter().sum::<f32>() >= 1.0
            });
            let min_exon_cov = p
                .nodes
                .iter()
                .map(|&nid| graph.exons[nid].cov_per_sample.iter().sum::<f32>())
                .fold(f32::INFINITY, f32::min);
            splices_ok && (full_max_w[i] >= 0.25 || min_exon_cov >= 1.0)
        })
        .collect();
    let mut is_req_guide = vec![false; u_len];
    for &gi in &required_guides {
        is_req_guide[gi] = true;
    }

    let mut best_idxs: Vec<usize> = Vec::new();
    let mut best_w: Vec<Vec<f64>> = Vec::new();
    let mut best_j = f64::INFINITY;
    let mut best_nb = f64::INFINITY;

    let try_subset = |idxs: &[usize],
                      best_idxs: &mut Vec<usize>,
                      best_w: &mut Vec<Vec<f64>>,
                      best_j: &mut f64,
                      best_nb: &mut f64,
                      irls_used: &mut usize,
                      ws: &mut IrlsWorkspace| {
        if *irls_used >= EXACT_FDSC_IRLS_BUDGET || idxs.is_empty() || idxs.len() > max_k {
            return;
        }
        if locus_can_weak_split && subset_has_forbidden_weak_split(graph, &universe, idxs) {
            return;
        }
        let trial_paths: Vec<FlowPath> = idxs.iter().map(|&i| universe[i].clone()).collect();
        let trial_w = solve_irls_nnls_ws(ws, problem, graph, &trial_paths, None);
        let (tj, tnb) = evaluate_objective_parts_indexed(ws, problem, &trial_paths, &trial_w);
        *irls_used += 1;
        if tj < *best_j - 1e-6
            || ((tj - *best_j).abs() <= 1e-6 && idxs.len() < best_idxs.len())
            || ((tj - *best_j).abs() <= 1e-6
                && idxs.len() == best_idxs.len()
                && idxs < best_idxs.as_slice())
        {
            *best_idxs = idxs.to_vec();
            *best_w = trial_w;
            *best_j = tj;
            *best_nb = tnb;
        }
    };

    // Candidate 1: Fast budgeted backward MDL-pruned active set from full-universe IRLS
    // (tests at most the 3 lowest-weight non-guide paths per round, capped at budget 12)
    {
        let mut active: Vec<usize> = (0..u_len)
            .filter(|&i| is_req_guide[i] || full_max_w[i] > 1e-3)
            .collect();
        if active.is_empty() {
            active.push(0);
        }
        if active.len() > max_k {
            active.sort_by(|&a, &b| {
                is_req_guide[b]
                    .cmp(&is_req_guide[a])
                    .then_with(|| full_max_w[b].total_cmp(&full_max_w[a]))
                    .then_with(|| a.cmp(&b))
            });
            active.truncate(max_k);
            active.sort_unstable();
        }

        let (mut cur_paths, mut cur_w, mut cur_j, mut cur_nb) = if active.len() == u_len {
            (universe.clone(), screen_w.clone(), screen_j, screen_nb)
        } else {
            let p: Vec<FlowPath> = active.iter().map(|&i| universe[i].clone()).collect();
            let w_init: Vec<Vec<f64>> = active.iter().map(|&i| screen_w[i].clone()).collect();
            let w = solve_irls_nnls_ws(ws, problem, graph, &p, Some(&w_init));
            let (j, nb) = evaluate_objective_parts_indexed(ws, problem, &p, &w);
            irls_used += 1;
            (p, w, j, nb)
        };

        let prune_budget_cap = if u_len <= 6 { 10 } else { 14 };
        loop {
            if active.len() <= 1 || irls_used >= prune_budget_cap {
                break;
            }
            // Sort removable positions by ascending max_w (lowest-weight candidates first)
            let mut rm_cands: Vec<(f64, usize)> = (0..active.len())
                .filter(|&pos| !is_req_guide[active[pos]])
                .map(|pos| {
                    let mw = cur_w[pos].iter().copied().fold(0.0f64, f64::max);
                    (mw, pos)
                })
                .collect();
            rm_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            rm_cands.truncate(3);

            let mut best_rm: Option<(usize, f64, f64, Vec<Vec<f64>>)> = None;
            for &(_, pos) in &rm_cands {
                if irls_used >= prune_budget_cap {
                    break;
                }
                let mut sub_idx = Vec::with_capacity(active.len() - 1);
                let mut sub_p = Vec::with_capacity(active.len() - 1);
                let mut sub_wi = Vec::with_capacity(active.len() - 1);
                for (j, &u_i) in active.iter().enumerate() {
                    if j != pos {
                        sub_idx.push(u_i);
                        sub_p.push(cur_paths[j].clone());
                        sub_wi.push(cur_w[j].clone());
                    }
                }
                if locus_can_weak_split
                    && subset_has_forbidden_weak_split(graph, &universe, &sub_idx)
                {
                    continue;
                }
                let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_p, Some(&sub_wi));
                let (sj, snb) = evaluate_objective_parts_indexed(ws, problem, &sub_p, &sw);
                irls_used += 1;
                if sj < cur_j - 1e-6 && best_rm.as_ref().map(|b| sj < b.1).unwrap_or(true) {
                    best_rm = Some((pos, sj, snb, sw));
                }
            }
            if let Some((rm_pos, new_j, new_nb, new_w)) = best_rm {
                active.remove(rm_pos);
                cur_paths.remove(rm_pos);
                cur_w = new_w;
                cur_j = new_j;
                cur_nb = new_nb;
            } else {
                break;
            }
        }

        if !locus_can_weak_split || !subset_has_forbidden_weak_split(graph, &universe, &active) {
            best_idxs = active;
            best_w = cur_w;
            best_j = cur_j;
            best_nb = cur_nb;
        }
    }

    // Candidate 2: Exact Low-Cardinality Subset Search (bounded by remaining IRLS budget!)
    // - For u_len <= 6 (including all 2-bubble loci u_len == 4): exhaustive k = 1..=3!
    // - For 7 <= u_len <= 16: exact k = 1..=2 over top-6 ranked paths (at most 21 solves, capped by budget).
    // - For u_len > 16: skip exhaustive DFS and rely on full-universe + targeted crossover swaps.
    if u_len <= 16 && irls_used < EXACT_FDSC_IRLS_BUDGET {
        let mut pool: Vec<usize> = (0..u_len).filter(|&i| !is_req_guide[i]).collect();
        let pool_cap = if u_len <= 6 { 6 } else { 5 };
        if pool.len() > pool_cap {
            pool.sort_by(|&a, &b| {
                full_max_w[b]
                    .total_cmp(&full_max_w[a])
                    .then_with(|| {
                        path_min_edge_cov(graph, &universe[b])
                            .total_cmp(&path_min_edge_cov(graph, &universe[a]))
                    })
                    .then_with(|| a.cmp(&b))
            });
            pool.truncate(pool_cap);
            pool.sort_unstable();
        }
        let m = pool.len();
        let max_exact_card = if m <= 4 { m.min(3) } else { m.min(2) };

        let base_pen_min: f64 = required_guides
            .iter()
            .map(|&i| universe[i].pen_end + 0.35 * universe[i].struct_mdl)
            .sum();

        if !required_guides.is_empty() {
            try_subset(
                &required_guides,
                &mut best_idxs,
                &mut best_w,
                &mut best_j,
                &mut best_nb,
                &mut irls_used,
                ws,
            );
        }

        let dfs_budget_cap = if u_len <= 6 {
            EXACT_FDSC_IRLS_BUDGET
        } else {
            EXACT_FDSC_IRLS_BUDGET.saturating_sub(6)
        };
        let mut chosen = Vec::with_capacity(required_guides.len() + max_exact_card);
        let mut bound_j = best_j;
        for target_k in 1..=max_exact_card {
            if irls_used >= dfs_budget_cap {
                break;
            }
            chosen.clear();
            chosen.extend_from_slice(&required_guides);
            exact_subset_dfs(
                0,
                target_k,
                &pool,
                &universe,
                base_pen_min,
                0.0,
                &mut chosen,
                &mut bound_j,
                &mut irls_used,
                dfs_budget_cap,
                &mut |sub, used| {
                    let mut sorted_sub = sub.to_vec();
                    sorted_sub.sort_unstable();
                    try_subset(
                        &sorted_sub,
                        &mut best_idxs,
                        &mut best_w,
                        &mut best_j,
                        &mut best_nb,
                        used,
                        ws,
                    );
                    best_j
                },
            );
        }
    }

    // Fallback if all subsets had weak splits: accept full-universe active set directly
    if best_idxs.is_empty() {
        let mut active: Vec<usize> = (0..u_len)
            .filter(|&i| is_req_guide[i] || full_max_w[i] > 1e-3)
            .collect();
        if active.is_empty() {
            active.push(0);
        }
        active.truncate(max_k);
        let p: Vec<FlowPath> = active.iter().map(|&i| universe[i].clone()).collect();
        let w = solve_irls_nnls_ws(ws, problem, graph, &p, None);
        let (j, nb) = evaluate_objective_parts_indexed(ws, problem, &p, &w);
        irls_used += 1;
        best_idxs = active;
        best_w = w;
        best_j = j;
        best_nb = nb;
    }

    // Candidate 3: Strictly Budgeted Local Refinement (capped at 4 iters & EXACT_FDSC_IRLS_BUDGET):
    // Prioritize targeted 2-for-2 bubble-crossover swaps (escaping chimera traps), then top-4 additions/swaps.
    let mut in_best = vec![false; u_len];
    for &i in &best_idxs {
        in_best[i] = true;
    }

    for _iter in 0..4 {
        if irls_used >= EXACT_FDSC_IRLS_BUDGET {
            break;
        }
        let mut improved = false;
        let mut next_move: ExactNextMove = None;
        let cur_paths: Vec<FlowPath> = best_idxs.iter().map(|&i| universe[i].clone()).collect();

        // 3a. Exact 2-for-2 bubble-crossover swap refinement FIRST (highest value per IRLS call!)
        if best_idxs.len() >= 2 && best_idxs.len() <= 12 && irls_used < EXACT_FDSC_IRLS_BUDGET {
            let mut tested_pairs: HashSet<(usize, usize, usize, usize)> = HashSet::new();
            'swap22: for pos_a in 0..best_idxs.len() {
                if is_req_guide[best_idxs[pos_a]] {
                    continue;
                }
                let pa = &cur_paths[pos_a];
                for pos_b in (pos_a + 1)..best_idxs.len() {
                    if is_req_guide[best_idxs[pos_b]] {
                        continue;
                    }
                    let pb = &cur_paths[pos_b];
                    for idx_a in 1..pa.nodes.len().saturating_sub(1) {
                        let v = pa.nodes[idx_a];
                        for idx_b in 1..pb.nodes.len().saturating_sub(1) {
                            if pb.nodes[idx_b] != v {
                                continue;
                            }
                            if irls_used >= EXACT_FDSC_IRLS_BUDGET {
                                break 'swap22;
                            }
                            let mut c1_edges =
                                Vec::with_capacity(idx_a + 1 + pb.edges.len() - (idx_b + 1));
                            c1_edges.extend_from_slice(&pa.edges[..=idx_a]);
                            c1_edges.extend_from_slice(&pb.edges[idx_b + 1..]);

                            let mut c2_edges =
                                Vec::with_capacity(idx_b + 1 + pa.edges.len() - (idx_a + 1));
                            c2_edges.extend_from_slice(&pb.edges[..=idx_b]);
                            c2_edges.extend_from_slice(&pa.edges[idx_a + 1..]);

                            let (Some(&u1), Some(&u2)) = (
                                edge_to_uidx.get(c1_edges.as_slice()),
                                edge_to_uidx.get(c2_edges.as_slice()),
                            ) else {
                                continue;
                            };
                            if u1 == u2
                                || (u1 == best_idxs[pos_a] && u2 == best_idxs[pos_b])
                                || (u1 == best_idxs[pos_b] && u2 == best_idxs[pos_a])
                            {
                                continue;
                            }
                            let (c_lo, c_hi) = if u1 < u2 { (u1, u2) } else { (u2, u1) };
                            if !tested_pairs.insert((pos_a, pos_b, c_lo, c_hi)) {
                                continue;
                            }

                            let mut sub_idx = Vec::with_capacity(best_idxs.len());
                            let mut sub_p = Vec::with_capacity(best_idxs.len());
                            for (j, &u_i) in best_idxs.iter().enumerate() {
                                if j != pos_a && j != pos_b {
                                    sub_idx.push(u_i);
                                    sub_p.push(cur_paths[j].clone());
                                }
                            }
                            if !sub_idx.contains(&c_lo) {
                                sub_idx.push(c_lo);
                                sub_p.push(universe[c_lo].clone());
                            }
                            if !sub_idx.contains(&c_hi) {
                                sub_idx.push(c_hi);
                                sub_p.push(universe[c_hi].clone());
                            }
                            if locus_can_weak_split
                                && subset_has_forbidden_weak_split(graph, &universe, &sub_idx)
                            {
                                continue;
                            }
                            let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_p, None);
                            let (sj, snb) =
                                evaluate_objective_parts_indexed(ws, problem, &sub_p, &sw);
                            irls_used += 1;
                            if sj < best_j - 1e-6
                                && next_move.as_ref().map(|m| sj < m.2).unwrap_or(true)
                            {
                                next_move = Some((sub_idx, sw, sj, snb));
                            }
                        }
                    }
                }
            }
        }

        // 3b. Top-3 lowest-weight single removals
        if next_move.is_none() && best_idxs.len() > 1 && irls_used < EXACT_FDSC_IRLS_BUDGET {
            let mut rm_cands: Vec<(f64, usize)> = (0..best_idxs.len())
                .filter(|&pos| !is_req_guide[best_idxs[pos]])
                .map(|pos| (best_w[pos].iter().copied().fold(0.0f64, f64::max), pos))
                .collect();
            rm_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            rm_cands.truncate(3);

            for &(_, pos) in &rm_cands {
                if irls_used >= EXACT_FDSC_IRLS_BUDGET {
                    break;
                }
                let mut sub_idx = Vec::with_capacity(best_idxs.len() - 1);
                let mut sub_p = Vec::with_capacity(best_idxs.len() - 1);
                let mut sub_wi = Vec::with_capacity(best_idxs.len() - 1);
                for (j, &u_i) in best_idxs.iter().enumerate() {
                    if j != pos {
                        sub_idx.push(u_i);
                        sub_p.push(cur_paths[j].clone());
                        sub_wi.push(best_w[j].clone());
                    }
                }
                if locus_can_weak_split
                    && subset_has_forbidden_weak_split(graph, &universe, &sub_idx)
                {
                    continue;
                }
                let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_p, Some(&sub_wi));
                let (sj, snb) = evaluate_objective_parts_indexed(ws, problem, &sub_p, &sw);
                irls_used += 1;
                if sj < best_j - 1e-6 && next_move.as_ref().map(|m| sj < m.2).unwrap_or(true) {
                    next_move = Some((sub_idx, sw, sj, snb));
                }
            }
        }

        // 3c. Top-4 single additions from U \ best
        let mut add_pool: Vec<usize> = (0..u_len).filter(|&i| !in_best[i]).collect();
        if add_pool.len() > 4 {
            add_pool.sort_by(|&a, &b| {
                full_max_w[b]
                    .total_cmp(&full_max_w[a])
                    .then_with(|| {
                        path_min_edge_cov(graph, &universe[b])
                            .total_cmp(&path_min_edge_cov(graph, &universe[a]))
                    })
                    .then_with(|| a.cmp(&b))
            });
            add_pool.truncate(4);
        }

        if next_move.is_none() && best_idxs.len() < max_k && irls_used < EXACT_FDSC_IRLS_BUDGET {
            for &cand_i in &add_pool {
                if irls_used >= EXACT_FDSC_IRLS_BUDGET {
                    break;
                }
                let mut sub_idx = best_idxs.clone();
                sub_idx.push(cand_i);
                if locus_can_weak_split
                    && subset_has_forbidden_weak_split(graph, &universe, &sub_idx)
                {
                    continue;
                }
                let mut sub_p = cur_paths.clone();
                sub_p.push(universe[cand_i].clone());
                let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_p, Some(&best_w));
                let (sj, snb) = evaluate_objective_parts_indexed(ws, problem, &sub_p, &sw);
                irls_used += 1;
                if sj < best_j - 1e-6 && next_move.as_ref().map(|m| sj < m.2).unwrap_or(true) {
                    next_move = Some((sub_idx, sw, sj, snb));
                }
            }
        }

        // 3d. Targeted 1-for-1 swaps (at most 2 lowest-weight x 3 top additions)
        if next_move.is_none()
            && best_idxs.len() <= 12
            && !add_pool.is_empty()
            && irls_used < EXACT_FDSC_IRLS_BUDGET
        {
            let mut rm_cands: Vec<(f64, usize)> = (0..best_idxs.len())
                .filter(|&pos| !is_req_guide[best_idxs[pos]])
                .map(|pos| (best_w[pos].iter().copied().fold(0.0f64, f64::max), pos))
                .collect();
            rm_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            rm_cands.truncate(2);
            let swap_add_cap = add_pool.len().min(3);

            'swap11: for &(_, pos) in &rm_cands {
                for &cand_i in &add_pool[..swap_add_cap] {
                    if irls_used >= EXACT_FDSC_IRLS_BUDGET {
                        break 'swap11;
                    }
                    let mut sub_idx = Vec::with_capacity(best_idxs.len());
                    let mut sub_p = Vec::with_capacity(best_idxs.len());
                    let mut sub_wi = Vec::with_capacity(best_idxs.len() - 1);
                    for (j, &u_i) in best_idxs.iter().enumerate() {
                        if j != pos {
                            sub_idx.push(u_i);
                            sub_p.push(cur_paths[j].clone());
                            sub_wi.push(best_w[j].clone());
                        }
                    }
                    sub_idx.push(cand_i);
                    sub_p.push(universe[cand_i].clone());
                    if locus_can_weak_split
                        && subset_has_forbidden_weak_split(graph, &universe, &sub_idx)
                    {
                        continue;
                    }
                    let sw = solve_irls_nnls_ws(ws, problem, graph, &sub_p, Some(&sub_wi));
                    let (sj, snb) = evaluate_objective_parts_indexed(ws, problem, &sub_p, &sw);
                    irls_used += 1;
                    if sj < best_j - 1e-6 && next_move.as_ref().map(|m| sj < m.2).unwrap_or(true) {
                        next_move = Some((sub_idx, sw, sj, snb));
                    }
                }
            }
        }

        if let Some((new_idx, new_w, new_j, new_nb)) = next_move {
            for &i in &best_idxs {
                in_best[i] = false;
            }
            best_idxs = new_idx;
            for &i in &best_idxs {
                in_best[i] = true;
            }
            best_w = new_w;
            best_j = new_j;
            best_nb = new_nb;
            improved = true;
        }
        if !improved {
            break;
        }
    }

    // Reorder best_idxs deterministically (preserving alignment with best_w)
    let mut order: Vec<usize> = (0..best_idxs.len()).collect();
    order.sort_by_key(|&k| best_idxs[k]);
    let final_paths: Vec<FlowPath> = order
        .iter()
        .map(|&k| universe[best_idxs[k]].clone())
        .collect();
    let final_w: Vec<Vec<f64>> = order.iter().map(|&k| best_w[k].clone()).collect();

    Some(ExactFdscResult {
        paths: final_paths,
        weights: final_w,
        objective: best_j,
        nb_deviance: best_nb,
        irls_solves_used: irls_used,
    })
}

#[allow(clippy::too_many_arguments)]
fn exact_subset_dfs<F: FnMut(&[usize], &mut usize) -> f64>(
    start: usize,
    rem: usize,
    pool: &[usize],
    universe: &[FlowPath],
    cur_pen_min: f64,
    nb_floor: f64,
    chosen: &mut Vec<usize>,
    bound_j: &mut f64,
    irls_used: &mut usize,
    irls_cap: usize,
    visit: &mut F,
) {
    if *irls_used >= irls_cap || cur_pen_min + nb_floor >= *bound_j + 1e-6 {
        return;
    }
    if rem == 0 {
        *bound_j = visit(chosen, irls_used);
        return;
    }
    let m = pool.len();
    if start + rem > m {
        return;
    }
    for i in start..=(m - rem) {
        if *irls_used >= irls_cap {
            return;
        }
        let u_idx = pool[i];
        let p_pen = universe[u_idx].pen_end + 0.35 * universe[u_idx].struct_mdl;
        if cur_pen_min + p_pen + nb_floor >= *bound_j + 1e-6 {
            continue;
        }
        chosen.push(u_idx);
        exact_subset_dfs(
            i + 1,
            rem - 1,
            pool,
            universe,
            cur_pen_min + p_pen,
            nb_floor,
            chosen,
            bound_j,
            irls_used,
            irls_cap,
            visit,
        );
        chosen.pop();
    }
}

fn path_min_edge_cov(graph: &SpliceGraph, path: &FlowPath) -> f64 {
    if path.edges.len() <= 2 {
        return path
            .nodes
            .iter()
            .map(|&nid| {
                graph.exons[nid]
                    .cov_per_sample
                    .iter()
                    .map(|&c| c.max(0.0) as f64)
                    .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
    }
    path.edges[1..path.edges.len() - 1]
        .iter()
        .map(|&eid| {
            graph.edges[eid]
                .cov_per_sample
                .iter()
                .map(|&c| c.max(0.0) as f64)
                .sum::<f64>()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Returns `true` iff `subset_idxs` contains a non-guide pair `(a, b)` that splits some
/// full-length path `full in universe \ subset` across a weak internal boundary.
fn subset_has_forbidden_weak_split(
    graph: &SpliceGraph,
    universe: &[FlowPath],
    subset_idxs: &[usize],
) -> bool {
    if subset_idxs.len() < 2 || graph.exons.len() < 3 {
        return false;
    }
    // Fast-path check: only possible if some non-guide path in subset starts or ends internally
    // with weak boundary evidence (p < 0.55).
    let mut has_weak_internal_endpoint = false;
    for &idx in subset_idxs {
        let p = &universe[idx];
        if p.is_guide_seeded || p.nodes.is_empty() {
            continue;
        }
        let fv = *p.nodes.first().unwrap();
        let lv = *p.nodes.last().unwrap();
        let p_start = match graph.strand {
            Strand::Minus => graph.exons[fv].p_tes,
            Strand::Plus | Strand::Unstranded => graph.exons[fv].p_tss,
        };
        let p_end = match graph.strand {
            Strand::Minus => graph.exons[lv].p_tss,
            Strand::Plus | Strand::Unstranded => graph.exons[lv].p_tes,
        };
        if (fv > 0 && p_start < 0.55) || (lv + 1 < graph.exons.len() && p_end < 0.55) {
            has_weak_internal_endpoint = true;
            break;
        }
    }
    if !has_weak_internal_endpoint {
        return false;
    }

    for (u_idx, full) in universe.iter().enumerate() {
        if full.introns.is_empty() || full.nodes.len() < 3 || subset_idxs.contains(&u_idx) {
            continue;
        }
        for (a_pos, &ai) in subset_idxs.iter().enumerate() {
            for &bi in &subset_idxs[(a_pos + 1)..] {
                if path_pair_splits_weak_internal(graph, full, &universe[ai], &universe[bi]) {
                    return true;
                }
            }
        }
    }
    false
}

/// Enumerates all valid source-to-sink paths in the DAG when bounded by `EXACT_FDSC_MAX_PATHS`.
fn enumerate_valid_universe(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    csr: &CsrGraph,
    seed_paths: &[FlowPath],
) -> Option<Vec<FlowPath>> {
    let num_exons = graph.exons.len();
    let num_edges = graph.edges.len();

    let mut seed_edge_used = vec![false; num_edges];
    let mut seed_start_node = vec![false; num_exons];
    let mut seed_end_node = vec![false; num_exons];
    for p in seed_paths {
        for &eid in &p.edges {
            if eid < num_edges {
                seed_edge_used[eid] = true;
            }
        }
        if let Some(&fv) = p.nodes.first() {
            if fv < num_exons {
                seed_start_node[fv] = true;
            }
        }
        if let Some(&lv) = p.nodes.last() {
            if lv < num_exons {
                seed_end_node[lv] = true;
            }
        }
    }

    // Pass 1: All active edges (cov > 0 or used by seed/guide)
    let mut allowed = vec![false; num_edges];
    for e in &graph.edges {
        let ok = match e.kind {
            EdgeKind::SourceToExon => {
                e.to < num_exons && (csr.exon_cov_sum[e.to] > 0.0 || seed_edge_used[e.id])
            }
            EdgeKind::ExonToSink => {
                e.from < num_exons && (csr.exon_cov_sum[e.from] > 0.0 || seed_edge_used[e.id])
            }
            EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron => {
                e.from < num_exons
                    && e.to < num_exons
                    && e.from < e.to
                    && (e.cov_per_sample.iter().any(|&c| c > 0.0) || seed_edge_used[e.id])
            }
        };
        allowed[e.id] = ok;
    }

    let mut edge_seqs: Option<Vec<Vec<usize>>> = None;
    let cnt1 = count_dag_paths(graph, problem, &allowed);
    if cnt1 > 0 && cnt1 <= EXACT_FDSC_MAX_PATHS {
        edge_seqs = enumerate_dag_paths(graph, problem, &allowed, None, EXACT_FDSC_MAX_PATHS);
    } else if cnt1 > EXACT_FDSC_MAX_PATHS {
        // Pass 2: Prune weak internal SourceToExon / ExonToSink cuts and heavily dominated parallel RI edges
        let mut allowed_pruned = allowed.clone();
        let mut parallel_splice_cov: HashMap<(usize, usize), f64> = HashMap::new();
        for e in &graph.edges {
            if e.kind == EdgeKind::Splice {
                let c: f64 = e.cov_per_sample.iter().map(|&v| v.max(0.0) as f64).sum();
                let ent = parallel_splice_cov.entry((e.from, e.to)).or_insert(0.0);
                *ent = ent.max(c);
            }
        }
        for e in &graph.edges {
            if !allowed_pruned[e.id] || seed_edge_used[e.id] {
                continue;
            }
            match e.kind {
                EdgeKind::SourceToExon => {
                    let v = e.to;
                    let genuine_start = csr.in_non_src_deg[v] == 0
                        || csr.node_p_start[v] >= 0.45
                        || csr.min_in_frac[v] <= 0.65
                        || seed_start_node[v];
                    if !genuine_start {
                        allowed_pruned[e.id] = false;
                    }
                }
                EdgeKind::ExonToSink => {
                    let v = e.from;
                    let genuine_end = csr.out_non_snk_deg[v] == 0
                        || csr.node_p_end[v] >= 0.45
                        || csr.min_out_frac[v] <= 0.65
                        || seed_end_node[v];
                    if !genuine_end {
                        allowed_pruned[e.id] = false;
                    }
                }
                EdgeKind::RetainedIntron => {
                    let ri_c: f64 = e.cov_per_sample.iter().map(|&v| v.max(0.0) as f64).sum();
                    if let Some(&sp_c) = parallel_splice_cov.get(&(e.from, e.to)) {
                        if sp_c >= 4.0 * ri_c.max(1.0) {
                            allowed_pruned[e.id] = false;
                        }
                    }
                }
                _ => {}
            }
        }

        let cnt2 = count_dag_paths(graph, problem, &allowed_pruned);
        if cnt2 > 0 && cnt2 <= EXACT_FDSC_MAX_PATHS {
            edge_seqs =
                enumerate_dag_paths(graph, problem, &allowed_pruned, None, EXACT_FDSC_MAX_PATHS);
        } else if cnt2 > EXACT_FDSC_MAX_PATHS {
            // Pass 3: Hard long-read subpath constraint pruning during bounded DFS
            let has_lr = graph.phased_subpaths.iter().any(|q| q.is_long_read);
            if has_lr {
                edge_seqs = enumerate_dag_paths(
                    graph,
                    problem,
                    &allowed_pruned,
                    Some(csr),
                    EXACT_FDSC_MAX_PATHS,
                );
            }
        }
    }

    let mut raw_seqs = edge_seqs?;
    // Always merge in seed_paths (guides + mapped long-read seeds), preserving guide metadata
    let mut seed_meta: HashMap<Vec<usize>, (bool, Option<usize>)> = HashMap::new();
    let mut seen: HashSet<Vec<usize>> = raw_seqs.iter().cloned().collect();
    for sp in seed_paths {
        if sp.is_guide_seeded {
            seed_meta.insert(sp.edges.clone(), (true, sp.guide_idx));
        }
        if seen.insert(sp.edges.clone()) {
            raw_seqs.push(sp.edges.clone());
        }
    }
    raw_seqs.sort();

    let mut universe = Vec::with_capacity(raw_seqs.len());
    for seq in raw_seqs {
        let (is_g, g_idx) = seed_meta.get(&seq).copied().unwrap_or((false, None));
        if let Some(fp) = problem.build_flow_path(graph, seq, is_g, g_idx) {
            universe.push(fp);
        }
    }
    Some(universe)
}

fn count_dag_paths(graph: &SpliceGraph, problem: &FlowProblem, allowed: &[bool]) -> usize {
    let num_exons = graph.exons.len();
    let cap = EXACT_FDSC_MAX_PATHS + 1;
    let mut dp = vec![0usize; num_exons];

    for v in (0..num_exons).rev() {
        let mut total = 0usize;
        for &eid in &problem.out_edges[v] {
            if !allowed[eid] {
                continue;
            }
            let e = &graph.edges[eid];
            let add = if e.kind == EdgeKind::ExonToSink {
                1
            } else if e.to > v && e.to < num_exons {
                dp[e.to]
            } else {
                0
            };
            total = total.saturating_add(add).min(cap);
        }
        dp[v] = total;
    }

    let mut src_total = 0usize;
    for &eid in &problem.out_edges[graph.source_node] {
        if !allowed[eid] {
            continue;
        }
        let v = graph.edges[eid].to;
        if v < num_exons {
            src_total = src_total.saturating_add(dp[v]).min(cap);
        }
    }
    src_total
}

fn enumerate_dag_paths(
    graph: &SpliceGraph,
    problem: &FlowProblem,
    allowed: &[bool],
    hard_lr_csr: Option<&CsrGraph>,
    cap: usize,
) -> Option<Vec<Vec<usize>>> {
    let num_exons = graph.exons.len();
    let mut results: Vec<Vec<usize>> = Vec::new();
    let mut cur_edges: Vec<usize> = Vec::with_capacity(num_exons + 2);
    let mut overflow = false;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        v: usize,
        graph: &SpliceGraph,
        problem: &FlowProblem,
        allowed: &[bool],
        hard_lr_csr: Option<&CsrGraph>,
        cap: usize,
        cur_edges: &mut Vec<usize>,
        results: &mut Vec<Vec<usize>>,
        overflow: &mut bool,
    ) {
        if *overflow {
            return;
        }
        let num_exons = graph.exons.len();
        for &eid in &problem.out_edges[v] {
            if !allowed[eid] {
                continue;
            }
            let e = &graph.edges[eid];
            if e.kind == EdgeKind::ExonToSink {
                cur_edges.push(eid);
                results.push(cur_edges.clone());
                cur_edges.pop();
                if results.len() > cap {
                    *overflow = true;
                    return;
                }
            } else if e.to > v && e.to < num_exons {
                if let Some(csr) = hard_lr_csr {
                    if e.kind != EdgeKind::Contiguous
                        && violates_hard_long_read(graph, csr, v, eid, cur_edges)
                    {
                        continue;
                    }
                }
                cur_edges.push(eid);
                dfs(
                    e.to,
                    graph,
                    problem,
                    allowed,
                    hard_lr_csr,
                    cap,
                    cur_edges,
                    results,
                    overflow,
                );
                cur_edges.pop();
                if *overflow {
                    return;
                }
            }
        }
    }

    for &src_eid in &problem.out_edges[graph.source_node] {
        if !allowed[src_eid] {
            continue;
        }
        let v = graph.edges[src_eid].to;
        if v >= num_exons {
            continue;
        }
        cur_edges.clear();
        cur_edges.push(src_eid);
        dfs(
            v,
            graph,
            problem,
            allowed,
            hard_lr_csr,
            cap,
            &mut cur_edges,
            &mut results,
            &mut overflow,
        );
        if overflow {
            return None;
        }
    }

    if results.len() <= cap {
        Some(results)
    } else {
        None
    }
}

fn violates_hard_long_read(
    graph: &SpliceGraph,
    csr: &CsrGraph,
    v: usize,
    eid: usize,
    cur_edges: &[usize],
) -> bool {
    let n = csr.n_samples;
    for c in &csr.phased_commit_at_node[v] {
        if !c.is_long_read || c.expected_out_eid == eid {
            continue;
        }
        if !cur_edges.contains(&c.anchor_eid) {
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
        // Only hard-prune when expected_out_eid is expressed in EVERY sample where eid is expressed
        // (preserving 1-of-N tissue-specific isoforms!).
        let mut all_samples_covered = true;
        for s in 0..n {
            let cov_eid = graph.edges[eid]
                .cov_per_sample
                .get(s)
                .copied()
                .unwrap_or(0.0);
            let cov_exp = graph.edges[c.expected_out_eid]
                .cov_per_sample
                .get(s)
                .copied()
                .unwrap_or(0.0);
            if cov_eid >= 1.0 && cov_exp < 0.5 {
                all_samples_covered = false;
                break;
            }
        }
        if all_samples_covered {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Cross-Sample Covariation Rank & Bubble Safety Certification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct PathBubble {
    /// Start position in `ext_nodes = [Src, nodes[0], ..., nodes[L-1], Snk]`
    start_pos: usize,
    /// End position in `ext_nodes`
    end_pos: usize,
}

/// Computes deterministic mathematical safety & bubble identifiability certificates
/// (`IdentifiabilityCert`) for every surviving path in `(paths, w)`.
pub fn compute_identifiability_certs(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut IrlsWorkspace,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    solver_exact: bool,
) -> Vec<IdentifiabilityCert> {
    let k = paths.len();
    if k == 0 {
        return Vec::new();
    }

    let num_exons = graph.exons.len();
    let num_nodes_total = problem.out_edges.len();
    let n = problem.n_samples;

    // 1. Build active DAG adjacency (edges traversed by surviving paths OR active internal edges >= 1.0)
    let mut edge_active = vec![false; graph.edges.len()];
    let mut surviving_uses_edge = vec![false; graph.edges.len()];
    for (i, p) in paths.iter().enumerate() {
        let active_p = w
            .get(i)
            .map(|r| r.iter().any(|&v| v > 1e-4))
            .unwrap_or(false);
        if !active_p {
            continue;
        }
        for &eid in &p.edges {
            if eid < edge_active.len() {
                edge_active[eid] = true;
                surviving_uses_edge[eid] = true;
            }
        }
    }
    for e in &graph.edges {
        if matches!(
            e.kind,
            EdgeKind::Splice | EdgeKind::RetainedIntron | EdgeKind::Contiguous
        ) && e.cov_per_sample.iter().sum::<f32>() >= 1.0
        {
            edge_active[e.id] = true;
        }
    }

    let mut active_out: Vec<Vec<usize>> = vec![Vec::new(); num_nodes_total];
    for e in &graph.edges {
        if edge_active[e.id] && e.from < num_nodes_total && e.to < num_nodes_total {
            active_out[e.from].push(e.id);
        }
    }

    // 2. Detect bubbles along each surviving path
    let path_bubbles: Vec<Vec<PathBubble>> = paths
        .iter()
        .map(|p| detect_path_bubbles(graph, &active_out, &surviving_uses_edge, p))
        .collect();

    // Fast path: if no path traverses >= 2 bubbles, zero IRLS swap checks are needed
    let any_multi_bubble = path_bubbles.iter().any(|b| b.len() >= 2);
    let nb_orig = if any_multi_bubble {
        prepare_cert_base_ws(ws, problem, graph, paths, w)
    } else {
        0.0
    };

    // Pre-filter valid long-read chains for direct intron-chain spanning check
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

    let mut certs = Vec::with_capacity(k);
    let mut cert_irls_used = 0usize;
    let mut sub_nb_cache: HashMap<(usize, Vec<usize>, Vec<usize>), f64> = HashMap::new();

    for i in 0..k {
        let p = &paths[i];
        let bubbles = &path_bubbles[i];
        let b_cnt = bubbles.len();

        if b_cnt <= 1 {
            certs.push(IdentifiabilityCert {
                identifiability_score: 1.0,
                safe_core_frac: 1.0,
                phased_bubbles: b_cnt as u16,
                total_bubbles: b_cnt as u16,
                solver_exact,
                snv_phased_bubbles: 0,
                snv_haplotype_support: 0.0,
            });
            continue;
        }

        let mut trans_resolved = vec![false; b_cnt - 1];
        let mut trans_snv_resolved = vec![false; b_cnt - 1];
        let mut snv_haplotype_support = 0.0f32;

        for j in 0..(b_cnt - 1) {
            let b1 = bubbles[j];
            let b2 = bubbles[j + 1];

            // Non-contiguous edges strictly inside bubble B_j and bubble B_{j+1}
            let b1_nc = bubble_non_contig_edges(graph, p, b1);
            let b2_nc = bubble_non_contig_edges(graph, p, b2);

            // Criterion (a): Direct spanning PhasedSubpath (including is_gapped, is_long_read, is_snv_phased)
            let mut direct_subpath = false;
            let mut best_snv_sup = 0.0f32;
            if !b1_nc.is_empty() && !b2_nc.is_empty() {
                for q_idx in 0..graph.phased_subpaths.len() {
                    let q = &graph.phased_subpaths[q_idx];
                    let q_sup: f32 = q.counts_per_sample.iter().sum();
                    let min_sup = if q.is_long_read {
                        1.0
                    } else if q.is_snv_phased {
                        3.0
                    } else {
                        2.0
                    };
                    if q_sup < min_sup {
                        continue;
                    }
                    if !problem.subpath_matches_path(graph, q_idx, p) {
                        continue;
                    }
                    let hits_b1 = q.edge_seq.iter().any(|eid| b1_nc.contains(eid));
                    let hits_b2 = q.edge_seq.iter().any(|eid| b2_nc.contains(eid));
                    if hits_b1 && hits_b2 {
                        direct_subpath = true;
                        if q.is_snv_phased && q_sup > best_snv_sup {
                            best_snv_sup = q_sup;
                        }
                    }
                }
            }
            if best_snv_sup >= 3.0 {
                trans_snv_resolved[j] = true;
                snv_haplotype_support += best_snv_sup;
            }

            if direct_subpath {
                trans_resolved[j] = true;
                continue;
            }

            // Criterion (a2): Direct spanning LongReadChain in graph.long_read_chains
            let direct_lr_chain = !valid_lr_chains.is_empty()
                && !b1_nc.is_empty()
                && !b2_nc.is_empty()
                && long_read_chain_spans_bubbles(graph, &valid_lr_chains, p, &b1_nc, &b2_nc);

            if direct_lr_chain {
                trans_resolved[j] = true;
                continue;
            }

            // Safeguard: an unphased path (zero direct spanning support) that actively contradicts
            // strong spanning PhasedSubpath / LongReadChain evidence across (B_j, B_{j+1}) MUST NOT
            // be certified as phased (even if competitors is empty or one branch had 0 reads in 1 sample).
            if path_contradicts_spanning_phasing(
                problem,
                graph,
                &valid_lr_chains,
                p,
                &b1_nc,
                &b2_nc,
            ) {
                trans_resolved[j] = false;
                continue;
            }

            // Criterion (b): Cross-sample covariation rank identifiability via exact crossover swap NB test
            let bridge_lo = b1.end_pos.saturating_sub(1);
            let bridge_hi = b2
                .start_pos
                .saturating_sub(1)
                .min(p.nodes.len().saturating_sub(1));

            // Collect co-expressed competing surviving paths sharing a bridge node and differing in both bubbles
            let mut competitors: Vec<(f64, usize, usize, usize)> = Vec::new(); // (shared_min_w, k_idx, idx_i, idx_k)
            if bridge_lo <= bridge_hi {
                for comp_k in 0..k {
                    if comp_k == i {
                        continue;
                    }
                    let shared_min_w: f64 = (0..n)
                        .map(|s| {
                            let wi = w[i][s];
                            let wk = w[comp_k][s];
                            if wi >= 0.25 && wk >= 0.25 {
                                wi.min(wk)
                            } else {
                                0.0
                            }
                        })
                        .sum();
                    if shared_min_w <= 0.0 {
                        continue;
                    }
                    let pk = &paths[comp_k];
                    let mut found_bridge: Option<(usize, usize)> = None;
                    'bridge_scan: for (idx_i, &v) in p
                        .nodes
                        .iter()
                        .enumerate()
                        .take(bridge_hi + 1)
                        .skip(bridge_lo)
                    {
                        for (idx_k, &vk) in pk.nodes.iter().enumerate() {
                            if vk == v {
                                // Check pk differs from p before and after v
                                let diff_left = !b1_nc.is_empty()
                                    && !b1_nc.iter().all(|eid| pk.edges[..=idx_k].contains(eid));
                                let diff_right = !b2_nc.is_empty()
                                    && !b2_nc.iter().all(|eid| pk.edges[idx_k + 1..].contains(eid));
                                if diff_left && diff_right {
                                    found_bridge = Some((idx_i, idx_k));
                                    break 'bridge_scan;
                                }
                            }
                        }
                    }
                    if let Some((idx_i, idx_k)) = found_bridge {
                        competitors.push((shared_min_w, comp_k, idx_i, idx_k));
                    }
                }
            }

            if competitors.is_empty() {
                // No co-expressed competing path in paths: verify whether p is uniquely forced in at least
                // one of its active samples (i.e. alternative branches in B_j or B_{j+1} are inactive in that sample).
                let uniquely_forced = (0..n).any(|s| {
                    let wi = w[i][s];
                    if wi < 0.25 {
                        return false;
                    }
                    let alt1_cov = bubble_alt_branch_cov_in_sample(graph, &active_out, p, b1, s);
                    let alt2_cov = bubble_alt_branch_cov_in_sample(graph, &active_out, p, b2, s);
                    alt1_cov < 0.25 * wi || alt2_cov < 0.25 * wi
                });
                trans_resolved[j] = uniquely_forced;
                continue;
            }

            // Deterministic rank of top-4 co-expressed competitors
            competitors.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            competitors.truncate(4);

            let mut all_identified = true;
            for &(_, comp_k, idx_i, idx_k) in &competitors {
                if cert_irls_used >= CERT_IRLS_BUDGET {
                    // Fast deterministic cosine-rank fallback on mega-loci once cert IRLS budget is spent
                    let dot: f64 = (0..n).map(|s| w[i][s] * w[comp_k][s]).sum();
                    let ni: f64 = w[i].iter().map(|&v| v * v).sum::<f64>().sqrt();
                    let nk: f64 = w[comp_k].iter().map(|&v| v * v).sum::<f64>().sqrt();
                    let shared_act = (0..n)
                        .filter(|&s| w[i][s] >= 0.25 && w[comp_k][s] >= 0.25)
                        .count();
                    let cos = dot / (ni * nk).max(1e-12);
                    if shared_act < 2 || cos >= 0.85 {
                        all_identified = false;
                        break;
                    }
                    continue;
                }
                let pk = &paths[comp_k];
                let mut c1_edges = Vec::with_capacity(idx_i + 1 + pk.edges.len() - (idx_k + 1));
                c1_edges.extend_from_slice(&p.edges[..=idx_i]);
                c1_edges.extend_from_slice(&pk.edges[idx_k + 1..]);

                let mut c2_edges = Vec::with_capacity(idx_k + 1 + p.edges.len() - (idx_i + 1));
                c2_edges.extend_from_slice(&pk.edges[..=idx_k]);
                c2_edges.extend_from_slice(&p.edges[idx_i + 1..]);

                let (a_edges, b_edges) = if c1_edges <= c2_edges {
                    (c1_edges.clone(), c2_edges.clone())
                } else {
                    (c2_edges.clone(), c1_edges.clone())
                };
                let mut built_pair: Option<(FlowPath, FlowPath)> = None;
                let mut c1_opt = Some(c1_edges);
                let mut c2_opt = Some(c2_edges);
                let nb_drop_i = if let Some(&cached) =
                    sub_nb_cache.get(&(i, a_edges.clone(), b_edges.clone()))
                {
                    cached
                } else {
                    let (Some(c1), Some(c2)) = (
                        problem.build_flow_path(graph, c1_opt.take().unwrap(), false, None),
                        problem.build_flow_path(graph, c2_opt.take().unwrap(), false, None),
                    ) else {
                        continue;
                    };
                    let v = eval_flow_substitution_nb(problem, graph, ws, paths, w, i, &c1, &c2);
                    built_pair = Some((c1, c2));
                    if crate::flow::flow_prof_enabled() {
                        crate::flow::FLOW_SOLVE_PROFILE
                            .n_cert_irls_calls
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    sub_nb_cache.insert((i, a_edges.clone(), b_edges.clone()), v);
                    v
                };
                if (nb_drop_i - nb_orig) <= IDENTIFIABILITY_SWAP_DELTA {
                    cert_irls_used += 2;
                    all_identified = false;
                    break;
                }
                let nb_drop_k = if let Some(&cached) =
                    sub_nb_cache.get(&(comp_k, a_edges.clone(), b_edges.clone()))
                {
                    cached
                } else {
                    let (c1, c2) = if let Some((c1, c2)) = built_pair {
                        (c1, c2)
                    } else {
                        let (Some(c1), Some(c2)) = (
                            problem.build_flow_path(graph, c1_opt.take().unwrap(), false, None),
                            problem.build_flow_path(graph, c2_opt.take().unwrap(), false, None),
                        ) else {
                            continue;
                        };
                        (c1, c2)
                    };
                    let v =
                        eval_flow_substitution_nb(problem, graph, ws, paths, w, comp_k, &c1, &c2);
                    if crate::flow::flow_prof_enabled() {
                        crate::flow::FLOW_SOLVE_PROFILE
                            .n_cert_irls_calls
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    sub_nb_cache.insert((comp_k, a_edges, b_edges), v);
                    v
                };
                cert_irls_used += 2;
                let delta_min = (nb_drop_i - nb_orig).min(nb_drop_k - nb_orig);
                if delta_min <= IDENTIFIABILITY_SWAP_DELTA {
                    all_identified = false;
                    break;
                }
            }
            trans_resolved[j] = all_identified;
        }

        let resolved_transitions = trans_resolved.iter().filter(|&&ok| ok).count();
        let mut phased_bubbles = 0u16;
        let mut snv_phased_bubbles = 0u16;
        for b_idx in 0..b_cnt {
            let left_ok = b_idx > 0 && trans_resolved[b_idx - 1];
            let right_ok = b_idx + 1 < b_cnt && trans_resolved[b_idx];
            if left_ok || right_ok {
                phased_bubbles += 1;
            }
            let left_snv = b_idx > 0 && trans_snv_resolved[b_idx - 1];
            let right_snv = b_idx + 1 < b_cnt && trans_snv_resolved[b_idx];
            if left_snv || right_snv {
                snv_phased_bubbles += 1;
            }
        }

        // Safe-core flowtig fraction: partition splice edges at every unresolved bubble transition
        let splice_edge_positions: Vec<usize> = p
            .edges
            .iter()
            .enumerate()
            .filter_map(|(pos, &eid)| {
                if graph.edges[eid].kind == EdgeKind::Splice {
                    Some(pos)
                } else {
                    None
                }
            })
            .collect();

        let safe_core_frac = if splice_edge_positions.is_empty() {
            1.0f32
        } else {
            let mut cuts: Vec<usize> = Vec::new();
            for j in 0..(b_cnt - 1) {
                if !trans_resolved[j] {
                    cuts.push(bubbles[j].end_pos);
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            if cuts.is_empty() {
                1.0f32
            } else {
                let mut max_seg = 0usize;
                let mut prev_cut = 0usize;
                for &cut in &cuts {
                    let seg_cnt = splice_edge_positions
                        .iter()
                        .filter(|&&pos| pos >= prev_cut && pos < cut)
                        .count();
                    max_seg = max_seg.max(seg_cnt);
                    prev_cut = cut;
                }
                let tail_cnt = splice_edge_positions
                    .iter()
                    .filter(|&&pos| pos >= prev_cut)
                    .count();
                max_seg = max_seg.max(tail_cnt);
                ((max_seg as f32) / (splice_edge_positions.len() as f32)).clamp(0.0, 1.0)
            }
        };

        let phase_score = ((1 + resolved_transitions) as f32) / (b_cnt as f32);
        let identifiability_score = (0.5 * phase_score + 0.5 * safe_core_frac).clamp(0.0, 1.0);

        if snv_phased_bubbles > 0 && crate::flow::flow_prof_enabled() {
            use std::sync::atomic::Ordering;
            crate::flow::FLOW_SOLVE_PROFILE
                .n_snv_cert_paths
                .fetch_add(1, Ordering::Relaxed);
            crate::flow::FLOW_SOLVE_PROFILE
                .n_snv_cert_bubbles
                .fetch_add(snv_phased_bubbles as u64, Ordering::Relaxed);
        }

        certs.push(IdentifiabilityCert {
            identifiability_score,
            safe_core_frac,
            phased_bubbles,
            total_bubbles: b_cnt as u16,
            solver_exact,
            snv_phased_bubbles,
            snv_haplotype_support,
        });
    }

    // Ensure num_exons variable is cleanly used without warnings
    let _ = num_exons;
    certs
}

/// Evaluates NB deviance when replacing `paths[drop_idx]` with crossover pair `{c1, c2}`.
#[allow(clippy::too_many_arguments)]
fn eval_flow_substitution_nb(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut IrlsWorkspace,
    paths: &[FlowPath],
    w: &[Vec<f64>],
    drop_idx: usize,
    c1: &FlowPath,
    c2: &FlowPath,
) -> f64 {
    evaluate_sub_nb_comp_ws(ws, problem, graph, paths, w, drop_idx, c1, c2)
}

/// Detects minimal disjoint alternative-splicing bubbles (including AFE and ALE bubbles)
/// traversed by path `p` in the active DAG.
fn detect_path_bubbles(
    graph: &SpliceGraph,
    active_out: &[Vec<usize>],
    surviving_uses_edge: &[bool],
    p: &FlowPath,
) -> Vec<PathBubble> {
    let l = p.nodes.len();
    if l == 0 || p.edges.len() != l + 1 {
        return Vec::new();
    }
    let num_nodes_total = active_out.len();
    let num_exons = graph.exons.len();

    let mut ext_nodes = Vec::with_capacity(l + 2);
    ext_nodes.push(graph.source_node);
    ext_nodes.extend_from_slice(&p.nodes);
    ext_nodes.push(graph.sink_node);

    let mut node_to_pos = vec![usize::MAX; num_nodes_total];
    for (pos, &nid) in ext_nodes.iter().enumerate() {
        if nid < num_nodes_total {
            node_to_pos[nid] = pos;
        }
    }

    let mut raw_bubbles: Vec<PathBubble> = Vec::new();
    let mut visited = vec![false; num_nodes_total];
    let mut queue = VecDeque::new();

    for pos in 0..=l {
        let s_node = ext_nodes[pos];
        let p_eid = p.edges[pos];
        let p_kind = graph.edges[p_eid].kind;
        if s_node >= num_nodes_total {
            continue;
        }

        for &alt_eid in &active_out[s_node] {
            if alt_eid == p_eid {
                continue;
            }
            let alt_e = &graph.edges[alt_eid];
            let is_afe_cand = pos == 0;
            if is_afe_cand {
                // Only count AFE bubbles from surviving SourceToExon branches entering via a distinct splice
                if !surviving_uses_edge[alt_eid] {
                    continue;
                }
            } else {
                // Avoid counting trivial Contiguous exon-trim splits as AS bubbles
                if alt_e.kind == EdgeKind::ExonToSink {
                    continue;
                }
                if alt_e.kind == EdgeKind::Contiguous && p_kind == EdgeKind::Contiguous {
                    continue;
                }
            }

            // BFS from alt_e.to to find minimal reconvergence position end_pos > pos on p
            visited.fill(false);
            queue.clear();
            let start_w = alt_e.to;
            if start_w >= num_nodes_total {
                continue;
            }
            let mut saw_alt_non_contig =
                matches!(alt_e.kind, EdgeKind::Splice | EdgeKind::RetainedIntron);
            let mut best_exon_end: Option<usize> = None;
            let mut reaches_sink_via_splice = false;

            if node_to_pos[start_w] != usize::MAX && node_to_pos[start_w] > pos {
                let ep = node_to_pos[start_w];
                if ep <= l {
                    if !is_afe_cand && saw_alt_non_contig {
                        best_exon_end = Some(ep);
                    }
                } else if !is_afe_cand && saw_alt_non_contig {
                    reaches_sink_via_splice = true;
                }
            } else if start_w < num_exons {
                visited[start_w] = true;
                queue.push_back((start_w, saw_alt_non_contig));
            }

            while let Some((cur, has_nc)) = queue.pop_front() {
                for &neid in &active_out[cur] {
                    let ne = &graph.edges[neid];
                    let next_has_nc =
                        has_nc || matches!(ne.kind, EdgeKind::Splice | EdgeKind::RetainedIntron);
                    let nxt = ne.to;
                    if nxt >= num_nodes_total {
                        continue;
                    }
                    let npos = node_to_pos[nxt];
                    if npos != usize::MAX && npos > pos {
                        if npos <= l {
                            let valid_merge = if is_afe_cand {
                                next_has_nc && neid != p.edges[npos - 1]
                            } else {
                                next_has_nc
                                    || matches!(p_kind, EdgeKind::Splice | EdgeKind::RetainedIntron)
                            };
                            if valid_merge {
                                best_exon_end = Some(best_exon_end.map_or(npos, |b| b.min(npos)));
                            }
                        } else if !is_afe_cand
                            && next_has_nc
                            && matches!(p_kind, EdgeKind::Splice | EdgeKind::RetainedIntron)
                        {
                            reaches_sink_via_splice = true;
                        }
                        continue;
                    }
                    if nxt < num_exons && !visited[nxt] {
                        visited[nxt] = true;
                        saw_alt_non_contig = saw_alt_non_contig || next_has_nc;
                        queue.push_back((nxt, next_has_nc));
                    }
                }
            }

            if let Some(ep) = best_exon_end {
                raw_bubbles.push(PathBubble {
                    start_pos: pos,
                    end_pos: ep,
                });
            } else if reaches_sink_via_splice {
                raw_bubbles.push(PathBubble {
                    start_pos: pos,
                    end_pos: l + 1,
                });
            }
        }
    }

    if raw_bubbles.is_empty() {
        return Vec::new();
    }

    raw_bubbles.sort_by(|a, b| {
        a.start_pos
            .cmp(&b.start_pos)
            .then_with(|| a.end_pos.cmp(&b.end_pos))
    });
    // Merge strictly overlapping bubbles (next.start_pos < cur.end_pos), keeping touching
    // consecutive bubbles (next.start_pos == cur.end_pos) separate!
    let mut merged: Vec<PathBubble> = Vec::with_capacity(raw_bubbles.len());
    for b in raw_bubbles {
        if let Some(last) = merged.last_mut() {
            if b.start_pos < last.end_pos {
                last.end_pos = last.end_pos.max(b.end_pos);
                continue;
            }
        }
        merged.push(b);
    }
    merged
}

fn bubble_non_contig_edges(graph: &SpliceGraph, p: &FlowPath, b: PathBubble) -> Vec<usize> {
    let mut out = Vec::new();
    let end = b.end_pos.min(p.edges.len());
    for &eid in &p.edges[b.start_pos..end] {
        if matches!(
            graph.edges[eid].kind,
            EdgeKind::Splice | EdgeKind::RetainedIntron
        ) {
            out.push(eid);
        }
    }
    out
}

fn bubble_alt_branch_cov_in_sample(
    graph: &SpliceGraph,
    active_out: &[Vec<usize>],
    p: &FlowPath,
    b: PathBubble,
    s: usize,
) -> f64 {
    let s_node = if b.start_pos == 0 {
        graph.source_node
    } else {
        p.nodes[b.start_pos - 1]
    };
    let p_eid = p.edges[b.start_pos];
    let mut alt_sum = 0.0f64;
    if s_node < active_out.len() {
        for &eid in &active_out[s_node] {
            if eid == p_eid {
                continue;
            }
            let e = &graph.edges[eid];
            if matches!(e.kind, EdgeKind::Splice | EdgeKind::RetainedIntron) {
                alt_sum += e.cov_per_sample.get(s).copied().unwrap_or(0.0).max(0.0) as f64;
            }
        }
    }
    alt_sum
}

fn long_read_chain_spans_bubbles(
    graph: &SpliceGraph,
    chains: &[&crate::types::LongReadChain],
    p: &FlowPath,
    b1_nc: &[usize],
    b2_nc: &[usize],
) -> bool {
    let edge_intron = |eid: usize| -> Option<(u32, u32)> {
        let e = graph.edges.get(eid)?;
        if e.kind == EdgeKind::Splice {
            let d = graph.exons.get(e.from)?.end;
            let a = graph.exons.get(e.to)?.start;
            if d < a {
                return Some((d, a));
            }
        }
        None
    };

    let b1_introns: Vec<(u32, u32)> = b1_nc.iter().filter_map(|&e| edge_intron(e)).collect();
    let b2_introns: Vec<(u32, u32)> = b2_nc.iter().filter_map(|&e| edge_intron(e)).collect();
    if b1_introns.is_empty() || b2_introns.is_empty() {
        return false;
    }

    for c in chains {
        // Chain must be a contiguous subslice of p.introns spanning both b1 and b2
        let ci = c.introns.as_slice();
        if ci.len() < 2 || ci.len() > p.introns.len() {
            continue;
        }
        if !p.introns.windows(ci.len()).any(|w| w == ci) {
            continue;
        }
        let hits_b1 = ci.iter().any(|iv| b1_introns.contains(iv));
        let hits_b2 = ci.iter().any(|iv| b2_introns.contains(iv));
        if hits_b1 && hits_b2 {
            return true;
        }
    }
    false
}

/// Returns `true` iff path `p` has ZERO direct spanning phasing support across `(left_nc, right_nc)`
/// AND directly contradicts strong spanning `PhasedSubpath` or `LongReadChain` evidence linking
/// `left_nc` to a competing downstream branch OR linking `right_nc` to a competing upstream branch.
pub(crate) fn path_contradicts_spanning_phasing(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    valid_lr_chains: &[&crate::types::LongReadChain],
    p: &FlowPath,
    left_nc: &[usize],
    right_nc: &[usize],
) -> bool {
    if left_nc.is_empty() || right_nc.is_empty() {
        return false;
    }

    // Never flag as contradicting if p itself has direct spanning PhasedSubpath or LongReadChain support
    let self_phased = (0..graph.phased_subpaths.len()).any(|q_idx| {
        let q = &graph.phased_subpaths[q_idx];
        let q_sup: f32 = q.counts_per_sample.iter().sum();
        let min_sup = if q.is_long_read {
            1.0
        } else if q.is_snv_phased {
            3.0
        } else {
            2.0
        };
        q_sup >= min_sup
            && problem.subpath_matches_path(graph, q_idx, p)
            && q.edge_seq.iter().any(|e| left_nc.contains(e))
            && q.edge_seq.iter().any(|e| right_nc.contains(e))
    });
    if self_phased || long_read_chain_spans_bubbles(graph, valid_lr_chains, p, left_nc, right_nc) {
        return false;
    }

    // 0. Check explicit SNV trans-haplotype incompatibilities
    for tc in &graph.snv_trans_conflicts {
        if left_nc.contains(&tc.edge_a) && right_nc.contains(&tc.edge_b) {
            let n_samp = problem.n_samples;
            let tc_tot: f32 = tc.counts_per_sample.iter().sum();
            let all_active_trans = tc_tot >= 4.0
                && (n_samp <= 1
                    || (0..n_samp).all(|s| {
                        let ca = graph.edges[tc.edge_a]
                            .cov_per_sample
                            .get(s)
                            .copied()
                            .unwrap_or(0.0);
                        let cb = graph.edges[tc.edge_b]
                            .cov_per_sample
                            .get(s)
                            .copied()
                            .unwrap_or(0.0);
                        let ct = tc.counts_per_sample.get(s).copied().unwrap_or(0.0);
                        ca < 1.0 || cb < 1.0 || ct >= 3.0
                    }));
            if all_active_trans {
                return true;
            }
        }
    }

    let left_nodes: HashSet<usize> = left_nc
        .iter()
        .filter_map(|&eid| graph.edges.get(eid))
        .flat_map(|e| [e.from, e.to])
        .collect();
    let right_nodes: HashSet<usize> = right_nc
        .iter()
        .filter_map(|&eid| graph.edges.get(eid))
        .flat_map(|e| [e.from, e.to])
        .collect();

    // 1. Check PhasedSubpath commitments (especially is_long_read; skip is_snv_phased since
    //    cis SNV phasing is positive-only and trans conflicts are already checked strictly in step 0)
    for (q_idx, q) in graph.phased_subpaths.iter().enumerate() {
        if q.is_snv_phased {
            continue;
        }
        let q_sup: f32 = q.counts_per_sample.iter().sum();
        let strong = (q.is_long_read && q_sup >= 1.0) || (!q.is_long_read && q_sup >= 3.0);
        if !strong || q.edge_seq.len() < 2 {
            continue;
        }
        let max_gap_bp = if !q.is_long_read && !q.is_snv_phased && q.is_gapped {
            problem
                .phased_max_gap_bp
                .get(q_idx)
                .copied()
                .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        };
        let path_span_within_gap = |from_node: usize, to_node: usize| -> bool {
            if max_gap_bp == u32::MAX {
                return true;
            }
            let Some(p0) = p.nodes.iter().position(|&nid| nid == from_node) else {
                return false;
            };
            let Some(p1) = p.nodes.iter().position(|&nid| nid == to_node) else {
                return false;
            };
            if p0 > p1 {
                return false;
            }
            let mut acc_bp = 0u32;
            for idx in p0..=p1 {
                if let Some(ex) = graph.exons.get(p.nodes[idx]) {
                    acc_bp = acc_bp.saturating_add(ex.end.saturating_sub(ex.start));
                    if acc_bp > max_gap_bp {
                        return false;
                    }
                }
                if idx > p0 {
                    if let Some(&eid_mid) = p.edges.get(idx) {
                        if let Some(em) = graph.edges.get(eid_mid) {
                            if em.kind == EdgeKind::RetainedIntron {
                                acc_bp = acc_bp.saturating_add(em.eff_len.round().max(0.0) as u32);
                                if acc_bp > max_gap_bp {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
            acc_bp <= max_gap_bp
        };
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
                let a_cov: f32 = ea.cov_per_sample.iter().sum();
                let b_cov: f32 = eb.cov_per_sample.iter().sum();
                // Downstream contradiction: p used anchor `a` on left, arrived at fork `eb.from` on right,
                // yet took a competing branch instead of active `b`
                if left_nc.contains(&a)
                    && !right_nc.contains(&b)
                    && right_nodes.contains(&eb.from)
                    && b_cov >= 0.5
                    && path_span_within_gap(ea.to, eb.from)
                {
                    return true;
                }
                // Upstream contradiction: p used `b` on right, traversed `ea.from`/`ea.to` on left,
                // yet did NOT take active `a`
                if right_nc.contains(&b)
                    && !left_nc.contains(&a)
                    && (left_nodes.contains(&ea.from) || left_nodes.contains(&ea.to))
                    && a_cov >= 0.5
                    && (path_span_within_gap(ea.to, eb.from)
                        || path_span_within_gap(ea.from, eb.from))
                {
                    return true;
                }
            }
        }
    }

    // 2. Check surviving LongReadChain intron commitments
    if !valid_lr_chains.is_empty() {
        let edge_intron = |eid: usize| -> Option<(u32, u32)> {
            let e = graph.edges.get(eid)?;
            if e.kind == EdgeKind::Splice {
                let d = graph.exons.get(e.from)?.end;
                let a = graph.exons.get(e.to)?.start;
                if d < a {
                    return Some((d, a));
                }
            }
            None
        };
        let l_introns: Vec<(u32, u32)> = left_nc.iter().filter_map(|&e| edge_intron(e)).collect();
        let r_introns: Vec<(u32, u32)> = right_nc.iter().filter_map(|&e| edge_intron(e)).collect();
        let r_donors: HashSet<u32> = r_introns.iter().map(|&(d, _)| d).collect();
        let l_acceptors: HashSet<u32> = l_introns.iter().map(|&(_, a)| a).collect();
        let l_donors: HashSet<u32> = l_introns.iter().map(|&(d, _)| d).collect();

        for c in valid_lr_chains {
            if c.support < 2.0 || c.introns.len() < 2 {
                continue;
            }
            let ci = c.introns.as_slice();
            let has_l = ci.iter().any(|iv| l_introns.contains(iv));
            let has_r = ci.iter().any(|iv| r_introns.contains(iv));
            if has_l && !has_r && ci.iter().any(|&(d, _)| r_donors.contains(&d)) {
                return true;
            }
            if has_r
                && !has_l
                && ci
                    .iter()
                    .any(|&(d, a)| l_donors.contains(&d) || l_acceptors.contains(&a))
            {
                return true;
            }
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::irls::{
        build_initial_paths, fragment_spanning_fraction, solve_irls_nnls, FlowProblem,
    };
    use crate::flow::pricing::{peel_bottleneck_spliced_paths_ws, price_next_path, CsrGraph};
    use crate::flow::solve_nmf_flow;
    use crate::types::{
        CohortCalibration, ExonNode, GraphEdge, LongReadChain, PhasedSubpath, RnaCalibration,
        SampleAffinityMatrix,
    };
    use smallvec::smallvec;

    fn mk_exon(id: usize, start: u32, end: u32, cov: Vec<f32>, p_tss: f32, p_tes: f32) -> ExonNode {
        let n = cov.len();
        ExonNode {
            id,
            start,
            end,
            is_tss_candidate: p_tss >= 0.4,
            is_tes_candidate: p_tes >= 0.4,
            p_tss,
            p_tes,
            cov_per_sample: cov,
            cov_cv_per_sample: vec![0.05; n],
            adj_intron_cov_per_sample: vec![0.05; n],
        }
    }

    fn mk_edge(id: usize, from: usize, to: usize, kind: EdgeKind, cov: Vec<f32>) -> GraphEdge {
        let junc_support: f32 = cov.iter().sum();
        GraphEdge {
            id,
            from,
            to,
            kind,
            cov_per_sample: cov,
            eff_len: 1.0,
            overhang_entropy: 0.8,
            junc_canonical_logodds: 2.5,
            junc_active_sample_frac: 1.0,
            junc_support,
            junc_phasing_ratio: 0.0,
        }
    }

    fn mk_calib(n: usize) -> CohortCalibration {
        let mut calib = CohortCalibration::default();
        for s in 0..n {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{s}"),
                is_paired_end: true,
                insert_median: 250.0,
                insert_mad: 50.0,
                insert_p99: 450.0,
                mu_bg: 0.05,
                alpha_bg: 0.2,
                ..Default::default()
            });
        }
        calib.affinity = SampleAffinityMatrix::new(n, 0);
        calib
    }

    #[test]
    fn non_adjacent_gapped_mate_phases_intermediate_junction_and_calibrates_incidence() {
        // 2-bubble locus separated by a middle junction J2 (E3a -> E3b):
        //   Isoform A: E0 -> E1 -> E3a -> E3b -> E4  (edges: J1A=1, J_1A_3a=3, J2=5, J3A=6)
        //   Isoform B: E0 -> E2 -> E3a -> E3b -> E5  (edges: J1B=2, J_2_3a=4, J2=5, J3B=7)
        // Gapped paired-end mates observe [J1A, J3A] and [J1B, J3B] (skipping unsequenced J2!)
        // with y_phased = 6.0 (much lower than exon_depth = 30.0 due to fragment span L_span = 400 bp).
        let exons = vec![
            mk_exon(0, 100, 250, vec![60.0], 0.9, 0.05),    // E0
            mk_exon(1, 400, 520, vec![30.0], 0.05, 0.05),   // E1 (120 bp)
            mk_exon(2, 600, 720, vec![30.0], 0.05, 0.05),   // E2 (120 bp)
            mk_exon(3, 900, 1020, vec![60.0], 0.05, 0.05),  // E3a (120 bp)
            mk_exon(4, 1200, 1320, vec![60.0], 0.05, 0.05), // E3b (120 bp)
            mk_exon(5, 1500, 1700, vec![30.0], 0.05, 0.9),  // E4
            mk_exon(6, 1800, 2000, vec![30.0], 0.05, 0.9),  // E5
        ];
        // Total intervening exonic length between J1A (0->1) and J3A (4->5):
        // len(E1) + len(E3a) + len(E3b) = 120 + 120 + 120 = 360 bp <= max_gap (900 bp).
        let edges = vec![
            mk_edge(0, 7, 0, EdgeKind::SourceToExon, vec![60.0]),
            mk_edge(1, 0, 1, EdgeKind::Splice, vec![30.0]), // J1A
            mk_edge(2, 0, 2, EdgeKind::Splice, vec![30.0]), // J1B
            mk_edge(3, 1, 3, EdgeKind::Splice, vec![30.0]), // J_1_3a
            mk_edge(4, 2, 3, EdgeKind::Splice, vec![30.0]), // J_2_3a
            mk_edge(5, 3, 4, EdgeKind::Splice, vec![60.0]), // J2 (unsequenced gap junction)
            mk_edge(6, 4, 5, EdgeKind::Splice, vec![30.0]), // J3A
            mk_edge(7, 4, 6, EdgeKind::Splice, vec![30.0]), // J3B
            mk_edge(8, 5, 8, EdgeKind::ExonToSink, vec![30.0]),
            mk_edge(9, 6, 8, EdgeKind::ExonToSink, vec![30.0]),
        ];
        let phased = vec![
            PhasedSubpath {
                edge_seq: smallvec![1, 6], // gapped [J1A, J3A] skipping J_1_3a & J2
                counts_per_sample: vec![10.0],
                is_gapped: true,
                is_long_read: false,
                expected_span_bp: 360,
                ..Default::default()
            },
            PhasedSubpath {
                edge_seq: smallvec![2, 7], // gapped [J1B, J3B] skipping J_2_3a & J2
                counts_per_sample: vec![10.0],
                is_gapped: true,
                is_long_read: false,
                expected_span_bp: 360,
                ..Default::default()
            },
        ];

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 2000,
            strand: Strand::Plus,
            source_node: 7,
            sink_node: 8,
            exons,
            edges,
            phased_subpaths: phased,
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let calib = mk_calib(1);
        let problem = FlowProblem::from_graph(&graph, &calib);

        // Verify calibrated incidence f_q in [0.05, 1.0) (strictly < 1.0 for L_span = 360 bp)
        let f_q = problem.row_scale(0, problem.phased_row_start);
        assert!(
            (0.05..0.60).contains(&f_q),
            "expected calibrated fragment-spanning fraction in [0.05, 0.60), got {f_q}"
        );
        assert!((f_q - fragment_spanning_fraction(360, &calib.rna[0])).abs() < 1e-12);

        // Verify gapped subpath [J1A, J3A] matches path [0, 1, 3, 5, 6, 8] and NOT chimera [0, 1, 3, 5, 7, 9]
        let p_a = problem
            .build_flow_path(&graph, vec![0, 1, 3, 5, 6, 8], false, None)
            .unwrap();
        let p_chim = problem
            .build_flow_path(&graph, vec![0, 1, 3, 5, 7, 9], false, None)
            .unwrap();
        assert!(problem.subpath_matches_path(&graph, 0, &p_a));
        assert!(!problem.subpath_matches_path(&graph, 0, &p_chim));

        // Verify pricing DP prefers phased path A/B over chimeric crossover (contradiction penalty!)
        let priced = price_next_path(&problem, &graph, &[], &[]);
        assert!(!priced.is_empty());
        assert!(
            priced[0].edges == vec![0, 1, 3, 5, 6, 8] || priced[0].edges == vec![0, 2, 4, 5, 7, 9],
            "pricing DP must pick a gapped-phased true isoform first, got {:?}",
            priced[0].edges
        );

        // Verify full Safe-NMF-Flow recovers exact Isoforms A & B (zero chimeras) with accurate ~30x weight
        let out = solve_nmf_flow(&graph, &calib);
        assert_eq!(out.len(), 2, "expected 2 phased isoforms, got {out:?}");
        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.exons.clone()).collect();
        assert!(chains.contains(&vec![
            (100, 250),
            (400, 520),
            (900, 1020),
            (1200, 1320),
            (1500, 1700)
        ]));
        assert!(chains.contains(&vec![
            (100, 250),
            (600, 720),
            (900, 1020),
            (1200, 1320),
            (1800, 2000)
        ]));
        for tx in &out {
            assert!(
                (tx.weights_per_sample[0] - 30.0).abs() < 3.0,
                "calibrated incidence must not pull w down toward y_phased=10; got {}",
                tx.weights_per_sample[0]
            );
            assert!((tx.identifiability.identifiability_score - 1.0).abs() < 1e-6);
        }

        // Verify gapped matching rejects fragment-incompatible intervening exons (> max_gap_bp)
        let mut graph_huge = graph.clone();
        graph_huge.exons[3].end = graph_huge.exons[3].start + 2500; // 2500 bp middle exon
        let prob_huge = FlowProblem::from_graph(&graph_huge, &calib);
        let p_a_huge = prob_huge
            .build_flow_path(&graph_huge, vec![0, 1, 3, 5, 6, 8], false, None)
            .unwrap();
        assert!(
            !prob_huge.subpath_matches_path(&graph_huge, 0, &p_a_huge),
            "gapped mate must NOT match across a 2500 bp intervening exon exceeding max_insert_gap"
        );
    }

    #[test]
    fn exact_fdsc_solves_2_bubble_ambiguous_locus_where_greedy_picks_chimera() {
        // Adversarial 2-bubble locus designed to trap greedy DP in a chimeric pair {P3, P4}:
        //   E1 (1000 bp, omega=10) and E5 (1000 bp, omega=10) are LONG exons;
        //   E2 (100 bp, omega=1) and E4 (100 bp, omega=1) are SHORT exons.
        //   True Isoform P1 (0->1->3->4->6): weights [25, 10]
        //   True Isoform P2 (0->2->3->5->6): weights [10, 25]
        // Notice pooled depth on E1, E2, E4, E5 is IDENTICAL (35x each!), so greedy single-path
        // scoring hoards the two LONG exons E1 + E5 into chimera P3 (0->1->3->5->6) first!
        // Once greedy holds {P3, P4}, NO 1-for-1 swap can escape because replacing either path
        // leaves a splice edge uncovered! Exact FDSC MUST find the exact global optimum {P1, P2}.
        let exons = vec![
            mk_exon(0, 100, 300, vec![35.0, 35.0], 0.9, 0.05),
            mk_exon(1, 500, 1500, vec![25.0, 10.0], 0.05, 0.05), // long (1000 bp)
            mk_exon(2, 1800, 1900, vec![10.0, 25.0], 0.05, 0.05), // short (100 bp)
            mk_exon(3, 2500, 3500, vec![35.0, 35.0], 0.05, 0.05), // shared constitutive
            mk_exon(4, 4000, 4100, vec![25.0, 10.0], 0.05, 0.05), // short (100 bp)
            mk_exon(5, 4500, 5500, vec![10.0, 25.0], 0.05, 0.05), // long (1000 bp)
            mk_exon(6, 6000, 6200, vec![35.0, 35.0], 0.05, 0.9),
        ];
        let edges = vec![
            mk_edge(0, 7, 0, EdgeKind::SourceToExon, vec![35.0, 35.0]),
            mk_edge(1, 0, 1, EdgeKind::Splice, vec![25.0, 10.0]),
            mk_edge(2, 0, 2, EdgeKind::Splice, vec![10.0, 25.0]),
            mk_edge(3, 1, 3, EdgeKind::Splice, vec![25.0, 10.0]),
            mk_edge(4, 2, 3, EdgeKind::Splice, vec![10.0, 25.0]),
            mk_edge(5, 3, 4, EdgeKind::Splice, vec![25.0, 10.0]),
            mk_edge(6, 3, 5, EdgeKind::Splice, vec![10.0, 25.0]),
            mk_edge(7, 4, 6, EdgeKind::Splice, vec![25.0, 10.0]),
            mk_edge(8, 5, 6, EdgeKind::Splice, vec![10.0, 25.0]),
            mk_edge(9, 6, 8, EdgeKind::ExonToSink, vec![35.0, 35.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 6200,
            strand: Strand::Plus,
            source_node: 7,
            sink_node: 8,
            exons,
            edges,
            locus_bg_per_sample: vec![0.05, 0.05],
            ..Default::default()
        };
        let calib = mk_calib(2);
        let problem = FlowProblem::from_graph(&graph, &calib);
        let csr = CsrGraph::from_problem(&problem, &graph);
        let mut ws = IrlsWorkspace::new();

        // Confirm greedy initial pricing picks chimera P3 [0, 1, 3, 6, 8, 9] first on pooled gradient
        let greedy_first = price_next_path(&problem, &graph, &[], &[]);
        assert_eq!(
            greedy_first[0].edges,
            vec![0, 1, 3, 6, 8, 9],
            "expected greedy first DP to pick long-exon chimera P3 [0,1,3,6,8,9]"
        );

        // Confirm exact FDSC provably escapes the chimera trap and recovers exact {P1, P2}
        let exact = solve_exact_fdsc(&problem, &graph, &csr, &mut ws, &[])
            .expect("exact FDSC must run on 7-exon 4-path locus");
        assert_eq!(exact.paths.len(), 2);
        let edge_sets: Vec<Vec<usize>> = exact.paths.iter().map(|p| p.edges.clone()).collect();
        assert!(edge_sets.contains(&vec![0, 1, 3, 5, 7, 9]));
        assert!(edge_sets.contains(&vec![0, 2, 4, 6, 8, 9]));
        assert!(
            exact.nb_deviance < 1e-3,
            "expected ~0 NB deviance, got {}",
            exact.nb_deviance
        );

        // End-to-end solve_nmf_flow also emits exact {P1, P2} with solver_exact = true & identifiability = 1.0
        let out = solve_nmf_flow(&graph, &calib);
        assert_eq!(out.len(), 2);
        for tx in &out {
            assert!(tx.identifiability.solver_exact);
            assert_eq!(tx.identifiability.total_bubbles, 2);
            assert_eq!(tx.identifiability.phased_bubbles, 2);
            assert!((tx.identifiability.identifiability_score - 1.0).abs() < 1e-6);
            assert!((tx.identifiability.safe_core_frac - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn identifiability_cert_distinguishes_long_read_covariation_and_rank_degenerate_2_bubble() {
        let build_2_bubble =
            |w1: Vec<f32>, w2: Vec<f32>, phased: Vec<PhasedSubpath>| -> SpliceGraph {
                let n = w1.len();
                let sum: Vec<f32> = (0..n).map(|s| w1[s] + w2[s]).collect();
                let exons = vec![
                    mk_exon(0, 100, 300, sum.clone(), 0.9, 0.05),
                    mk_exon(1, 500, 700, w1.clone(), 0.05, 0.05),
                    mk_exon(2, 900, 1100, w2.clone(), 0.05, 0.05),
                    mk_exon(3, 1500, 2000, sum.clone(), 0.05, 0.05),
                    mk_exon(4, 2400, 2600, w1.clone(), 0.05, 0.05),
                    mk_exon(5, 2900, 3100, w2.clone(), 0.05, 0.05),
                    mk_exon(6, 3500, 3700, sum.clone(), 0.05, 0.9),
                ];
                let edges = vec![
                    mk_edge(0, 7, 0, EdgeKind::SourceToExon, sum.clone()),
                    mk_edge(1, 0, 1, EdgeKind::Splice, w1.clone()),
                    mk_edge(2, 0, 2, EdgeKind::Splice, w2.clone()),
                    mk_edge(3, 1, 3, EdgeKind::Splice, w1.clone()),
                    mk_edge(4, 2, 3, EdgeKind::Splice, w2.clone()),
                    mk_edge(5, 3, 4, EdgeKind::Splice, w1.clone()),
                    mk_edge(6, 3, 5, EdgeKind::Splice, w2.clone()),
                    mk_edge(7, 4, 6, EdgeKind::Splice, w1),
                    mk_edge(8, 5, 6, EdgeKind::Splice, w2),
                    mk_edge(9, 6, 8, EdgeKind::ExonToSink, sum),
                ];
                SpliceGraph {
                    chrom_id: 0,
                    start: 100,
                    end: 3700,
                    strand: Strand::Plus,
                    source_node: 7,
                    sink_node: 8,
                    exons,
                    edges,
                    phased_subpaths: phased,
                    locus_bg_per_sample: vec![0.05; n],
                    ..Default::default()
                }
            };

        // Case A: Unphased rank-degenerate 2-bubble locus (equal/proportional abundance, no reads)
        let g_degen = build_2_bubble(vec![20.0, 40.0], vec![20.0, 40.0], vec![]);
        let out_degen = solve_nmf_flow(&g_degen, &mk_calib(2));
        assert!(!out_degen.is_empty());
        for tx in &out_degen {
            assert_eq!(tx.identifiability.total_bubbles, 2);
            assert_eq!(tx.identifiability.phased_bubbles, 0);
            assert!(
                tx.identifiability.identifiability_score < 1.0,
                "rank-degenerate unphased 2-bubble must have identifiability_score < 1.0, got {:?}",
                tx.identifiability
            );
            assert!(
                tx.identifiability.safe_core_frac < 1.0,
                "rank-degenerate 2-bubble must have safe_core_frac < 1.0, got {:?}",
                tx.identifiability
            );
        }

        // Case B: Same equal-abundance 2-bubble locus PHASED BY LONG READS (is_long_read = true)
        let lr_phased = vec![
            PhasedSubpath {
                edge_seq: smallvec![1, 3, 5, 7],
                counts_per_sample: vec![15.0, 0.0], // even partial 1-sample long read!
                is_gapped: false,
                is_long_read: true,
                expected_span_bp: 0,
                ..Default::default()
            },
            PhasedSubpath {
                edge_seq: smallvec![2, 4, 6, 8],
                counts_per_sample: vec![15.0, 0.0],
                is_gapped: false,
                is_long_read: true,
                expected_span_bp: 0,
                ..Default::default()
            },
        ];
        let g_lr = build_2_bubble(vec![20.0, 40.0], vec![20.0, 40.0], lr_phased);
        let out_lr = solve_nmf_flow(&g_lr, &mk_calib(2));
        assert_eq!(
            out_lr.len(),
            2,
            "long-read phasing must emit exactly 2 isoforms"
        );
        for tx in &out_lr {
            assert_eq!(tx.identifiability.total_bubbles, 2);
            assert_eq!(tx.identifiability.phased_bubbles, 2);
            assert!(
                (tx.identifiability.identifiability_score - 1.0).abs() < 1e-6,
                "long-read phased 2-bubble must have identifiability_score = 1.0, got {:?}",
                tx.identifiability
            );
            assert!((tx.identifiability.safe_core_frac - 1.0).abs() < 1e-6);
        }

        // Case C: Unphased 2-bubble locus resolved by CROSS-SAMPLE COVARIATION (rank 2!)
        let g_cov = build_2_bubble(vec![35.0, 5.0], vec![5.0, 35.0], vec![]);
        let out_cov = solve_nmf_flow(&g_cov, &mk_calib(2));
        assert_eq!(
            out_cov.len(),
            2,
            "covariation phasing must emit exactly 2 isoforms"
        );
        for tx in &out_cov {
            assert_eq!(tx.identifiability.total_bubbles, 2);
            assert_eq!(tx.identifiability.phased_bubbles, 2);
            assert!(
                (tx.identifiability.identifiability_score - 1.0).abs() < 1e-6,
                "covariation-phased 2-bubble must have identifiability_score = 1.0, got {:?}",
                tx.identifiability
            );
            assert!((tx.identifiability.safe_core_frac - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn recovers_1_of_12_rare_isoform_in_sample_11_on_mega_locus_without_starvation() {
        // 12-sample cohort on a 42-exon locus (> EXACT_FDSC_MAX_EXONS = 40 so column generation +
        // peel_bottleneck_spliced_paths_ws runs directly!).
        // - Samples 0..11 each express a shared backbone (0 -> 1 -> ... -> 41) PLUS sample-specific
        //   cassette alternatives in samples 0..10 (22+ paths total, overflowing old total_budget=24!).
        // - Sample 11 ALSO expresses a unique 1-of-12 rare isoform (skipping exon 20 directly 19 -> 21,
        //   AND a shorter nested isoform starting at exon 30 -> ... -> 41 with 0 incoming flow in s=11!).
        let n = 12usize;
        let num_exons = 42usize;
        let src = num_exons;
        let snk = num_exons + 1;

        let mut exon_covs = vec![vec![20.0f32; n]; num_exons];
        // Sample-specific cassette peaks for samples 0..10 on exons 2..=12 (causing distinct per-sample paths)
        for s in 0..11 {
            // Boost sample s on a distinct cassette skip s -> s+2
            exon_covs[s + 1][s] = 10.0; // half skips s+1 in sample s
        }
        // Sample 11: rare 1-of-12 skip of exon 20 (19 -> 21 at 18.0x)
        exon_covs[20][11] = 2.0; // 18x skips exon 20 in sample 11!
                                 // Sample 11: ALSO 1-of-12 shorter nested TSS starting at exon 30 (+25x ONLY in sample 11!)
        for cov_v in exon_covs.iter_mut().take(num_exons).skip(30) {
            cov_v[11] += 25.0;
        }

        let mut exons = Vec::with_capacity(num_exons);
        for (v, cov_v) in exon_covs.iter().enumerate().take(num_exons) {
            let p_tss = if v == 0 {
                0.9
            } else if v == 30 {
                0.35 // weak global p_tss, but 100% flow surplus in sample 11!
            } else {
                0.05
            };
            let p_tes = if v + 1 == num_exons { 0.9 } else { 0.05 };
            exons.push(mk_exon(
                v,
                (v as u32) * 500 + 100,
                (v as u32) * 500 + 300,
                cov_v.clone(),
                p_tss,
                p_tes,
            ));
        }

        let mut edges = Vec::new();
        let mut next_eid = 0usize;
        let mut add_e = |from: usize, to: usize, kind: EdgeKind, cov: Vec<f32>| {
            let id = next_eid;
            next_eid += 1;
            edges.push(mk_edge(id, from, to, kind, cov));
            id
        };

        add_e(src, 0, EdgeKind::SourceToExon, vec![20.0; n]);
        // Internal SourceToExon at exon 30 (only surplus in sample 11!)
        let mut s30_cov = vec![0.0; n];
        s30_cov[11] = 25.0;
        add_e(src, 30, EdgeKind::SourceToExon, s30_cov);

        for v in 0..(num_exons - 1) {
            let mut cov = vec![20.0f32; n];
            if (1..=11).contains(&v) {
                cov[v - 1] = 10.0;
            }
            if v <= 10 {
                cov[v] = 10.0;
            }
            if v == 19 || v == 20 {
                cov[11] = 2.0;
            }
            if v >= 30 {
                cov[11] += 25.0;
            }
            add_e(v, v + 1, EdgeKind::Splice, cov);
        }
        // Sample 0..10 unique skips (v -> v+2)
        for s in 0..11 {
            let mut sc = vec![0.0f32; n];
            sc[s] = 10.0;
            add_e(s, s + 2, EdgeKind::Splice, sc);
        }
        // Sample 11 rare 1-of-12 skip (19 -> 21)
        let mut rare_skip_cov = vec![0.0f32; n];
        rare_skip_cov[11] = 18.0;
        let rare_skip_eid = add_e(19, 21, EdgeKind::Splice, rare_skip_cov);

        let mut snk_cov = vec![20.0f32; n];
        snk_cov[11] += 25.0;
        add_e(num_exons - 1, snk, EdgeKind::ExonToSink, snk_cov);

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: (num_exons as u32) * 500 + 300,
            strand: Strand::Plus,
            source_node: src,
            sink_node: snk,
            exons,
            edges,
            locus_bg_per_sample: vec![0.05; n],
            ..Default::default()
        };
        let calib = mk_calib(n);
        let problem = FlowProblem::from_graph(&graph, &calib);
        let csr = CsrGraph::from_problem(&problem, &graph);

        // Verify bottleneck peeling DOES NOT starve sample 11!
        let seeds = peel_bottleneck_spliced_paths_ws(&problem, &graph, &csr, &[], 12);
        assert!(
            seeds.iter().any(|p| p.edges.contains(&rare_skip_eid)),
            "peel_bottleneck_spliced_paths_ws starved sample 11's rare 1-of-12 splice edge!"
        );
        // Verify exon 30 is NOT marked weak_start in sample 11 (per-sample flow surplus!)
        assert!(
            !csr.sample_is_weak_start(30, 11) || csr.min_in_frac[30] < 0.65,
            "1-of-12 nested TSS at exon 30 should reflect sample 11's flow surplus, min_in_frac={}",
            csr.min_in_frac[30]
        );

        // Full solve_nmf_flow recovers sample 11's rare 1-of-12 skipping isoform AND nested shorter isoform
        let out = solve_nmf_flow(&graph, &calib);
        let rare_intron = (19 * 500 + 300, 21 * 500 + 100);
        let rare_tx = out
            .iter()
            .find(|t| t.introns.contains(&rare_intron))
            .expect("1-of-12 rare skipping isoform in sample 11 must be recovered");
        assert!(
            rare_tx.weights_per_sample[11] >= 10.0,
            "rare isoform weight in sample 11 too low: {}",
            rare_tx.weights_per_sample[11]
        );
        let nested_tx = out.iter().find(|t| t.start == 30 * 500 + 100).expect(
            "1-of-12 shorter nested isoform starting at exon 30 in sample 11 must be recovered",
        );
        assert!(
            nested_tx.weights_per_sample[11] >= 15.0,
            "nested isoform weight in sample 11 too low: {}",
            nested_tx.weights_per_sample[11]
        );
        assert_eq!(nested_tx.samples_active, 1);
    }

    #[test]
    fn affinity_laplacian_prior_stabilizes_replicates_without_shrinking_1_of_n_tissue_isoform() {
        // 3 samples:
        //   s0, s1 = biological replicates of Tissue A (rna_rna_corr[0][1] = 0.96 > 0.85)
        //   s2     = distinct Tissue B (rna_rna_corr[2][0] = 0.15, [2][1] = 0.10 <= 0.85)
        // Isoform A (0 -> 1 -> 3): shared in Tissue A replicates with noisy observed depths [28.0, 12.0, 0.0]
        // Isoform B (0 -> 2 -> 3): 1-of-N tissue-specific ONLY in Tissue B (s2) at [0.0, 0.0, 20.0]!
        let exons = vec![
            mk_exon(0, 100, 300, vec![28.0, 12.0, 20.0], 0.9, 0.05),
            mk_exon(1, 500, 700, vec![28.0, 12.0, 0.0], 0.05, 0.05),
            mk_exon(2, 900, 1100, vec![0.0, 0.0, 20.0], 0.05, 0.05),
            mk_exon(3, 1400, 1600, vec![28.0, 12.0, 20.0], 0.05, 0.9),
        ];
        let edges = vec![
            mk_edge(0, 4, 0, EdgeKind::SourceToExon, vec![28.0, 12.0, 20.0]),
            mk_edge(1, 0, 1, EdgeKind::Splice, vec![28.0, 12.0, 0.0]),
            mk_edge(2, 1, 3, EdgeKind::Splice, vec![28.0, 12.0, 0.0]),
            mk_edge(3, 0, 2, EdgeKind::Splice, vec![0.0, 0.0, 20.0]),
            mk_edge(4, 2, 3, EdgeKind::Splice, vec![0.0, 0.0, 20.0]),
            mk_edge(5, 3, 5, EdgeKind::ExonToSink, vec![28.0, 12.0, 20.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1600,
            strand: Strand::Plus,
            source_node: 4,
            sink_node: 5,
            exons,
            edges,
            locus_bg_per_sample: vec![0.05; 3],
            ..Default::default()
        };

        let calib_no_aff = mk_calib(3);
        let mut calib_aff = mk_calib(3);
        calib_aff.affinity.rna_rna_corr = vec![
            vec![1.0, 0.96, 0.15],
            vec![0.96, 1.0, 0.10],
            vec![0.15, 0.10, 1.0],
        ];

        let prob_no = FlowProblem::from_graph(&graph, &calib_no_aff);
        let prob_yes = FlowProblem::from_graph(&graph, &calib_aff);
        assert!(!prob_no.has_affinity_prior);
        assert!(prob_yes.has_affinity_prior);
        assert!(prob_yes.aff_neighbors[2].is_empty());

        let paths = vec![
            prob_yes
                .build_flow_path(&graph, vec![0, 1, 2, 5], false, None)
                .unwrap(),
            prob_yes
                .build_flow_path(&graph, vec![0, 3, 4, 5], false, None)
                .unwrap(),
        ];

        let w_no = solve_irls_nnls(&prob_no, &graph, &paths, None);
        let w_yes = solve_irls_nnls(&prob_yes, &graph, &paths, None);

        // Replicate spread |w0 - w1| on Isoform A MUST strictly decrease under affinity coupling!
        let spread_no = (w_no[0][0] - w_no[0][1]).abs();
        let spread_yes = (w_yes[0][0] - w_yes[0][1]).abs();
        assert!(
            spread_yes < spread_no - 0.5,
            "affinity prior must stabilize replicate weights: spread_no={spread_no}, spread_yes={spread_yes}"
        );
        // Distinct tissue (s2) 1-of-N Isoform B MUST suffer ZERO shrinkage!
        assert!(
            (w_yes[1][2] - w_no[1][2]).abs() < 1e-12,
            "1-of-N tissue-specific isoform must experience ZERO shrinkage: no={} vs yes={}",
            w_no[1][2],
            w_yes[1][2]
        );
        assert!((w_yes[1][2] - 20.0).abs() < 1e-3);
        // Zero leakage into unexpressed Tissue B for Isoform A
        assert_eq!(w_yes[0][2], 0.0);
    }

    #[test]
    fn long_read_chains_seed_initial_paths_propagate_support_and_preserve_bit_determinism() {
        let exons = vec![
            mk_exon(0, 100, 300, vec![40.0], 0.9, 0.05),
            mk_exon(1, 500, 700, vec![20.0], 0.05, 0.05),
            mk_exon(2, 900, 1100, vec![20.0], 0.05, 0.05),
            mk_exon(3, 1500, 1800, vec![40.0], 0.05, 0.05),
            mk_exon(4, 2200, 2500, vec![20.0], 0.05, 0.9),
            mk_exon(5, 2800, 3100, vec![20.0], 0.05, 0.9),
        ];
        let edges = vec![
            mk_edge(0, 6, 0, EdgeKind::SourceToExon, vec![40.0]),
            mk_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
            mk_edge(2, 0, 2, EdgeKind::Splice, vec![20.0]),
            mk_edge(3, 1, 3, EdgeKind::Splice, vec![20.0]),
            mk_edge(4, 2, 3, EdgeKind::Splice, vec![20.0]),
            mk_edge(5, 3, 4, EdgeKind::Splice, vec![20.0]),
            mk_edge(6, 3, 5, EdgeKind::Splice, vec![20.0]),
            mk_edge(7, 4, 7, EdgeKind::ExonToSink, vec![20.0]),
            mk_edge(8, 5, 7, EdgeKind::ExonToSink, vec![20.0]),
        ];
        let lr_chains = vec![
            LongReadChain {
                start: 105,
                end: 2495,
                strand: Strand::Plus,
                introns: smallvec![(300, 500), (700, 1500), (1800, 2200)],
                support: 12.0,
                polya_support: 0.0, // pre-trimmed PacBio Iso-Seq (no polyA required!)
                five_prime_complete: 0.95,
                is_internal_priming_suspect: false,
            },
            LongReadChain {
                start: 100,
                end: 3100,
                strand: Strand::Plus,
                introns: smallvec![(300, 900), (1100, 1500), (1800, 2800)],
                support: 9.0,
                polya_support: 0.0,
                five_prime_complete: 0.90,
                is_internal_priming_suspect: false,
            },
            // Internal-priming suspect chain MUST be ignored!
            LongReadChain {
                start: 100,
                end: 3100,
                strand: Strand::Plus,
                introns: smallvec![(300, 500), (700, 1500), (1800, 2800)],
                support: 50.0,
                polya_support: 0.0,
                five_prime_complete: 0.50,
                is_internal_priming_suspect: true,
            },
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 3100,
            strand: Strand::Plus,
            source_node: 6,
            sink_node: 7,
            exons,
            edges,
            phased_subpaths: vec![
                PhasedSubpath {
                    edge_seq: smallvec![1, 3, 5],
                    counts_per_sample: vec![12.0],
                    is_gapped: false,
                    is_long_read: true,
                    expected_span_bp: 0,
                    ..Default::default()
                },
                PhasedSubpath {
                    edge_seq: smallvec![2, 4, 6],
                    counts_per_sample: vec![9.0],
                    is_gapped: false,
                    is_long_read: true,
                    expected_span_bp: 0,
                    ..Default::default()
                },
            ],
            long_read_chains: lr_chains,
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let calib = mk_calib(1);
        let problem = FlowProblem::from_graph(&graph, &calib);

        // Verify build_initial_paths seeds both valid long-read chains and skips internal-priming suspect
        let init = build_initial_paths(&problem, &graph);
        let init_edges: Vec<Vec<usize>> = init.iter().map(|p| p.edges.clone()).collect();
        assert!(init_edges.contains(&vec![0, 1, 3, 5, 7]));
        assert!(init_edges.contains(&vec![0, 2, 4, 6, 8]));
        assert!(!init_edges.contains(&vec![0, 1, 3, 6, 8]));

        // Verify long_read_support propagation and strict bit-determinism across repeated runs
        let out1 = solve_nmf_flow(&graph, &calib);
        let out2 = solve_nmf_flow(&graph, &calib);
        assert_eq!(
            out1, out2,
            "solve_nmf_flow must be strictly bit-deterministic"
        );
        assert_eq!(out1.len(), 2);
        let tx_a = out1
            .iter()
            .find(|t| t.introns == vec![(300, 500), (700, 1500), (1800, 2200)])
            .unwrap();
        let tx_b = out1
            .iter()
            .find(|t| t.introns == vec![(300, 900), (1100, 1500), (1800, 2800)])
            .unwrap();
        assert!((tx_a.long_read_support - 12.0).abs() < 1e-6);
        assert!((tx_b.long_read_support - 9.0).abs() < 1e-6);
        assert!((tx_a.identifiability.identifiability_score - 1.0).abs() < 1e-6);
        assert!((tx_b.identifiability.identifiability_score - 1.0).abs() < 1e-6);
    }

    #[test]
    fn pricing_overprediction_penalty_deterring_saturated_exon_superchain_hoarding() {
        // Upstream gene E0->E1 (already saturated/over-predicted at m=30 vs c=20)
        // connected by a weak 2x readthrough bridge E1->E2 to downstream gene E2->E3 (c=25, m=0).
        // Signed over-prediction penalty on saturated E0, E1 must push pricing DP to emit
        // clean downstream gene [E2->E3] instead of hoarding E0->E1->E2->E3 into a chimeric fusion!
        let exons = vec![
            mk_exon(0, 100, 300, vec![20.0], 0.9, 0.05),
            mk_exon(1, 500, 700, vec![20.0], 0.05, 0.85),
            mk_exon(2, 1200, 1400, vec![25.0], 0.85, 0.05),
            mk_exon(3, 1700, 1900, vec![25.0], 0.05, 0.9),
        ];
        let edges = vec![
            mk_edge(0, 4, 0, EdgeKind::SourceToExon, vec![20.0]),
            mk_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
            mk_edge(2, 1, 5, EdgeKind::ExonToSink, vec![20.0]),
            mk_edge(3, 1, 2, EdgeKind::Splice, vec![2.0]), // weak readthrough bridge
            mk_edge(4, 4, 2, EdgeKind::SourceToExon, vec![25.0]),
            mk_edge(5, 2, 3, EdgeKind::Splice, vec![25.0]),
            mk_edge(6, 3, 5, EdgeKind::ExonToSink, vec![25.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1900,
            strand: Strand::Plus,
            source_node: 4,
            sink_node: 5,
            exons,
            edges,
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let calib = mk_calib(1);
        let problem = FlowProblem::from_graph(&graph, &calib);
        let up_path = problem
            .build_flow_path(&graph, vec![0, 1, 2], false, None)
            .unwrap();
        // Existing upstream path over-predicts E0, E1 slightly (w = 30 vs obs = 20)
        let priced = price_next_path(&problem, &graph, &[up_path], &[vec![30.0]]);
        assert!(!priced.is_empty());
        assert_eq!(
            priced[0].edges,
            vec![4, 5, 6],
            "pricing DP with over-prediction penalty must pick clean downstream gene [4, 5, 6], got {:?}",
            priced[0].edges
        );
    }

    #[test]
    fn long_read_phasing_contradiction_penalty_blocks_chimera_in_pricing_dp() {
        // 2-bubble locus with unequal exon lengths (E1=1000bp, E5=1000bp vs E2=100bp, E4=100bp)
        // where unphased DP picks chimera [0,1,3,6,8,9]. Adding an is_long_read PhasedSubpath
        // on P1 [1, 3, 5, 7] MUST trigger the contradiction penalty in pricing DP and make
        // pricing DP select P1 [0, 1, 3, 5, 7, 9] FIRST instead of chimera!
        let exons = vec![
            mk_exon(0, 100, 300, vec![40.0], 0.9, 0.05),
            mk_exon(1, 500, 1500, vec![20.0], 0.05, 0.05), // long 1000bp
            mk_exon(2, 1800, 1900, vec![20.0], 0.05, 0.05), // short 100bp
            mk_exon(3, 2500, 3000, vec![40.0], 0.05, 0.05),
            mk_exon(4, 3400, 3500, vec![20.0], 0.05, 0.05), // short 100bp
            mk_exon(5, 4000, 5000, vec![20.0], 0.05, 0.05), // long 1000bp
            mk_exon(6, 5500, 5700, vec![40.0], 0.05, 0.9),
        ];
        let edges = vec![
            mk_edge(0, 7, 0, EdgeKind::SourceToExon, vec![40.0]),
            mk_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
            mk_edge(2, 0, 2, EdgeKind::Splice, vec![20.0]),
            mk_edge(3, 1, 3, EdgeKind::Splice, vec![20.0]),
            mk_edge(4, 2, 3, EdgeKind::Splice, vec![20.0]),
            mk_edge(5, 3, 4, EdgeKind::Splice, vec![20.0]),
            mk_edge(6, 3, 5, EdgeKind::Splice, vec![20.0]),
            mk_edge(7, 4, 6, EdgeKind::Splice, vec![20.0]),
            mk_edge(8, 5, 6, EdgeKind::Splice, vec![20.0]),
            mk_edge(9, 6, 8, EdgeKind::ExonToSink, vec![40.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 5700,
            strand: Strand::Plus,
            source_node: 7,
            sink_node: 8,
            exons,
            edges,
            phased_subpaths: vec![PhasedSubpath {
                edge_seq: smallvec![1, 3, 5, 7],
                counts_per_sample: vec![5.0],
                is_gapped: false,
                is_long_read: true,
                expected_span_bp: 0,
                ..Default::default()
            }],
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let calib = mk_calib(1);
        let problem = FlowProblem::from_graph(&graph, &calib);
        let priced = price_next_path(&problem, &graph, &[], &[]);
        assert!(!priced.is_empty());
        assert_eq!(
            priced[0].edges,
            vec![0, 1, 3, 5, 7, 9],
            "long-read contradiction penalty must make pricing DP prefer phased P1 over long-exon chimera, got {:?}",
            priced[0].edges
        );
    }

    #[test]
    fn exact_fdsc_enforces_strict_irls_budget_on_20_node_15_junction_locus() {
        // Mirrors the real ENCODE 20-node, 15-junction gene (`chr1:206035209-206097818`)
        // that previously burned 12.3s due to unbudgeted IRLS calls:
        // 20 exons with 3 consecutive bubbles + alt TSS/TES (32 valid paths <= 48) across 4 samples.
        // Verifies `irls_solves_used <= EXACT_FDSC_IRLS_BUDGET` (32) and completes in milliseconds!
        let n = 4usize;
        let num_exons = 20usize;
        let src = num_exons;
        let snk = num_exons + 1;
        let mut exons = Vec::with_capacity(num_exons);
        for v in 0..num_exons {
            let cov = match v {
                2 | 8 | 14 => vec![30.0, 25.0, 5.0, 5.0],
                3 | 9 | 15 => vec![5.0, 5.0, 30.0, 25.0],
                _ => vec![35.0, 30.0, 35.0, 30.0],
            };
            exons.push(mk_exon(
                v,
                (v as u32) * 1000 + 100,
                (v as u32) * 1000 + 300,
                cov,
                if v == 0 {
                    0.9
                } else if v == 1 {
                    0.5
                } else {
                    0.05
                },
                if v == 19 {
                    0.9
                } else if v == 18 {
                    0.5
                } else {
                    0.05
                },
            ));
        }

        let mut edges = Vec::new();
        let mut eid = 0usize;
        let mut add = |from: usize, to: usize, kind: EdgeKind, cov: Vec<f32>| {
            edges.push(mk_edge(eid, from, to, kind, cov));
            eid += 1;
        };
        let tot = vec![35.0, 30.0, 35.0, 30.0];
        let wa = vec![30.0, 25.0, 5.0, 5.0];
        let wb = vec![5.0, 5.0, 30.0, 25.0];

        add(src, 0, EdgeKind::SourceToExon, tot.clone());
        add(src, 1, EdgeKind::SourceToExon, tot.clone());
        add(0, 1, EdgeKind::Splice, tot.clone());
        // Bubble 1: 1 -> {2, 3} -> 4
        add(1, 2, EdgeKind::Splice, wa.clone());
        add(1, 3, EdgeKind::Splice, wb.clone());
        add(2, 4, EdgeKind::Splice, wa.clone());
        add(3, 4, EdgeKind::Splice, wb.clone());
        // Constitutive 4 -> 5 -> 6 -> 7
        add(4, 5, EdgeKind::Splice, tot.clone());
        add(5, 6, EdgeKind::Splice, tot.clone());
        add(6, 7, EdgeKind::Splice, tot.clone());
        // Bubble 2: 7 -> {8, 9} -> 10
        add(7, 8, EdgeKind::Splice, wa.clone());
        add(7, 9, EdgeKind::Splice, wb.clone());
        add(8, 10, EdgeKind::Splice, wa.clone());
        add(9, 10, EdgeKind::Splice, wb.clone());
        // Constitutive 10 -> 11 -> 12 -> 13
        add(10, 11, EdgeKind::Splice, tot.clone());
        add(11, 12, EdgeKind::Splice, tot.clone());
        add(12, 13, EdgeKind::Splice, tot.clone());
        // Bubble 3: 13 -> {14, 15} -> 16 -> 17 -> 18 -> 19
        add(13, 14, EdgeKind::Splice, wa.clone());
        add(13, 15, EdgeKind::Splice, wb.clone());
        add(14, 16, EdgeKind::Splice, wa);
        add(15, 16, EdgeKind::Splice, wb);
        add(16, 17, EdgeKind::Splice, tot.clone());
        add(17, 18, EdgeKind::Splice, tot.clone());
        add(18, 19, EdgeKind::Splice, tot.clone());
        add(18, snk, EdgeKind::ExonToSink, tot.clone());
        add(19, snk, EdgeKind::ExonToSink, tot);

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 20_300,
            strand: Strand::Plus,
            source_node: src,
            sink_node: snk,
            exons,
            edges,
            locus_bg_per_sample: vec![0.05; n],
            ..Default::default()
        };
        let calib = mk_calib(n);
        let problem = FlowProblem::from_graph(&graph, &calib);
        let csr = CsrGraph::from_problem(&problem, &graph);
        let mut ws = IrlsWorkspace::new();

        let exact = solve_exact_fdsc(&problem, &graph, &csr, &mut ws, &[])
            .expect("20-node 32-path locus must run under exact FDSC");
        assert!(
            exact.irls_solves_used <= EXACT_FDSC_IRLS_BUDGET,
            "exact FDSC exceeded strict IRLS budget: used {} > {}",
            exact.irls_solves_used,
            EXACT_FDSC_IRLS_BUDGET
        );
        assert_eq!(
            exact.paths.len(),
            2,
            "expected 2 covariation-phased 3-bubble isoforms"
        );
        assert!(exact.nb_deviance < 1.0);
    }

    #[test]
    fn phasing_contradicting_low_weight_crossover_is_pruned_and_never_certified_identifiable() {
        // Mirrors GENE_PHASE in track_c_v1_integration_test:
        // 2-bubble locus strongly phased by BOTH 18 long reads/isoform AND 9:1 covariation across N=4,
        // PLUS a slight Poisson sampling imbalance in Sample 0 (E2A slightly above E4A, E4B slightly
        // above E2B while E2B drops to 0.0 in Sample 0!) that can give chimera_ab a tiny cov=0.20 weight.
        // Verifies:
        // (1) compute_identifiability_certs NEVER certifies chimera_ab as identifiability_score == 1.0!
        // (2) solve_nmf_flow cleanly prunes the low-weight phasing-contradicting chimera_ab,
        //     emitting ONLY exact {phase_a, phase_b} with identifiability_score == 1.0!
        let exons = vec![
            mk_exon(0, 10_000, 10_220, vec![15.0, 15.0, 15.0, 15.0], 0.9, 0.05),
            mk_exon(1, 10_900, 11_100, vec![14.0, 13.5, 1.5, 1.5], 0.05, 0.05), // E2A (+0.5 noise in s0)
            mk_exon(2, 11_600, 11_800, vec![0.0, 1.5, 13.5, 13.5], 0.05, 0.05), // E2B (0 reads in s0!)
            mk_exon(3, 12_600, 13_850, vec![15.0, 15.0, 15.0, 15.0], 0.05, 0.05), // E3 (1250bp)
            mk_exon(4, 14_600, 14_850, vec![13.5, 13.5, 1.5, 1.5], 0.05, 0.9),  // E4A
            mk_exon(5, 15_400, 15_650, vec![0.5, 1.5, 13.5, 13.5], 0.05, 0.9), // E4B (+0.5 orphan in s0!)
        ];
        let edges = vec![
            mk_edge(
                0,
                6,
                0,
                EdgeKind::SourceToExon,
                vec![15.0, 15.0, 15.0, 15.0],
            ),
            mk_edge(1, 0, 1, EdgeKind::Splice, vec![14.0, 13.5, 1.5, 1.5]),
            mk_edge(2, 0, 2, EdgeKind::Splice, vec![0.0, 1.5, 13.5, 13.5]),
            mk_edge(3, 1, 3, EdgeKind::Splice, vec![14.0, 13.5, 1.5, 1.5]),
            mk_edge(4, 2, 3, EdgeKind::Splice, vec![0.0, 1.5, 13.5, 13.5]),
            mk_edge(5, 3, 4, EdgeKind::Splice, vec![13.5, 13.5, 1.5, 1.5]),
            mk_edge(6, 3, 5, EdgeKind::Splice, vec![0.5, 1.5, 13.5, 13.5]),
            mk_edge(7, 4, 7, EdgeKind::ExonToSink, vec![13.5, 13.5, 1.5, 1.5]),
            mk_edge(8, 5, 7, EdgeKind::ExonToSink, vec![0.5, 1.5, 13.5, 13.5]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 10_000,
            end: 15_650,
            strand: Strand::Plus,
            source_node: 6,
            sink_node: 7,
            exons,
            edges,
            phased_subpaths: vec![
                PhasedSubpath {
                    edge_seq: smallvec![1, 3, 5],
                    counts_per_sample: vec![18.0, 18.0, 18.0, 18.0],
                    is_gapped: false,
                    is_long_read: true,
                    expected_span_bp: 0,
                    ..Default::default()
                },
                PhasedSubpath {
                    edge_seq: smallvec![2, 4, 6],
                    counts_per_sample: vec![18.0, 18.0, 18.0, 18.0],
                    is_gapped: false,
                    is_long_read: true,
                    expected_span_bp: 0,
                    ..Default::default()
                },
            ],
            long_read_chains: vec![
                LongReadChain {
                    start: 10_000,
                    end: 14_850,
                    strand: Strand::Plus,
                    introns: smallvec![(10_220, 10_900), (11_100, 12_600), (13_850, 14_600)],
                    support: 18.0,
                    five_prime_complete: 1.0,
                    ..Default::default()
                },
                LongReadChain {
                    start: 10_000,
                    end: 15_650,
                    strand: Strand::Plus,
                    introns: smallvec![(10_220, 11_600), (11_800, 12_600), (13_850, 15_400)],
                    support: 18.0,
                    five_prime_complete: 1.0,
                    ..Default::default()
                },
            ],
            locus_bg_per_sample: vec![0.05; 4],
            ..Default::default()
        };
        let calib = mk_calib(4);
        let problem = FlowProblem::from_graph(&graph, &calib);
        let mut ws = IrlsWorkspace::new();

        // Part 1: Direct cert test if chimera_ab IS present alongside {phase_a, phase_b}
        let p_a = problem
            .build_flow_path(&graph, vec![0, 1, 3, 5, 7], false, None)
            .unwrap();
        let p_b = problem
            .build_flow_path(&graph, vec![0, 2, 4, 6, 8], false, None)
            .unwrap();
        let p_chim = problem
            .build_flow_path(&graph, vec![0, 1, 3, 6, 8], false, None)
            .unwrap();
        let fake_w = vec![
            vec![13.5, 13.5, 1.5, 1.5],
            vec![0.0, 1.5, 13.5, 13.5],
            vec![0.5, 0.0, 0.0, 0.0],
        ];
        let certs = compute_identifiability_certs(
            &problem,
            &graph,
            &mut ws,
            &[p_a, p_b, p_chim],
            &fake_w,
            true,
        );
        assert!((certs[0].identifiability_score - 1.0).abs() < 1e-6);
        assert!((certs[1].identifiability_score - 1.0).abs() < 1e-6);
        assert!(
            certs[2].identifiability_score < 1.0,
            "phasing-contradicting chimera_ab MUST NOT be certified identifiability=1.0, got {:?}",
            certs[2]
        );
        assert_eq!(certs[2].phased_bubbles, 0);

        // Part 2: End-to-end solve_nmf_flow prunes the cov=0.20/0.50 crossover chimera cleanly!
        let out = solve_nmf_flow(&graph, &calib);
        assert_eq!(
            out.len(),
            2,
            "low-weight phasing-contradicting crossover must be pruned, got {:?}",
            out.iter()
                .map(|t| (&t.introns, t.cov_mean, t.long_read_support))
                .collect::<Vec<_>>()
        );
        for tx in &out {
            assert!((tx.long_read_support - 18.0).abs() < 1e-6);
            assert!((tx.identifiability.identifiability_score - 1.0).abs() < 1e-6);
        }
    }
}
