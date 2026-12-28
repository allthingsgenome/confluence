//! Multi-sample covariation NMF-Flow (phased DAG column generation, IRLS-NNLS, exact MDL, canonical collapse).

pub mod collapse;
pub mod haplotype;
pub mod irls;
pub mod kinetics;
pub mod pricing;
pub mod safe_fdsc;

pub use collapse::{prune_and_collapse, prune_and_collapse_with_certs_ws, prune_and_collapse_ws};
pub use irls::{
    build_initial_paths, compute_path_components_ws, evaluate_insert_candidate_ws,
    evaluate_loo_masked_comp_ws, evaluate_loo_masked_ws, evaluate_loo_subproblem_ws,
    evaluate_objective, evaluate_objective_parts, evaluate_objective_parts_indexed,
    evaluate_objective_parts_ws, evaluate_swap1_rm_comp_ws, evaluate_swap1_rm_fast_ws,
    fragment_spanning_fraction, map_long_read_chain_to_edges, materialize_insert_w,
    materialize_swap1_fast_w, materialize_swap1_w, prepare_insert_base_ws, prepare_swap1_cand_ws,
    solve_irls_nnls, solve_irls_nnls_ws, splice_edge_zero_loss, FlowPath, FlowProblem,
    IrlsWorkspace,
};
pub use kinetics::{
    effective_transcript_length, normalize_candidate_half_lives, normalize_cohort_half_lives,
    refit_post_cutoff_quantification, solve_locus_kinetics,
};
pub use pricing::{
    compute_resid_flat_ws, compute_resid_mat, has_uncovered_splice_edges,
    has_uncovered_splice_edges_ws, peel_bottleneck_spliced_paths_ws, price_next_path,
    price_next_path_capped_ws, price_next_path_ws, price_unexplained_splice_paths,
    price_unexplained_splice_paths_ws, rescue_uncovered_splice_paths_ws, CsrGraph,
    PricingWorkspace,
};
pub use safe_fdsc::{compute_identifiability_certs, solve_exact_fdsc, ExactFdscResult};

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Default)]
pub struct FlowSolveProfile {
    pub exact_fdsc_ns: AtomicU64,
    pub round0_ns: AtomicU64,
    pub colgen_price_ns: AtomicU64,
    pub colgen_insert_ns: AtomicU64,
    pub colgen_swap1_ns: AtomicU64,
    pub colgen_swap2_ns: AtomicU64,
    pub rescue_ns: AtomicU64,
    pub prune_ns: AtomicU64,
    pub prune_loo_ns: AtomicU64,
    pub prune_prot_ns: AtomicU64,
    pub prune_chimera_ns: AtomicU64,
    pub prune_expand_ns: AtomicU64,
    pub prune_cert_ns: AtomicU64,
    pub prune_collapse_ns: AtomicU64,
    pub n_exact: AtomicU64,
    pub n_colgen_loci: AtomicU64,
    pub n_colgen_iters: AtomicU64,
    pub n_irls_calls: AtomicU64,
    pub n_prune_loo_calls: AtomicU64,
    pub n_prune_prot_calls: AtomicU64,
    pub n_cert_irls_calls: AtomicU64,
    pub n_snv_loci: AtomicU64,
    pub n_snv_sites_used: AtomicU64,
    pub n_snv_cis_emitted: AtomicU64,
    pub n_snv_trans_emitted: AtomicU64,
    pub n_snv_cert_paths: AtomicU64,
    pub n_snv_cert_bubbles: AtomicU64,
}

pub static FLOW_SOLVE_PROFILE: FlowSolveProfile = FlowSolveProfile {
    exact_fdsc_ns: AtomicU64::new(0),
    round0_ns: AtomicU64::new(0),
    colgen_price_ns: AtomicU64::new(0),
    colgen_insert_ns: AtomicU64::new(0),
    colgen_swap1_ns: AtomicU64::new(0),
    colgen_swap2_ns: AtomicU64::new(0),
    rescue_ns: AtomicU64::new(0),
    prune_ns: AtomicU64::new(0),
    prune_loo_ns: AtomicU64::new(0),
    prune_prot_ns: AtomicU64::new(0),
    prune_chimera_ns: AtomicU64::new(0),
    prune_expand_ns: AtomicU64::new(0),
    prune_cert_ns: AtomicU64::new(0),
    prune_collapse_ns: AtomicU64::new(0),
    n_exact: AtomicU64::new(0),
    n_colgen_loci: AtomicU64::new(0),
    n_colgen_iters: AtomicU64::new(0),
    n_irls_calls: AtomicU64::new(0),
    n_prune_loo_calls: AtomicU64::new(0),
    n_prune_prot_calls: AtomicU64::new(0),
    n_cert_irls_calls: AtomicU64::new(0),
    n_snv_loci: AtomicU64::new(0),
    n_snv_sites_used: AtomicU64::new(0),
    n_snv_cis_emitted: AtomicU64::new(0),
    n_snv_trans_emitted: AtomicU64::new(0),
    n_snv_cert_paths: AtomicU64::new(0),
    n_snv_cert_bubbles: AtomicU64::new(0),
};

#[inline]
pub(crate) fn flow_prof_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("CONFLUENCE_PROFILE").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

#[inline]
pub(crate) fn flow_prof_now() -> Option<Instant> {
    if flow_prof_enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

use crate::types::{
    CandidateTranscript, CohortCalibration, EdgeKind, SpliceGraph, MAX_LOCUS_PATHS_CAP,
};

type BestFlowMove = Option<(f64, f64, Vec<FlowPath>, Vec<Vec<f64>>)>;

/// Runs Multi-Sample Covariation NMF-Flow on a `SpliceGraph`:
/// 1. Seeds initial candidate set `P_0` (`-G` guides + highest-support phasing-consistent path).
/// 2. Iterates column generation:
///    - Master problem: decoupled per-sample NB IRLS-NNLS (`solve_irls_nnls`).
///    - Pricing subproblem: NB gradient matrix -> top-2 SVD + top residual samples -> bounded
///      phasing-aware longest-path DAG DP (`MAX_PHASING_SPAN_EXONS = 6`, `BEAM_WIDTH = 16`).
///    - When greedy pricing fails to lower `J` or uncovered positive-residual `Splice` edges
///      remain, invokes `price_unexplained_splice_paths` to recover clean individual isoforms.
///    - Accepts candidate `p*` iff `\Delta \mathcal{J} < 0` (including 1-for-1 basis swaps up to
///      `paths.len() <= 64`, and 2-for-1 chimera splits when breaking a super-path lowers `\mathcal{J}`)
///      up to `K <= min(MAX_LOCUS_PATHS_CAP, 4 * |V| + 64)`.
/// 3. Backward leave-one-out MDL pruning + same-intron-chain collapsing & `-G` precedence.
/// 4. Returns deterministically sorted `Vec<CandidateTranscript>`.
pub fn solve_nmf_flow(graph: &SpliceGraph, calib: &CohortCalibration) -> Vec<CandidateTranscript> {
    if graph.exons.is_empty() {
        return Vec::new();
    }

    let problem = FlowProblem::from_graph(graph, calib);
    let max_k = MAX_LOCUS_PATHS_CAP.min(4 * graph.exons.len() + 64);

    let mut paths = build_initial_paths(&problem, graph);
    if paths.is_empty() {
        return Vec::new();
    }

    let csr = CsrGraph::from_problem(&problem, graph);
    let mut price_ws = PricingWorkspace::new(&problem, graph);
    let mut irls_ws = IrlsWorkspace::new();

    // Exact Small/Medium-Locus FDSC Solver (|V| <= 40 & bounded DAG path count <= 256):
    // Escapes greedy column-generation local optima via exact subpath-consistent enumeration,
    // low-cardinality subset selection, and 2-for-2 bubble-crossover swap refinement.
    let mut solver_exact = false;
    let mut w: Vec<Vec<f64>>;

    let t_exact = flow_prof_now();
    let exact_opt = solve_exact_fdsc(&problem, graph, &csr, &mut irls_ws, &paths);
    if let Some(t) = t_exact {
        FLOW_SOLVE_PROFILE
            .exact_fdsc_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if let Some(exact_res) = exact_opt {
        if flow_prof_enabled() {
            FLOW_SOLVE_PROFILE.n_exact.fetch_add(1, Ordering::Relaxed);
        }
        paths = exact_res.paths;
        w = exact_res.weights;
        solver_exact = true;
    } else {
        if flow_prof_enabled() {
            FLOW_SOLVE_PROFILE
                .n_colgen_loci
                .fetch_add(1, Ordering::Relaxed);
        }
        let t_r0 = flow_prof_now();
        w = solve_irls_nnls_ws(&mut irls_ws, &problem, graph, &paths, None);
        let (mut j_cur, mut nb_cur) =
            evaluate_objective_parts_indexed(&mut irls_ws, &problem, &paths, &w);

        // Round 0: Bottleneck-capacity flow peeling seeds (scaling budget with cohort size N)
        // so high-depth direct-splice & 1-of-N sample-specific paths enter cand_pool early.
        if paths.len() < max_k {
            let bn_seeds = 12usize.max(problem.n_samples.min(32));
            for cand in peel_bottleneck_spliced_paths_ws(&problem, graph, &csr, &paths, bn_seeds) {
                if paths.len() >= max_k {
                    break;
                }
                paths.push(cand);
                let trial_w = solve_irls_nnls_ws(&mut irls_ws, &problem, graph, &paths, Some(&w));
                let (trial_j, trial_nb) =
                    evaluate_objective_parts_indexed(&mut irls_ws, &problem, &paths, &trial_w);
                if trial_j < j_cur - 1e-6 {
                    w = trial_w;
                    j_cur = trial_j;
                    nb_cur = trial_nb;
                } else {
                    let _ = paths.pop();
                }
            }
        }

        // Seed top unexplained splice-edge paths early if initial_paths leaves high-support splice edges uncovered
        if paths.len() < max_k {
            compute_resid_flat_ws(&problem, graph, &mut price_ws, &paths, &w);
            if has_uncovered_splice_edges_ws(&csr, &mut price_ws, &paths) {
                for cand in
                    price_unexplained_splice_paths_ws(&problem, graph, &csr, &mut price_ws, &paths)
                        .into_iter()
                        .take(4)
                {
                    if paths.len() >= max_k {
                        break;
                    }
                    paths.push(cand);
                    let trial_w =
                        solve_irls_nnls_ws(&mut irls_ws, &problem, graph, &paths, Some(&w));
                    let (trial_j, trial_nb) =
                        evaluate_objective_parts_indexed(&mut irls_ws, &problem, &paths, &trial_w);
                    if trial_j < j_cur - 1e-6 {
                        w = trial_w;
                        j_cur = trial_j;
                        nb_cur = trial_nb;
                    } else {
                        let _ = paths.pop();
                    }
                }
            }
        }

        if let Some(t) = t_r0 {
            FLOW_SOLVE_PROFILE
                .round0_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let mut swap_paths: Vec<FlowPath> = Vec::new();
        let mut w_swap: Vec<Vec<f64>> = Vec::new();
        let mut node_stamp: Vec<u32> = vec![0u32; graph.exons.len() + 2];
        let mut stamp: u32 = 0;
        let colgen_cand_cap = 10usize.max(problem.n_samples.min(32));
        let colgen_eval_cap = (colgen_cand_cap + 4).min(36);

        while paths.len() < max_k {
            let t_pr = flow_prof_now();
            if flow_prof_enabled() {
                FLOW_SOLVE_PROFILE
                    .n_colgen_iters
                    .fetch_add(1, Ordering::Relaxed);
            }
            let mut candidates: Vec<FlowPath> = price_next_path_capped_ws(
                &problem,
                graph,
                &csr,
                &mut price_ws,
                &paths,
                &w,
                colgen_cand_cap,
            );

            let has_uncov = has_uncovered_splice_edges_ws(&csr, &mut price_ws, &paths);
            let mut unexp_cands: Vec<FlowPath> = Vec::new();
            if has_uncov {
                unexp_cands =
                    price_unexplained_splice_paths_ws(&problem, graph, &csr, &mut price_ws, &paths);
                let mut seen_edges: HashSet<Vec<usize>> =
                    candidates.iter().map(|p| p.edges.clone()).collect();
                for uc in &unexp_cands {
                    if seen_edges.insert(uc.edges.clone()) {
                        candidates.push(uc.clone());
                    }
                }
            }

            if candidates.is_empty() {
                if let Some(t) = t_pr {
                    FLOW_SOLVE_PROFILE
                        .colgen_price_ns
                        .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                break;
            }
            if let Some(t) = t_pr {
                FLOW_SOLVE_PROFILE
                    .colgen_price_ns
                    .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // Best move: first check pure insertions (P U {cand}); only if no pure insertion lowers J,
            // evaluate targeted 1-for-1 swaps with overlapping non-guide paths (warm-started) and 2-for-1 splits.
            let t_ins = flow_prof_now();
            let mut best_move: BestFlowMove = None;
            let mut nb_reducing_cands: Vec<(FlowPath, f64)> = Vec::new();

            if paths.is_empty() {
                let mut trial_paths = Vec::with_capacity(1);
                for cand in candidates.into_iter().take(colgen_eval_cap) {
                    if flow_prof_enabled() {
                        FLOW_SOLVE_PROFILE
                            .n_irls_calls
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    trial_paths.push(cand);
                    let trial_w =
                        solve_irls_nnls_ws(&mut irls_ws, &problem, graph, &trial_paths, Some(&w));
                    let (trial_j, trial_nb) = evaluate_objective_parts_indexed(
                        &mut irls_ws,
                        &problem,
                        &trial_paths,
                        &trial_w,
                    );

                    if trial_j < j_cur - 1e-6 {
                        if best_move
                            .as_ref()
                            .map(|(bj, _, _, _)| trial_j < *bj)
                            .unwrap_or(true)
                        {
                            best_move = Some((trial_j, trial_nb, trial_paths.clone(), trial_w));
                        }
                        trial_paths.pop();
                    } else {
                        let cand_back = trial_paths.pop().unwrap();
                        if trial_nb < nb_cur - 0.5 {
                            nb_reducing_cands.push((cand_back, trial_nb));
                        }
                    }
                }
            } else {
                prepare_insert_base_ws(&mut irls_ws, &problem, graph, &paths, &w);
                let base_k = paths.len();
                let n_samps = problem.n_samples;
                for cand in candidates.into_iter().take(colgen_eval_cap) {
                    if flow_prof_enabled() {
                        FLOW_SOLVE_PROFILE
                            .n_irls_calls
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    let (trial_j, trial_nb) = evaluate_insert_candidate_ws(
                        &mut irls_ws,
                        &problem,
                        graph,
                        &paths,
                        &w,
                        &cand,
                    );

                    if trial_j < j_cur - 1e-6 {
                        if best_move
                            .as_ref()
                            .map(|(bj, _, _, _)| trial_j < *bj)
                            .unwrap_or(true)
                        {
                            let mut next_paths = Vec::with_capacity(base_k + 1);
                            next_paths.extend_from_slice(&paths);
                            next_paths.push(cand);
                            let trial_w = materialize_insert_w(&irls_ws, &w, base_k, n_samps);
                            best_move = Some((trial_j, trial_nb, next_paths, trial_w));
                        }
                    } else if trial_nb < nb_cur - 0.5 {
                        nb_reducing_cands.push((cand, trial_nb));
                    }
                }
            }

            if let Some(t) = t_ins {
                FLOW_SOLVE_PROFILE
                    .colgen_insert_ns
                    .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            let t_s1 = flow_prof_now();
            if best_move.is_none()
                && !paths.is_empty()
                && paths.len() <= 64
                && !nb_reducing_cands.is_empty()
            {
                let n_samps = problem.n_samples;
                let n_edges = graph.edges.len();
                let mut splice_cov_cnt = vec![0u16; n_edges];
                for p in &paths {
                    for &eid in &p.non_contig_edges {
                        if graph.edges[eid].kind == EdgeKind::Splice {
                            splice_cov_cnt[eid] = splice_cov_cnt[eid].saturating_add(1);
                        }
                    }
                }
                let mut sole_edge_loss = vec![0.0f64; n_edges];
                for (eid, &cnt) in splice_cov_cnt.iter().enumerate() {
                    if cnt == 1 {
                        sole_edge_loss[eid] = splice_edge_zero_loss(&irls_ws, &problem, eid);
                    }
                }
                let mut edge_cand_stamp = vec![0u32; n_edges];
                let mut ec_stamp = 0u32;
                let max_rm_bic = (n_samps as f64).sqrt() * 0.15 * problem.m_eff.ln();

                for (cand, cand_nb) in nb_reducing_cands.into_iter().take(4) {
                    let min_shared = cand.nodes.len().min(2);
                    stamp = stamp.wrapping_add(1);
                    if stamp == 0 {
                        node_stamp.fill(0);
                        stamp = 1;
                    }
                    for &nid in &cand.nodes {
                        if let Some(slot) = node_stamp.get_mut(nid) {
                            *slot = stamp;
                        }
                    }
                    let any_rm = paths.iter().any(|p| {
                        !p.is_guide_seeded
                            && p.nodes
                                .iter()
                                .filter(|&&nid| node_stamp.get(nid).copied().unwrap_or(0) == stamp)
                                .count()
                                >= min_shared
                    });
                    if !any_rm {
                        continue;
                    }
                    ec_stamp = ec_stamp.wrapping_add(1);
                    if ec_stamp == 0 {
                        edge_cand_stamp.fill(0);
                        ec_stamp = 1;
                    }
                    for &eid in &cand.non_contig_edges {
                        edge_cand_stamp[eid] = ec_stamp;
                    }
                    let nb_headroom = (nb_cur - cand_nb).max(0.0);
                    prepare_swap1_cand_ws(&mut irls_ws, &problem, graph, &cand);

                    for rm in 0..paths.len() {
                        if paths[rm].is_guide_seeded {
                            continue;
                        }
                        let shared = paths[rm]
                            .nodes
                            .iter()
                            .filter(|&&nid| node_stamp.get(nid).copied().unwrap_or(0) == stamp)
                            .count();
                        if shared < min_shared {
                            continue;
                        }
                        let mut uncovered_loss = 0.0f64;
                        for &eid in &paths[rm].non_contig_edges {
                            if splice_cov_cnt[eid] == 1 && edge_cand_stamp[eid] != ec_stamp {
                                uncovered_loss += sole_edge_loss[eid];
                            }
                        }
                        let rm_max_pen =
                            paths[rm].pen_end + 0.35 * paths[rm].struct_mdl + max_rm_bic;
                        if uncovered_loss > rm_max_pen + nb_headroom + 25.0 {
                            continue;
                        }
                        if flow_prof_enabled() {
                            FLOW_SOLVE_PROFILE
                                .n_irls_calls
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        let (swap_j, swap_nb) = evaluate_swap1_rm_fast_ws(
                            &mut irls_ws,
                            &problem,
                            &paths,
                            &w,
                            &cand,
                            rm,
                        );
                        if swap_j < j_cur - 1e-6
                            && best_move
                                .as_ref()
                                .map(|(bj, _, _, _)| swap_j < *bj)
                                .unwrap_or(true)
                        {
                            let (next_paths, next_w) =
                                materialize_swap1_fast_w(&irls_ws, &paths, &w, &cand, rm, n_samps);
                            best_move = Some((swap_j, swap_nb, next_paths, next_w));
                        }
                    }
                }
            }

            if let Some(t) = t_s1 {
                FLOW_SOLVE_PROFILE
                    .colgen_swap1_ns
                    .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // Fallback 2-for-1 chimera/super-path split if 1-for-1 failed and uncovered splice paths remain
            let t_s2 = flow_prof_now();
            if best_move.is_none() && unexp_cands.len() >= 2 && paths.len() <= 48 {
                let top_u: Vec<FlowPath> = unexp_cands.into_iter().take(4).collect();
                'chimera: for rm in 0..paths.len() {
                    if paths[rm].is_guide_seeded {
                        continue;
                    }
                    stamp = stamp.wrapping_add(1);
                    if stamp == 0 {
                        node_stamp.fill(0);
                        stamp = 1;
                    }
                    for &nid in &paths[rm].nodes {
                        if let Some(slot) = node_stamp.get_mut(nid) {
                            *slot = stamp;
                        }
                    }
                    for a in 0..top_u.len() {
                        let min_a = top_u[a].nodes.len().min(2);
                        if top_u[a]
                            .nodes
                            .iter()
                            .filter(|&&nid| node_stamp.get(nid).copied().unwrap_or(0) == stamp)
                            .count()
                            < min_a
                        {
                            continue;
                        }
                        for b in (a + 1)..top_u.len() {
                            let min_b = top_u[b].nodes.len().min(2);
                            if top_u[b]
                                .nodes
                                .iter()
                                .filter(|&&nid| node_stamp.get(nid).copied().unwrap_or(0) == stamp)
                                .count()
                                < min_b
                            {
                                continue;
                            }
                            if collapse::path_pair_splits_weak_internal(
                                graph, &paths[rm], &top_u[a], &top_u[b],
                            ) {
                                continue;
                            }
                            swap_paths.clear();
                            w_swap.clear();
                            for (i, p) in paths.iter().enumerate() {
                                if i != rm {
                                    swap_paths.push(p.clone());
                                    w_swap.push(w[i].clone());
                                }
                            }
                            swap_paths.push(top_u[a].clone());
                            swap_paths.push(top_u[b].clone());
                            if flow_prof_enabled() {
                                FLOW_SOLVE_PROFILE
                                    .n_irls_calls
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            let swap_w = solve_irls_nnls_ws(
                                &mut irls_ws,
                                &problem,
                                graph,
                                &swap_paths,
                                Some(&w_swap),
                            );
                            let (swap_j, swap_nb) = evaluate_objective_parts_indexed(
                                &mut irls_ws,
                                &problem,
                                &swap_paths,
                                &swap_w,
                            );
                            if swap_j < j_cur - 1e-6 {
                                if best_move
                                    .as_ref()
                                    .map(|(bj, _, _, _)| swap_j < *bj)
                                    .unwrap_or(true)
                                {
                                    best_move = Some((swap_j, swap_nb, swap_paths.clone(), swap_w));
                                }
                                break 'chimera;
                            }
                        }
                    }
                }
            }

            if let Some(t) = t_s2 {
                FLOW_SOLVE_PROFILE
                    .colgen_swap2_ns
                    .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            if let Some((new_j, new_nb, new_paths, new_w)) = best_move {
                paths = new_paths;
                w = new_w;
                j_cur = new_j;
                nb_cur = new_nb;
            } else {
                break;
            }
        }

        // Budgeted 2-for-2 bubble-crossover swap refinement on mega-loci (where exact FDSC was skipped):
        // escapes greedy column-generation chimera traps while strictly lowering exact NB+MDL objective J.
        if paths.len() >= 2 && paths.len() <= 48 {
            refine_colgen_2for2_swaps(
                &problem,
                graph,
                &mut irls_ws,
                &mut paths,
                &mut w,
                &mut j_cur,
                &mut nb_cur,
            );
        }
    }

    // Post-ColGen Uncovered Splice Edge Rescue (batched IRLS):
    // Ensure every kept Splice edge with positive expression is covered by at least one
    // IRLS-supported candidate path so PathScorerNet + collapse decide final emission.
    let t_res = flow_prof_now();
    if paths.len() < max_k {
        compute_resid_flat_ws(&problem, graph, &mut price_ws, &paths, &w);
        if has_uncovered_splice_edges_ws(&csr, &mut price_ws, &paths) {
            let mut covered_edges = vec![false; graph.edges.len()];
            for p in &paths {
                for &eid in &p.edges {
                    if eid < covered_edges.len() {
                        covered_edges[eid] = true;
                    }
                }
            }
            let rescued =
                rescue_uncovered_splice_paths_ws(&problem, graph, &csr, &mut price_ws, &paths);
            let max_add = (max_k - paths.len()).min(32);
            let mut batch: Vec<FlowPath> = Vec::with_capacity(max_add);
            for cand in rescued {
                if batch.len() >= max_add {
                    break;
                }
                let adds_uncovered = cand
                    .edges
                    .iter()
                    .any(|&eid| graph.edges[eid].kind == EdgeKind::Splice && !covered_edges[eid]);
                if !adds_uncovered {
                    continue;
                }
                for &eid in &cand.edges {
                    if eid < covered_edges.len() {
                        covered_edges[eid] = true;
                    }
                }
                batch.push(cand);
            }
            if !batch.is_empty() {
                let orig_k = paths.len();
                let mut trial_paths = paths.clone();
                trial_paths.extend(batch);
                let trial_w =
                    solve_irls_nnls_ws(&mut irls_ws, &problem, graph, &trial_paths, Some(&w));
                let mut kept_any = false;
                let mut dropped_any = false;
                let mut next_paths = trial_paths[..orig_k].to_vec();
                let mut next_w = trial_w[..orig_k].to_vec();
                let rescue_min_w = 0.25 * (1.0 - 0.8 * calib.low_depth_alpha() as f64);
                for idx in orig_k..trial_paths.len() {
                    if trial_w[idx].iter().any(|&v| v >= rescue_min_w) {
                        next_paths.push(trial_paths[idx].clone());
                        next_w.push(trial_w[idx].clone());
                        kept_any = true;
                    } else {
                        dropped_any = true;
                    }
                }
                if kept_any {
                    paths = next_paths;
                    w = if dropped_any {
                        solve_irls_nnls_ws(&mut irls_ws, &problem, graph, &paths, Some(&next_w))
                    } else {
                        next_w
                    };
                }
            }
        }
    }

    if let Some(t) = t_res {
        FLOW_SOLVE_PROFILE
            .rescue_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    let t_prn = flow_prof_now();
    let res = prune_and_collapse_with_certs_ws(
        &problem,
        graph,
        &mut irls_ws,
        paths,
        w,
        calib,
        solver_exact,
    );
    if let Some(t) = t_prn {
        FLOW_SOLVE_PROFILE
            .prune_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    res
}

/// Strictly budgeted 2-for-2 bubble-crossover swap refinement for column-generation loci
/// (`|V| > EXACT_FDSC_MAX_EXONS` or path count `> EXACT_FDSC_MAX_PATHS`).
/// Evaluates at most 12 IRLS solves per locus and accepts only moves with `swap_j < j_cur - 1e-6`.
fn refine_colgen_2for2_swaps(
    problem: &FlowProblem,
    graph: &SpliceGraph,
    ws: &mut IrlsWorkspace,
    paths: &mut Vec<FlowPath>,
    w: &mut Vec<Vec<f64>>,
    j_cur: &mut f64,
    nb_cur: &mut f64,
) {
    const MAX_2FOR2_IRLS: usize = 12;
    let n = problem.n_samples;
    if n == 0 || paths.len() < 2 {
        return;
    }

    let mut irls_used = 0usize;
    for _round in 0..2 {
        if irls_used >= MAX_2FOR2_IRLS || paths.len() < 2 {
            break;
        }
        let mut ranked: Vec<(f64, usize)> = (0..paths.len())
            .filter_map(|i| {
                let p = &paths[i];
                if p.is_guide_seeded || p.non_contig_edges.len() < 2 || p.nodes.len() < 3 {
                    return None;
                }
                let mw = w[i].iter().copied().fold(0.0f64, f64::max);
                if mw >= 0.5 {
                    Some((mw, i))
                } else {
                    None
                }
            })
            .collect();
        if ranked.len() < 2 {
            break;
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(10);

        let existing_set: HashSet<&[usize]> = paths.iter().map(|p| p.edges.as_slice()).collect();
        let mut tested: HashSet<(usize, usize, Vec<usize>, Vec<usize>)> = HashSet::new();
        let mut best_move: BestFlowMove = None;

        'outer: for ra in 0..ranked.len() {
            let a = ranked[ra].1;
            let pa = &paths[a];
            let pa_has_ri = pa
                .non_contig_edges
                .iter()
                .any(|&eid| graph.edges[eid].kind == EdgeKind::RetainedIntron);
            if pa_has_ri {
                continue;
            }
            for &(_, b) in ranked.iter().skip(ra + 1) {
                let pb = &paths[b];
                // Restrict colgen 2-for-2 swaps strictly to same-endpoint (TSS & TES) internal AS
                // crossovers without retained introns so full-length transcripts are never truncated
                // or swapped into intron-retaining fragments (e.g. CRY1, CNPY2-AS1).
                if pa.nodes[0] != pb.nodes[0] || pa.nodes.last() != pb.nodes.last() {
                    continue;
                }
                if pb
                    .non_contig_edges
                    .iter()
                    .any(|&eid| graph.edges[eid].kind == EdgeKind::RetainedIntron)
                {
                    continue;
                }
                let co_expr = (0..n).any(|s| w[a][s] >= 0.5 && w[b][s] >= 0.5);
                if !co_expr {
                    continue;
                }
                for idx_a in 1..pa.nodes.len().saturating_sub(1) {
                    let v = pa.nodes[idx_a];
                    for idx_b in 1..pb.nodes.len().saturating_sub(1) {
                        if pb.nodes[idx_b] != v {
                            continue;
                        }
                        if irls_used >= MAX_2FOR2_IRLS {
                            break 'outer;
                        }
                        if pa.edges[..=idx_a] == pb.edges[..=idx_b]
                            || pa.edges[idx_a + 1..] == pb.edges[idx_b + 1..]
                        {
                            continue;
                        }
                        let mut c1_edges =
                            Vec::with_capacity(idx_a + 1 + pb.edges.len() - (idx_b + 1));
                        c1_edges.extend_from_slice(&pa.edges[..=idx_a]);
                        c1_edges.extend_from_slice(&pb.edges[idx_b + 1..]);

                        let mut c2_edges =
                            Vec::with_capacity(idx_b + 1 + pa.edges.len() - (idx_a + 1));
                        c2_edges.extend_from_slice(&pb.edges[..=idx_b]);
                        c2_edges.extend_from_slice(&pa.edges[idx_a + 1..]);

                        if c1_edges == c2_edges
                            || existing_set.contains(c1_edges.as_slice())
                            || existing_set.contains(c2_edges.as_slice())
                        {
                            continue;
                        }
                        let (lo_e, hi_e) = if c1_edges <= c2_edges {
                            (c1_edges, c2_edges)
                        } else {
                            (c2_edges, c1_edges)
                        };
                        if !tested.insert((a, b, lo_e.clone(), hi_e.clone())) {
                            continue;
                        }
                        let (Some(c1), Some(c2)) = (
                            problem.build_flow_path(graph, lo_e, false, None),
                            problem.build_flow_path(graph, hi_e, false, None),
                        ) else {
                            continue;
                        };
                        // Never allow a 2-for-2 crossover to chop a full-length transcript into two
                        // truncated fragments across a weak internal boundary.
                        if collapse::path_pair_splits_weak_internal(graph, pa, &c1, &c2)
                            || collapse::path_pair_splits_weak_internal(graph, pb, &c1, &c2)
                        {
                            continue;
                        }
                        // Also require both crossovers to preserve full span or share genuine boundaries
                        let p_start_of = |p: &FlowPath| -> f32 {
                            let fv = p.nodes[0];
                            match graph.strand {
                                crate::types::Strand::Minus => graph.exons[fv].p_tes,
                                _ => graph.exons[fv].p_tss,
                            }
                        };
                        let p_end_of = |p: &FlowPath| -> f32 {
                            let lv = *p.nodes.last().unwrap();
                            match graph.strand {
                                crate::types::Strand::Minus => graph.exons[lv].p_tss,
                                _ => graph.exons[lv].p_tes,
                            }
                        };
                        let a_is_longer = pa.nodes[0] < pb.nodes[0]
                            && *pa.nodes.last().unwrap() > *pb.nodes.last().unwrap();
                        let b_is_longer = pb.nodes[0] < pa.nodes[0]
                            && *pb.nodes.last().unwrap() > *pa.nodes.last().unwrap();
                        if (a_is_longer && (p_start_of(pb) < 0.55 || p_end_of(pb) < 0.55))
                            || (b_is_longer && (p_start_of(pa) < 0.55 || p_end_of(pa) < 0.55))
                        {
                            continue;
                        }
                        let mut trial_paths = Vec::with_capacity(paths.len());
                        let mut trial_w_init = Vec::with_capacity(paths.len());
                        for i in 0..paths.len() {
                            if i != a && i != b {
                                trial_paths.push(paths[i].clone());
                                trial_w_init.push(w[i].clone());
                            }
                        }
                        let avg_w: Vec<f64> = (0..n).map(|s| 0.5 * (w[a][s] + w[b][s])).collect();
                        trial_paths.push(c1);
                        trial_w_init.push(avg_w.clone());
                        trial_paths.push(c2);
                        trial_w_init.push(avg_w);

                        if flow_prof_enabled() {
                            FLOW_SOLVE_PROFILE
                                .n_irls_calls
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        let trial_w = solve_irls_nnls_ws(
                            ws,
                            problem,
                            graph,
                            &trial_paths,
                            Some(&trial_w_init),
                        );
                        let (trial_j, trial_nb) =
                            evaluate_objective_parts_indexed(ws, problem, &trial_paths, &trial_w);
                        irls_used += 1;

                        if trial_j < *j_cur - 2.0
                            && best_move
                                .as_ref()
                                .map(|(bj, _, _, _)| trial_j < *bj)
                                .unwrap_or(true)
                        {
                            best_move = Some((trial_j, trial_nb, trial_paths, trial_w));
                        }
                    }
                }
            }
        }

        if let Some((new_j, new_nb, new_paths, new_w)) = best_move {
            *paths = new_paths;
            *w = new_w;
            *j_cur = new_j;
            *nb_cur = new_nb;
        } else {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        CohortCalibration, EdgeKind, ExonNode, GraphEdge, GuideTranscript, PhasedSubpath,
        RnaCalibration, SpliceGraph, Strand,
    };
    use smallvec::smallvec;

    fn make_exon(
        id: usize,
        start: u32,
        end: u32,
        cov: Vec<f32>,
        p_tss: f32,
        p_tes: f32,
    ) -> ExonNode {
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

    fn make_edge(id: usize, from: usize, to: usize, kind: EdgeKind, cov: Vec<f32>) -> GraphEdge {
        let junc_support = cov_sum(&cov);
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

    fn cov_sum(v: &[f32]) -> f32 {
        v.iter().sum()
    }

    #[test]
    fn covariation_nmf_phases_distant_exons_and_preserves_1_of_n_isoform() {
        // 4 samples:
        // Isoform A: exons (0 -> 1 -> 3 -> 4), expressed in samples [30, 10, 0, 0]
        // Isoform B: exons (0 -> 2 -> 3 -> 5), expressed in samples [5, 25, 0, 0]
        // Isoform C (1-of-N rare cell-specific): exons (0 -> 1 -> 3 -> 5), expressed ONLY in sample 3 at 20.0!
        // Notice exons 1/2 and 4/5 are separated by exon 3 (cannot be phased by single reads without covariation!).
        let exons = vec![
            make_exon(0, 100, 300, vec![35.0, 35.0, 0.0, 20.0], 0.9, 0.05),
            make_exon(1, 500, 700, vec![30.0, 10.0, 0.0, 20.0], 0.05, 0.05),
            make_exon(2, 900, 1100, vec![5.0, 25.0, 0.0, 0.0], 0.05, 0.05),
            make_exon(3, 1500, 2500, vec![35.0, 35.0, 0.0, 20.0], 0.05, 0.05),
            make_exon(4, 3000, 3300, vec![30.0, 10.0, 0.0, 0.0], 0.05, 0.9),
            make_exon(5, 3500, 3800, vec![5.0, 25.0, 0.0, 20.0], 0.05, 0.9),
        ];
        let edges = vec![
            make_edge(0, 6, 0, EdgeKind::SourceToExon, vec![35.0, 35.0, 0.0, 20.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![30.0, 10.0, 0.0, 20.0]),
            make_edge(2, 0, 2, EdgeKind::Splice, vec![5.0, 25.0, 0.0, 0.0]),
            make_edge(3, 1, 3, EdgeKind::Splice, vec![30.0, 10.0, 0.0, 20.0]),
            make_edge(4, 2, 3, EdgeKind::Splice, vec![5.0, 25.0, 0.0, 0.0]),
            make_edge(5, 3, 4, EdgeKind::Splice, vec![30.0, 10.0, 0.0, 0.0]),
            make_edge(6, 3, 5, EdgeKind::Splice, vec![5.0, 25.0, 0.0, 20.0]),
            make_edge(7, 4, 7, EdgeKind::ExonToSink, vec![30.0, 10.0, 0.0, 0.0]),
            make_edge(8, 5, 7, EdgeKind::ExonToSink, vec![5.0, 25.0, 0.0, 20.0]),
        ];

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 3800,
            strand: Strand::Plus,
            source_node: 6,
            sink_node: 7,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05; 4],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        for s in 0..4 {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{}", s),
                mu_bg: 0.05,
                alpha_bg: 0.2,
                ..Default::default()
            });
        }

        let out = solve_nmf_flow(&graph, &calib);
        assert_eq!(
            out.len(),
            3,
            "expected 3 isoforms (A, B, and 1-of-N C), got {:?}",
            out.iter().map(|t| &t.exons).collect::<Vec<_>>()
        );

        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.exons.clone()).collect();
        assert!(chains.contains(&vec![(100, 300), (500, 700), (1500, 2500), (3000, 3300)]));
        assert!(chains.contains(&vec![(100, 300), (500, 700), (1500, 2500), (3500, 3800)]));
        assert!(chains.contains(&vec![(100, 300), (900, 1100), (1500, 2500), (3500, 3800)]));

        // Verify negative delta_mdl_on_removal for all surviving transcripts
        for tx in &out {
            assert!(
                tx.delta_mdl_on_removal < 0.0,
                "expected negative delta_mdl_on_removal, got {}",
                tx.delta_mdl_on_removal
            );
        }

        // Verify 1-of-N isoform (0->1->3->5) is active in sample 3
        let rare = out
            .iter()
            .find(|t| t.exons == vec![(100, 300), (500, 700), (1500, 2500), (3500, 3800)])
            .unwrap();
        assert!(rare.present_prob_per_sample[3] >= 0.5);
        assert_eq!(rare.samples_active, 1);
    }

    #[test]
    fn phased_subpaths_resolve_single_sample_equal_abundance_isoforms() {
        // N = 1 sample with 2 mutually exclusive phased isoforms at identical 20.0 coverage:
        // Isoform 1: 0 -> 1 -> 3 (phased subpath [e1, e3])
        // Isoform 2: 0 -> 2 -> 4 (phased subpath [e2, e4]) -> wait: let's make shared middle node 3:
        // Isoform 1: 0 -> 1 -> 3 -> 4 (phased subpath [e_01, e_13] and [e_13, e_34])
        // Isoform 2: 0 -> 2 -> 3 -> 5 (phased subpath [e_02, e_23] and [e_23, e_35])
        let exons = vec![
            make_exon(0, 100, 250, vec![40.0], 0.9, 0.05),
            make_exon(1, 400, 500, vec![20.0], 0.05, 0.05),
            make_exon(2, 600, 700, vec![20.0], 0.05, 0.05),
            make_exon(3, 900, 1000, vec![40.0], 0.05, 0.05),
            make_exon(4, 1200, 1350, vec![20.0], 0.05, 0.9),
            make_exon(5, 1500, 1650, vec![20.0], 0.05, 0.9),
        ];
        let edges = vec![
            make_edge(0, 6, 0, EdgeKind::SourceToExon, vec![40.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![20.0]),
            make_edge(2, 0, 2, EdgeKind::Splice, vec![20.0]),
            make_edge(3, 1, 3, EdgeKind::Splice, vec![20.0]),
            make_edge(4, 2, 3, EdgeKind::Splice, vec![20.0]),
            make_edge(5, 3, 4, EdgeKind::Splice, vec![20.0]),
            make_edge(6, 3, 5, EdgeKind::Splice, vec![20.0]),
            make_edge(7, 4, 7, EdgeKind::ExonToSink, vec![20.0]),
            make_edge(8, 5, 7, EdgeKind::ExonToSink, vec![20.0]),
        ];
        let phased = vec![
            PhasedSubpath {
                edge_seq: smallvec![1, 3, 5],
                counts_per_sample: vec![15.0],
                ..Default::default()
            },
            PhasedSubpath {
                edge_seq: smallvec![2, 4, 6],
                counts_per_sample: vec![15.0],
                ..Default::default()
            },
        ];

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1650,
            strand: Strand::Plus,
            source_node: 6,
            sink_node: 7,
            exons,
            edges,
            phased_subpaths: phased,
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });

        let out = solve_nmf_flow(&graph, &calib);
        assert_eq!(out.len(), 2);
        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.exons.clone()).collect();
        assert!(chains.contains(&vec![(100, 250), (400, 500), (900, 1000), (1200, 1350)]));
        assert!(chains.contains(&vec![(100, 250), (600, 700), (900, 1000), (1500, 1650)]));
    }

    #[test]
    fn guide_precedence_and_same_intron_chain_collapsing() {
        // Exon 0 split into [100, 150) + [150, 300) (two TSSs: 100 and 150)
        // Exon 2 split into [600, 800) + [800, 900) (two TESs: 800 and 900)
        // Part A (novel): no guide -> collapses into ONE canonical (TSS, TES) with alt_tss/alt_tes!
        let exons = vec![
            make_exon(0, 100, 150, vec![10.0], 0.6, 0.05),
            make_exon(1, 150, 300, vec![25.0], 0.9, 0.05),
            make_exon(2, 600, 800, vec![25.0], 0.05, 0.9),
            make_exon(3, 800, 900, vec![10.0], 0.05, 0.6),
        ];
        let edges = vec![
            make_edge(0, 4, 0, EdgeKind::SourceToExon, vec![10.0]),
            make_edge(1, 4, 1, EdgeKind::SourceToExon, vec![25.0]),
            make_edge(2, 0, 1, EdgeKind::Contiguous, vec![10.0]),
            make_edge(3, 1, 2, EdgeKind::Splice, vec![25.0]),
            make_edge(4, 2, 3, EdgeKind::Contiguous, vec![10.0]),
            make_edge(5, 2, 5, EdgeKind::ExonToSink, vec![25.0]),
            make_edge(6, 3, 5, EdgeKind::ExonToSink, vec![10.0]),
        ];

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });

        let novel_graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 900,
            strand: Strand::Plus,
            source_node: 4,
            sink_node: 5,
            exons: exons.clone(),
            edges: edges.clone(),
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };

        let novel_out = solve_nmf_flow(&novel_graph, &calib);
        assert_eq!(
            novel_out.len(),
            1,
            "novel same-intron-chain must collapse to 1 canonical tx"
        );
        assert!(!novel_out[0].alt_tss.is_empty() || !novel_out[0].alt_tes.is_empty());

        // Part B (-G guide): 2 distinct expressed guides sharing the same intron (300, 600)
        // plus 1 unexpressed guide on a different exon -> expressed guides stay separate, unexpressed drops!
        let guided_graph = SpliceGraph {
            guide_transcripts: vec![
                GuideTranscript {
                    chrom_id: 0,
                    start: 100,
                    end: 900,
                    strand: Strand::Plus,
                    reference_id: "REF_LONG".into(),
                    ref_gene_name: "G1".into(),
                    exons: vec![(100, 300), (600, 900)],
                    introns: vec![(300, 600)],
                },
                GuideTranscript {
                    chrom_id: 0,
                    start: 150,
                    end: 800,
                    strand: Strand::Plus,
                    reference_id: "REF_SHORT".into(),
                    ref_gene_name: "G1".into(),
                    exons: vec![(150, 300), (600, 800)],
                    introns: vec![(300, 600)],
                },
            ],
            ..novel_graph
        };

        let guided_out = solve_nmf_flow(&guided_graph, &calib);
        assert_eq!(
            guided_out.len(),
            2,
            "two distinct expressed -G guides sharing intron chain must stay separate"
        );
        let ref_ids: Vec<&str> = guided_out
            .iter()
            .filter_map(|t| t.reference_id.as_deref())
            .collect();
        assert!(ref_ids.contains(&"REF_LONG"));
        assert!(ref_ids.contains(&"REF_SHORT"));
    }

    #[test]
    fn minus_strand_and_unexpressed_guide_drop_and_retained_intron() {
        use crate::types::TssSupport;

        // Minus-strand locus: exons [100..250), [500..700), [1000..1200)
        // RetainedIntron edge (250..500) connects 0 -> 1, Splice edge (700..1000) connects 1 -> 2.
        // Plus an unexpressed -G guide on exon 3 [1400..1600) with 0 coverage -> must drop!
        // Plus an expressed single-exon -G guide on [1800..2000) -> preserves exact ref coordinates!
        let exons = vec![
            make_exon(0, 100, 250, vec![20.0], 0.05, 0.85), // minus TES at 100
            make_exon(1, 500, 700, vec![20.0], 0.05, 0.05),
            make_exon(2, 1000, 1200, vec![20.0], 0.90, 0.05), // minus TSS at 1200
            make_exon(3, 1400, 1600, vec![0.0], 0.5, 0.5),    // unexpressed guide exon
            make_exon(4, 1800, 2000, vec![15.0], 0.8, 0.8),   // expressed single-exon guide
        ];
        let mut ri_edge = make_edge(2, 0, 1, EdgeKind::RetainedIntron, vec![20.0]);
        ri_edge.eff_len = 250.0;

        let edges = vec![
            make_edge(0, 5, 0, EdgeKind::SourceToExon, vec![20.0]),
            make_edge(1, 5, 3, EdgeKind::SourceToExon, vec![0.0]),
            ri_edge,
            make_edge(3, 1, 2, EdgeKind::Splice, vec![20.0]),
            make_edge(4, 2, 6, EdgeKind::ExonToSink, vec![20.0]),
            make_edge(5, 3, 6, EdgeKind::ExonToSink, vec![0.0]),
            make_edge(6, 5, 4, EdgeKind::SourceToExon, vec![15.0]),
            make_edge(7, 4, 6, EdgeKind::ExonToSink, vec![15.0]),
        ];

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 2000,
            strand: Strand::Minus,
            source_node: 5,
            sink_node: 6,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![
                GuideTranscript {
                    chrom_id: 0,
                    start: 1400,
                    end: 1600,
                    strand: Strand::Minus,
                    reference_id: "UNEXPRESSED_G".into(),
                    ref_gene_name: "G0".into(),
                    exons: vec![(1400, 1600)],
                    introns: vec![],
                },
                GuideTranscript {
                    chrom_id: 0,
                    start: 1800,
                    end: 2000,
                    strand: Strand::Minus,
                    reference_id: "EXPRESSED_SINGLE_G".into(),
                    ref_gene_name: "G2".into(),
                    exons: vec![(1800, 2000)],
                    introns: vec![],
                },
            ],
            has_nascent_locus: true,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 2.5,
            pause_index_locus: 4.0,
            ttz_end_locus: Some(50), // downstream of minus TES=100
            tss_pause_dist_locus: 35.0,
            ..Default::default()
        };

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });

        let out = solve_nmf_flow(&graph, &calib);
        assert_eq!(out.len(), 2);

        // First transcript: retained intron merges (100..250) + (500..700) -> (100..700), spliced to (1000..1200)
        assert_eq!(out[0].exons, vec![(100, 700), (1000, 1200)]);
        assert_eq!(out[0].introns, vec![(700, 1000)]);
        assert_eq!(out[0].nascent_tss, Some(1165)); // 1200 - 35 (pause peak offset on Minus)
        assert_eq!(out[0].ttz_end, Some(50));
        assert_eq!(out[0].tss_support, TssSupport::NascentPause);
        assert!((out[0].p_tss - 0.90).abs() < 1e-4);
        assert!((out[0].p_tes - 0.85).abs() < 1e-4);

        // Second transcript: expressed single-exon guide preserved, unexpressed dropped
        assert_eq!(out[1].reference_id.as_deref(), Some("EXPRESSED_SINGLE_G"));
        assert_eq!(out[1].exons, vec![(1800, 2000)]);
    }

    #[test]
    fn skipping_isoform_recovered_alongside_cassette_exon_without_superpath_bloating() {
        // Exon 0 [100, 300), Cassette Exon 1 [500, 700), Exon 2 [900, 1100)
        // Isoform 1 (cassette included): 0 -> 1 -> 2 at 15.0
        // Isoform 2 (skipping): 0 -> 2 at 15.0 (via direct Splice edge 0 -> 2)
        // Previously exon-hoarding preferred 0 -> 1 -> 2 and could miss 0 -> 2 or fail swap!
        let exons = vec![
            make_exon(0, 100, 300, vec![30.0], 0.9, 0.05),
            make_exon(1, 500, 700, vec![15.0], 0.05, 0.05),
            make_exon(2, 900, 1100, vec![30.0], 0.05, 0.9),
        ];
        let edges = vec![
            make_edge(0, 3, 0, EdgeKind::SourceToExon, vec![30.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![15.0]),
            make_edge(2, 1, 2, EdgeKind::Splice, vec![15.0]),
            make_edge(3, 0, 2, EdgeKind::Splice, vec![15.0]),
            make_edge(4, 2, 4, EdgeKind::ExonToSink, vec![30.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1100,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });

        let out = solve_nmf_flow(&graph, &calib);
        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.exons.clone()).collect();
        assert_eq!(
            out.len(),
            2,
            "expected both cassette and skipping isoforms, got {chains:?}"
        );
        assert!(chains.contains(&vec![(100, 300), (500, 700), (900, 1100)]));
        assert!(chains.contains(&vec![(100, 300), (900, 1100)]));
    }

    #[test]
    fn weak_internal_split_pair_does_not_prune_full_spanning_isoform() {
        // Mirrors CONF.G130: Exon 2 split into 2a (node 1) -> Contiguous -> 2b (node 2)
        // with weak internal TSS/TES edges at 2b (p=0.25) and higher local depth on 2b (62 vs 41 / 21).
        // {1-2a-2b, 2b-3-4} must NOT cause MDL pruning to drop the full 4-exon path 1-2a-2b-3-4!
        let exons = vec![
            make_exon(0, 100, 300, vec![41.0], 0.9, 0.05),
            make_exon(1, 500, 580, vec![41.0], 0.05, 0.05),
            make_exon(2, 580, 700, vec![62.0], 0.25, 0.25),
            make_exon(3, 900, 1100, vec![21.0], 0.05, 0.05),
            make_exon(4, 1300, 1500, vec![21.0], 0.05, 0.9),
        ];
        let edges = vec![
            make_edge(0, 5, 0, EdgeKind::SourceToExon, vec![41.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![41.0]),
            make_edge(2, 1, 2, EdgeKind::Contiguous, vec![41.0]),
            make_edge(3, 5, 2, EdgeKind::SourceToExon, vec![62.0]),
            make_edge(4, 2, 6, EdgeKind::ExonToSink, vec![62.0]),
            make_edge(5, 2, 3, EdgeKind::Splice, vec![21.0]),
            make_edge(6, 3, 4, EdgeKind::Splice, vec![21.0]),
            make_edge(7, 4, 6, EdgeKind::ExonToSink, vec![21.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1500,
            strand: Strand::Plus,
            source_node: 5,
            sink_node: 6,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });

        let out = solve_nmf_flow(&graph, &calib);
        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.exons.clone()).collect();
        assert!(
            chains.contains(&vec![(100, 300), (500, 700), (900, 1100), (1300, 1500)]),
            "expected full 4-exon transcript to survive, got {chains:?}"
        );
    }

    #[test]
    fn simd_vs_scalar_irls_nnls_equivalence_under_1e_6() {
        use crate::flow::irls::{dot_f64, dot_f64_scalar, solve_irls_nnls_scalar_ref};

        // 1. Verify AVX2+FMA vs scalar dot_f64 across unaligned and tail lengths
        for len in [0usize, 1, 3, 4, 7, 8, 13, 16, 37, 65] {
            let a: Vec<f64> = (0..len).map(|i| ((i * 7 + 3) as f64) * 0.13).collect();
            let b: Vec<f64> = (0..len).map(|i| ((i * 5 + 1) as f64) * 0.29).collect();
            let d_simd = dot_f64(&a, &b);
            let d_scal = dot_f64_scalar(&a, &b);
            assert!(
                (d_simd - d_scal).abs() < 1e-10,
                "dot_f64 mismatch for len={len}: simd={d_simd} vs scalar={d_scal}"
            );
        }

        // 2. Build a multi-isoform, multi-sample SpliceGraph and verify Gram AVX2+FMA IRLS-NNLS
        // matches the scalar reference implementation within < 1e-6 on all weights & objectives.
        let exons = vec![
            make_exon(0, 100, 300, vec![35.0, 20.0, 12.0], 0.9, 0.05),
            make_exon(1, 500, 700, vec![25.0, 5.0, 10.0], 0.05, 0.05),
            make_exon(2, 900, 1100, vec![10.0, 15.0, 2.0], 0.05, 0.05),
            make_exon(3, 1500, 2000, vec![35.0, 20.0, 12.0], 0.05, 0.05),
            make_exon(4, 2400, 2700, vec![20.0, 10.0, 12.0], 0.05, 0.9),
            make_exon(5, 3000, 3300, vec![15.0, 10.0, 0.0], 0.05, 0.9),
        ];
        let edges = vec![
            make_edge(0, 6, 0, EdgeKind::SourceToExon, vec![35.0, 20.0, 12.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![25.0, 5.0, 10.0]),
            make_edge(2, 0, 2, EdgeKind::Splice, vec![10.0, 15.0, 2.0]),
            make_edge(3, 1, 3, EdgeKind::Splice, vec![25.0, 5.0, 10.0]),
            make_edge(4, 2, 3, EdgeKind::Splice, vec![10.0, 15.0, 2.0]),
            make_edge(5, 3, 4, EdgeKind::Splice, vec![20.0, 10.0, 12.0]),
            make_edge(6, 3, 5, EdgeKind::Splice, vec![15.0, 10.0, 0.0]),
            make_edge(7, 4, 7, EdgeKind::ExonToSink, vec![20.0, 10.0, 12.0]),
            make_edge(8, 5, 7, EdgeKind::ExonToSink, vec![15.0, 10.0, 0.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 3300,
            strand: Strand::Plus,
            source_node: 6,
            sink_node: 7,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05; 3],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        for _ in 0..3 {
            calib.rna.push(RnaCalibration {
                mu_bg: 0.05,
                alpha_bg: 0.25,
                ..Default::default()
            });
        }
        let problem = FlowProblem::from_graph(&graph, &calib);
        let paths = vec![
            problem
                .build_flow_path(&graph, vec![0, 1, 3, 5, 7], false, None)
                .unwrap(),
            problem
                .build_flow_path(&graph, vec![0, 2, 4, 6, 8], false, None)
                .unwrap(),
            problem
                .build_flow_path(&graph, vec![0, 1, 3, 6, 8], false, None)
                .unwrap(),
            problem
                .build_flow_path(&graph, vec![0, 2, 4, 5, 7], false, None)
                .unwrap(),
        ];

        let mut ws = IrlsWorkspace::new();
        let w_simd = solve_irls_nnls_ws(&mut ws, &problem, &graph, &paths, None);
        let w_scal = solve_irls_nnls_scalar_ref(&problem, &graph, &paths, None);

        for (i, (rs, rr)) in w_simd.iter().zip(w_scal.iter()).enumerate() {
            for (s, (&vs, &vr)) in rs.iter().zip(rr.iter()).enumerate() {
                assert!(
                    (vs - vr).abs() < 1e-6,
                    "weight mismatch at path={i}, sample={s}: simd={vs} vs scalar={vr}"
                );
            }
        }

        let (j_simd, nb_simd) =
            evaluate_objective_parts_ws(&mut ws, &problem, &graph, &paths, &w_simd);
        let (j_scal, nb_scal) = evaluate_objective_parts(&problem, &graph, &paths, &w_scal);
        assert!(
            (j_simd - j_scal).abs() < 1e-6,
            "J mismatch: {j_simd} vs {j_scal}"
        );
        assert!(
            (nb_simd - nb_scal).abs() < 1e-6,
            "NB mismatch: {nb_simd} vs {nb_scal}"
        );
    }

    #[test]
    fn parallel_retained_intron_never_swallows_clean_spliced_isoform() {
        // 4-exon gene with high spliced expression (120x) AND 30% intronic pre-mRNA/retention (35x)
        // on all 3 introns (long introns eff_len=1500 -> inflated omega=15.0 for RetainedIntron!).
        // Spliced-first pricing must recover the clean 4-exon all-Splice isoform without merging exons.
        let exons = vec![
            make_exon(0, 100, 300, vec![155.0], 0.9, 0.05),
            make_exon(1, 1800, 2000, vec![155.0], 0.05, 0.05),
            make_exon(2, 3500, 3700, vec![155.0], 0.05, 0.05),
            make_exon(3, 5200, 5400, vec![155.0], 0.05, 0.9),
        ];
        let mut ri1 = make_edge(2, 0, 1, EdgeKind::RetainedIntron, vec![35.0]);
        ri1.eff_len = 1500.0;
        let mut ri2 = make_edge(4, 1, 2, EdgeKind::RetainedIntron, vec![35.0]);
        ri2.eff_len = 1500.0;
        let mut ri3 = make_edge(6, 2, 3, EdgeKind::RetainedIntron, vec![35.0]);
        ri3.eff_len = 1500.0;

        let edges = vec![
            make_edge(0, 4, 0, EdgeKind::SourceToExon, vec![155.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![120.0]),
            ri1,
            make_edge(3, 1, 2, EdgeKind::Splice, vec![120.0]),
            ri2,
            make_edge(5, 2, 3, EdgeKind::Splice, vec![120.0]),
            ri3,
            make_edge(7, 3, 5, EdgeKind::ExonToSink, vec![155.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 5400,
            strand: Strand::Plus,
            source_node: 4,
            sink_node: 5,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });

        let out = solve_nmf_flow(&graph, &calib);
        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.exons.clone()).collect();
        assert!(
            chains.contains(&vec![(100, 300), (1800, 2000), (3500, 3700), (5200, 5400)]),
            "expected clean 4-exon all-Splice isoform, got {chains:?}"
        );
    }

    #[test]
    fn stranded_spliced_multi_exon_ignores_flank_bg_while_single_exon_keeps_snr_gate() {
        // Spliced 2-exon gene (exons 0->1) + separate unspliced single-exon (node 2)
        // in a locus with elevated flanking locus_bg_per_sample = 95.0 across 4 samples.
        let exons = vec![
            make_exon(0, 100, 300, vec![200.0; 4], 0.9, 0.05),
            make_exon(1, 800, 1000, vec![200.0; 4], 0.05, 0.9),
            make_exon(2, 1500, 1900, vec![120.0; 4], 0.6, 0.6),
        ];
        let edges = vec![
            make_edge(0, 3, 0, EdgeKind::SourceToExon, vec![200.0; 4]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![200.0; 4]),
            make_edge(2, 1, 4, EdgeKind::ExonToSink, vec![200.0; 4]),
            make_edge(3, 3, 2, EdgeKind::SourceToExon, vec![120.0; 4]),
            make_edge(4, 2, 4, EdgeKind::ExonToSink, vec![120.0; 4]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 1900,
            strand: Strand::Plus,
            source_node: 3,
            sink_node: 4,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![95.0; 4],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        for _ in 0..4 {
            calib.rna.push(RnaCalibration {
                mu_bg: 1e-4,
                alpha_bg: 0.2,
                ..Default::default()
            });
        }

        let out = solve_nmf_flow(&graph, &calib);
        let spliced = out
            .iter()
            .find(|t| !t.introns.is_empty())
            .expect("spliced tx");
        assert_eq!(
            spliced.samples_active, 4,
            "spliced multi-exon must evaluate present_prob vs rc.mu_bg"
        );
        assert!((spliced.locus_bg_ratio - 1.0).abs() < 1e-6);

        let single = out
            .iter()
            .find(|t| t.introns.is_empty())
            .expect("single-exon tx");
        assert!(
            single.locus_bg_ratio > 10.0,
            "single-exon must retain locus_bg SNR gating, got {}",
            single.locus_bg_ratio
        );
    }

    #[test]
    fn bottleneck_seeding_recovers_dominant_direct_splice_over_cryptic_detour_and_bridge() {
        // High-coverage 200x direct-splice 4-exon isoform: 0 -> 1 -> 3 -> 4
        // Plus low-coverage 3x cryptic cassette exon detour: 1 -> 2 -> 3
        // Plus low-coverage 5x readthrough bridge to adjacent gene: 4 -> 5 -> 6 (50x)
        // Bottleneck-flow seeding + NMF-Flow must cleanly recover the exact 4-exon direct isoform!
        let exons = vec![
            make_exon(0, 100, 300, vec![200.0], 0.9, 0.05),
            make_exon(1, 1000, 1200, vec![203.0], 0.05, 0.05),
            make_exon(2, 10000, 10150, vec![3.0], 0.05, 0.05),
            make_exon(3, 25000, 25200, vec![203.0], 0.05, 0.05),
            make_exon(4, 26000, 26300, vec![205.0], 0.05, 0.85),
            make_exon(5, 29000, 29200, vec![55.0], 0.85, 0.05),
            make_exon(6, 30000, 30300, vec![55.0], 0.05, 0.9),
        ];
        let edges = vec![
            make_edge(0, 7, 0, EdgeKind::SourceToExon, vec![200.0]),
            make_edge(1, 0, 1, EdgeKind::Splice, vec![200.0]),
            make_edge(2, 1, 3, EdgeKind::Splice, vec![200.0]),
            make_edge(3, 1, 2, EdgeKind::Splice, vec![3.0]),
            make_edge(4, 2, 3, EdgeKind::Splice, vec![3.0]),
            make_edge(5, 3, 4, EdgeKind::Splice, vec![200.0]),
            make_edge(6, 4, 8, EdgeKind::ExonToSink, vec![200.0]),
            make_edge(7, 4, 5, EdgeKind::Splice, vec![5.0]),
            make_edge(8, 7, 5, EdgeKind::SourceToExon, vec![50.0]),
            make_edge(9, 5, 6, EdgeKind::Splice, vec![55.0]),
            make_edge(10, 6, 8, EdgeKind::ExonToSink, vec![55.0]),
        ];
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 30300,
            strand: Strand::Plus,
            source_node: 7,
            sink_node: 8,
            exons,
            edges,
            phased_subpaths: vec![],
            guide_transcripts: vec![],
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.05],
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });

        let out = solve_nmf_flow(&graph, &calib);
        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.exons.clone()).collect();
        assert!(
            chains.contains(&vec![
                (100, 300),
                (1000, 1200),
                (25000, 25200),
                (26000, 26300)
            ]),
            "expected exact 4-exon 200x direct-splice isoform, got {chains:?}"
        );
        assert!(
            chains.contains(&vec![(29000, 29200), (30000, 30300)]),
            "expected adjacent 50x gene isoform, got {chains:?}"
        );
    }
}
