//! Per-sample diploid heterozygous SNV haplotype phasing for `SpliceGraph` loci.
//!
//! Converts verified Pass-1 heterozygous SNV sites, SNV-junction links, and SNV-SNV
//! co-occurrence pairs into donor-invariant cis `PhasedSubpath`s (`is_snv_phased = true`)
//! and strict trans `SnvTransConflict` constraints without ever pooling genotypes across donors.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use smallvec::{smallvec, SmallVec};

use crate::types::{
    EdgeKind, ExonNode, FastHashMap, GraphEdge, PhasedSubpath, SnvTransConflict, TileSnvPairLink,
    TileSnvSite,
};

/// Per-sample SNV evidence projected onto a single locus `SpliceGraph`.
#[derive(Clone, Debug, Default)]
pub struct SampleLocusSnvInput {
    pub sites: Vec<TileSnvSite>,
    /// `(snv_pos, splice_edge_id, ref_cnt, alt_cnt)`
    pub junc_links: Vec<(u32, usize, u32, u32)>,
    pub pair_links: Vec<TileSnvPairLink>,
}

const MAX_SNV_CIS_SUBPATHS_PER_LOCUS: usize = 64;
const MAX_SNV_TRANS_CONFLICTS_PER_LOCUS: usize = 64;

fn ln_fact_table() -> &'static [f64; 513] {
    static TABLE: OnceLock<[f64; 513]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0f64; 513];
        for i in 1..t.len() {
            t[i] = t[i - 1] + (i as f64).ln();
        }
        t
    })
}

#[inline]
fn ln_comb(n: usize, k: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    let t = ln_fact_table();
    t[n] - t[k] - t[n - k]
}

/// Exact one-sided binomial upper-tail probability `P(X >= k | n, p)`.
pub(crate) fn binom_upper_tail(mut n: u32, mut k: u32, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    if n > 256 {
        let scale = 256.0 / (n as f64);
        k = ((k as f64) * scale).floor() as u32;
        n = 256;
        if k == 0 {
            return 1.0;
        }
        k = k.min(n);
    }
    let nu = n as usize;
    let ku = k as usize;
    let ln_p = p.ln();
    let ln_q = (1.0 - p).ln();
    let mut sum = 0.0f64;
    for j in ku..=nu {
        let lp = ln_comb(nu, j) + (j as f64) * ln_p + ((nu - j) as f64) * ln_q;
        sum += lp.exp();
    }
    sum.clamp(0.0, 1.0)
}

/// Exact two-sided Fisher test p-value for a 2x2 contingency table `[[a, b], [c, d]]`.
pub(crate) fn fisher_exact_two_sided(mut a: u32, mut b: u32, mut c: u32, mut d: u32) -> f64 {
    let tot = a.saturating_add(b).saturating_add(c).saturating_add(d);
    if tot == 0 {
        return 1.0;
    }
    if tot > 256 {
        let scale = 256.0 / (tot as f64);
        a = ((a as f64) * scale).floor() as u32;
        b = ((b as f64) * scale).floor() as u32;
        c = ((c as f64) * scale).floor() as u32;
        d = ((d as f64) * scale).floor() as u32;
    }
    let au = a as usize;
    let bu = b as usize;
    let cu = c as usize;
    let du = d as usize;
    let r1 = au + bu;
    let r2 = cu + du;
    let c1 = au + cu;
    let n = r1 + r2;
    if r1 == 0 || r2 == 0 || c1 == 0 || c1 == n {
        return 1.0;
    }
    let denom = ln_comb(n, c1);
    let ln_p_obs = ln_comb(r1, au) + ln_comb(r2, cu) - denom;
    let x_min = c1.saturating_sub(r2);
    let x_max = r1.min(c1);
    let mut p_sum = 0.0f64;
    for x in x_min..=x_max {
        let ln_px = ln_comb(r1, x) + ln_comb(r2, c1 - x) - denom;
        if ln_px <= ln_p_obs + 1e-12 {
            p_sum += ln_px.exp();
        }
    }
    p_sum.clamp(0.0, 1.0)
}

#[derive(Copy, Clone, Debug)]
struct EdgeHapAssign {
    hap: u8, // 0 = H0, 1 = H1
    support: u32,
    purity: f64,
    p_val: f64,
    via_fisher: bool,
}

struct ParityUf {
    parent: Vec<usize>,
    parity: Vec<u8>,
}

impl ParityUf {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            parity: vec![0u8; n],
        }
    }

    fn find(&mut self, x: usize) -> (usize, u8) {
        if self.parent[x] == x {
            return (x, 0);
        }
        let p = self.parent[x];
        let (root, rp) = self.find(p);
        self.parent[x] = root;
        self.parity[x] ^= rp;
        (root, self.parity[x])
    }

    fn union(&mut self, u: usize, v: usize, rel: u8) {
        let (ru, pu) = self.find(u);
        let (rv, pv) = self.find(v);
        if ru == rv {
            return;
        }
        // Deterministic root selection (smaller index becomes root)
        if ru < rv {
            self.parent[rv] = ru;
            self.parity[rv] = pu ^ pv ^ rel;
        } else {
            self.parent[ru] = rv;
            self.parity[ru] = pu ^ pv ^ rel;
        }
    }
}

/// Identifies splice edges participating in any alternative splicing branch (competing fork
/// sharing a donor/acceptor node, overlapping another `Splice`/`RetainedIntron` edge, or
/// entering/exiting a vertex with in-degree / out-degree >= 2 including AFE/ALE/contiguous branches).
fn compute_branch_edge_mask(exons: &[ExonNode], edges: &[GraphEdge]) -> Vec<bool> {
    let mut is_branch = vec![false; edges.len()];
    let mut in_deg = vec![0usize; exons.len()];
    let mut out_deg = vec![0usize; exons.len()];
    let mut nc_spans: Vec<(usize, usize, usize, u32, u32)> = Vec::new();
    for e in edges {
        match e.kind {
            EdgeKind::Splice | EdgeKind::RetainedIntron => {
                if e.from < exons.len() && e.to < exons.len() {
                    out_deg[e.from] += 1;
                    in_deg[e.to] += 1;
                    let d = exons[e.from].end;
                    let a = exons[e.to].start;
                    nc_spans.push((e.id, e.from, e.to, d, a));
                }
            }
            EdgeKind::Contiguous => {
                if e.from < exons.len() && e.to < exons.len() {
                    out_deg[e.from] += 1;
                    in_deg[e.to] += 1;
                }
            }
            EdgeKind::SourceToExon => {
                if e.to < exons.len() {
                    in_deg[e.to] += 1;
                }
            }
            EdgeKind::ExonToSink => {
                if e.from < exons.len() {
                    out_deg[e.from] += 1;
                }
            }
        }
    }
    for &(id, f, t, _, _) in &nc_spans {
        if out_deg[f] >= 2 || in_deg[t] >= 2 {
            is_branch[id] = true;
        }
    }
    for i in 0..nc_spans.len() {
        let (id1, f1, t1, d1, a1) = nc_spans[i];
        for &(id2, f2, t2, d2, a2) in &nc_spans[(i + 1)..] {
            if f1 == f2 || t1 == t2 || (d1 < a2 && d2 < a1) {
                is_branch[id1] = true;
                is_branch[id2] = true;
            }
        }
    }
    is_branch
}

/// Computes DAG reachability from `src_node` to all exon nodes in `0..num_exons`.
fn compute_reachability(
    num_exons: usize,
    edges: &[GraphEdge],
    needed_sources: &[usize],
) -> FastHashMap<usize, Vec<bool>> {
    let mut adj: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); num_exons];
    for e in edges {
        if matches!(
            e.kind,
            EdgeKind::Contiguous | EdgeKind::Splice | EdgeKind::RetainedIntron
        ) && e.from < num_exons
            && e.to < num_exons
            && e.from < e.to
        {
            adj[e.from].push(e.to);
        }
    }
    let mut out: FastHashMap<usize, Vec<bool>> = FastHashMap::default();
    let mut stack: Vec<usize> = Vec::new();
    for &src in needed_sources {
        if src >= num_exons || out.contains_key(&src) {
            continue;
        }
        let mut vis = vec![false; num_exons];
        vis[src] = true;
        stack.clear();
        stack.push(src);
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if !vis[v] {
                    vis[v] = true;
                    stack.push(v);
                }
            }
        }
        out.insert(src, vis);
    }
    out
}

/// Runs independent per-sample diploid SNV haplotype phasing for a locus `SpliceGraph`, returning
/// donor-invariant cis `PhasedSubpath`s (`is_snv_phased = true`) and strict trans `SnvTransConflict`s.
pub fn extract_locus_snv_phasing(
    exons: &[ExonNode],
    edges: &[GraphEdge],
    n_rna: usize,
    existing_phased: &[PhasedSubpath],
    snv_per_sample: &[SampleLocusSnvInput],
) -> (Vec<PhasedSubpath>, Vec<SnvTransConflict>) {
    if n_rna == 0
        || exons.len() < 2
        || edges.is_empty()
        || snv_per_sample
            .iter()
            .all(|inp| inp.sites.is_empty() || inp.junc_links.is_empty())
    {
        return (Vec::new(), Vec::new());
    }

    let is_branch = compute_branch_edge_mask(exons, edges);
    if !is_branch.iter().any(|&b| b) {
        return (Vec::new(), Vec::new());
    }

    // Track direct non-SNV read/long-read cis pair support per sample and long-read cohort-wide.
    let mut direct_lr_pairs: FastHashMap<(usize, usize), f32> = FastHashMap::default();
    let mut direct_read_pairs_per_sample: Vec<FastHashMap<(usize, usize), f32>> =
        vec![FastHashMap::default(); n_rna];
    for q in existing_phased {
        if q.is_snv_phased || q.edge_seq.len() < 2 {
            continue;
        }
        let q_tot: f32 = q.counts_per_sample.iter().sum();
        if q_tot <= 0.0 {
            continue;
        }
        for i in 0..q.edge_seq.len() {
            let a = q.edge_seq[i];
            for &b in &q.edge_seq[(i + 1)..] {
                if q.is_long_read {
                    *direct_lr_pairs.entry((a, b)).or_insert(0.0) += q_tot;
                }
                for (s, map_s) in direct_read_pairs_per_sample
                    .iter_mut()
                    .enumerate()
                    .take(n_rna)
                {
                    let c = q.counts_per_sample.get(s).copied().unwrap_or(0.0);
                    if c > 0.0 {
                        *map_s.entry((a, b)).or_insert(0.0) += c;
                    }
                }
            }
        }
    }

    let mut cis_agg: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();
    let mut trans_agg: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();

    for (s, inp) in snv_per_sample.iter().enumerate().take(n_rna) {
        if inp.sites.is_empty() || inp.junc_links.is_empty() {
            continue;
        }
        let m = inp.sites.len();
        let mut pos_to_idx: FastHashMap<u32, usize> = FastHashMap::default();
        for (i, site) in inp.sites.iter().enumerate() {
            pos_to_idx.insert(site.pos, i);
        }

        // 1. Build weighted diploid SNV-SNV phasing graph (purity >= 85%, maj >= 2).
        let mut phase_edges: Vec<(u32, u32, usize, usize, u8)> = Vec::new();
        for pl in &inp.pair_links {
            let (Some(&u), Some(&v)) = (pos_to_idx.get(&pl.pos1), pos_to_idx.get(&pl.pos2)) else {
                continue;
            };
            if u == v {
                continue;
            }
            let cis = pl.c00.saturating_add(pl.c11);
            let trans = pl.c01.saturating_add(pl.c10);
            let tot = cis.saturating_add(trans);
            let maj = cis.max(trans);
            if maj >= 2 && maj.saturating_mul(20) >= tot.saturating_mul(17) {
                let rel = if cis >= trans { 0u8 } else { 1u8 };
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                phase_edges.push((maj, tot, a, b, rel));
            }
        }
        phase_edges.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        let mut uf = ParityUf::new(m);
        for &(_, _, u, v, rel) in &phase_edges {
            uf.union(u, v, rel);
        }

        let mut comp_root = vec![0usize; m];
        let mut snv_phase = vec![0u8; m];
        for i in 0..m {
            let (r, p) = uf.find(i);
            comp_root[i] = r;
            snv_phase[i] = p;
        }

        // Check internal 2-coloring consistency per component; break inconsistent blocks to singletons.
        let mut comp_agree: FastHashMap<usize, (u64, u64)> = FastHashMap::default();
        for &(w, _, u, v, rel) in &phase_edges {
            let r = comp_root[u];
            if r != comp_root[v] {
                continue;
            }
            let entry = comp_agree.entry(r).or_insert((0, 0));
            entry.1 += w as u64;
            if (snv_phase[u] ^ snv_phase[v]) == rel {
                entry.0 += w as u64;
            }
        }
        for i in 0..m {
            let r = comp_root[i];
            if let Some(&(ag, tot)) = comp_agree.get(&r) {
                if tot > 0 && ag.saturating_mul(20) < tot.saturating_mul(17) {
                    comp_root[i] = i;
                    snv_phase[i] = 0;
                }
            }
        }

        // Group SNVs by verified diploid block root.
        let mut blocks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &r) in comp_root.iter().enumerate() {
            blocks.entry(r).or_default().push(i);
        }

        // Map SNV index -> linked branch splice edges (ref_cnt, alt_cnt).
        let mut links_by_snv: Vec<Vec<(usize, u32, u32)>> = vec![Vec::new(); m];
        for &(snv_pos, eid, rc, ac) in &inp.junc_links {
            if eid >= edges.len()
                || edges[eid].kind != EdgeKind::Splice
                || !is_branch[eid]
                || rc.saturating_add(ac) < 2
            {
                continue;
            }
            if let Some(&si) = pos_to_idx.get(&snv_pos) {
                links_by_snv[si].push((eid, rc, ac));
            }
        }

        // 2. Solve each diploid block independently.
        let mut needed_reach_sources: Vec<usize> = Vec::new();
        let mut block_assignments: Vec<Vec<(usize, EdgeHapAssign)>> = Vec::new();

        for (_root, members) in blocks {
            let mut h0_base: u64 = 0;
            let mut h1_base: u64 = 0;
            // Collect per-edge observations across SNVs in this block: (snv_pos, h0, h1)
            let mut edge_obs: BTreeMap<usize, Vec<(u32, u32, u32)>> = BTreeMap::new();

            for &si in &members {
                let site = &inp.sites[si];
                let ph = snv_phase[si];
                if ph == 0 {
                    h0_base += site.ref_cnt as u64;
                    h1_base += site.alt_cnt as u64;
                } else {
                    h0_base += site.alt_cnt as u64;
                    h1_base += site.ref_cnt as u64;
                }
                for &(eid, rc, ac) in &links_by_snv[si] {
                    let (h0, h1) = if ph == 0 { (rc, ac) } else { (ac, rc) };
                    edge_obs.entry(eid).or_default().push((site.pos, h0, h1));
                }
            }
            if edge_obs.len() < 2 {
                continue;
            }

            let p0 = ((h0_base as f64) / (h0_base.saturating_add(h1_base).max(1) as f64))
                .clamp(0.20, 0.80);
            let p1 = 1.0 - p0;

            // Select consistent max-information non-double-counted (h0, h1) per splice edge.
            let mut edge_best: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
            for (eid, obs_list) in edge_obs {
                let mut strong_h0 = false;
                let mut strong_h1 = false;
                let mut best: Option<(u32, u32, u32)> = None; // (pos, h0, h1)
                for (pos, h0, h1) in obs_list {
                    if h0 >= 3 && h0 >= h1.saturating_mul(4) {
                        strong_h0 = true;
                    }
                    if h1 >= 3 && h1 >= h0.saturating_mul(4) {
                        strong_h1 = true;
                    }
                    let tot = h0.saturating_add(h1);
                    let maj = h0.max(h1);
                    let replace = match best {
                        None => true,
                        Some((bp, bh0, bh1)) => {
                            let btot = bh0.saturating_add(bh1);
                            let bmaj = bh0.max(bh1);
                            (tot, maj, std::cmp::Reverse(pos)) > (btot, bmaj, std::cmp::Reverse(bp))
                        }
                    };
                    if replace {
                        best = Some((pos, h0, h1));
                    }
                }
                if strong_h0 && strong_h1 {
                    continue; // Intra-block conflict -> reject this edge in this block
                }
                if let Some((_, h0, h1)) = best {
                    edge_best.insert(eid, (h0, h1));
                }
            }
            if edge_best.len() < 2 {
                continue;
            }

            // 2a. Direct one-sided binomial test against block baseline allele frequency (p0, p1).
            let mut assigned: BTreeMap<usize, EdgeHapAssign> = BTreeMap::new();
            for (&eid, &(h0, h1)) in &edge_best {
                let n = h0.saturating_add(h1);
                if n < 3 {
                    continue;
                }
                let f0 = (h0 as f64) / (n as f64);
                let f1 = (h1 as f64) / (n as f64);
                if h0 >= 3 && f0 >= 0.85 {
                    let pv = binom_upper_tail(n, h0, p0);
                    if pv <= 0.035 {
                        assigned.insert(
                            eid,
                            EdgeHapAssign {
                                hap: 0,
                                support: h0,
                                purity: f0,
                                p_val: pv,
                                via_fisher: false,
                            },
                        );
                    }
                } else if h1 >= 3 && f1 >= 0.85 {
                    let pv = binom_upper_tail(n, h1, p1);
                    if pv <= 0.035 {
                        assigned.insert(
                            eid,
                            EdgeHapAssign {
                                hap: 1,
                                support: h1,
                                purity: f1,
                                p_val: pv,
                                via_fisher: false,
                            },
                        );
                    }
                }
            }

            // 2b. Differential competing-fork 2x2 Fisher rescue (immune to strong ASE!).
            let best_vec: Vec<(usize, u32, u32)> = edge_best
                .iter()
                .map(|(&eid, &(h0, h1))| (eid, h0, h1))
                .collect();
            for i in 0..best_vec.len() {
                let (e1, a0, a1) = best_vec[i];
                let na = a0.saturating_add(a1);
                if na < 3 {
                    continue;
                }
                let fa0 = (a0 as f64) / (na as f64);
                for &(e2, b0, b1) in &best_vec[(i + 1)..] {
                    if edges[e1].from != edges[e2].from && edges[e1].to != edges[e2].to {
                        continue; // Must be competing branches of the same fork
                    }
                    let nb = b0.saturating_add(b1);
                    if nb < 3 {
                        continue;
                    }
                    let fb0 = (b0 as f64) / (nb as f64);
                    if (fa0 - fb0).abs() < 0.45 {
                        continue;
                    }
                    let pf = fisher_exact_two_sided(a0, a1, b0, b1);
                    if pf > 0.035 {
                        continue;
                    }
                    let (hap1, sup1, pur1, hap2, sup2, pur2) = if fa0 > fb0 {
                        (0u8, a0, fa0, 1u8, b1, 1.0 - fb0)
                    } else {
                        (1u8, a1, 1.0 - fa0, 0u8, b0, fb0)
                    };
                    if sup1 >= 3 && pur1 >= 0.80 {
                        assigned.entry(e1).or_insert(EdgeHapAssign {
                            hap: hap1,
                            support: sup1,
                            purity: pur1,
                            p_val: pf,
                            via_fisher: true,
                        });
                    }
                    if sup2 >= 3 && pur2 >= 0.80 {
                        assigned.entry(e2).or_insert(EdgeHapAssign {
                            hap: hap2,
                            support: sup2,
                            purity: pur2,
                            p_val: pf,
                            via_fisher: true,
                        });
                    }
                }
            }

            if assigned.len() >= 2 {
                let list: Vec<(usize, EdgeHapAssign)> = assigned.into_iter().collect();
                for &(eid, _) in &list {
                    needed_reach_sources.push(edges[eid].to);
                }
                block_assignments.push(list);
            }
        }

        if block_assignments.is_empty() {
            continue;
        }
        let reach = compute_reachability(exons.len(), edges, &needed_reach_sources);

        // 3. Emit DAG-ordered cis and trans constraints between reachable branch splice edges.
        for list in block_assignments {
            for i in 0..list.len() {
                let (e1, a1) = list[i];
                for &(e2, a2) in &list[(i + 1)..] {
                    let ((ea, aa), (eb, ab)) = if edges[e1].to <= edges[e2].from {
                        ((e1, a1), (e2, a2))
                    } else if edges[e2].to <= edges[e1].from {
                        ((e2, a2), (e1, a1))
                    } else {
                        continue; // Overlapping / mutually exclusive edges cannot co-occur on a path
                    };
                    let ea_to = edges[ea].to;
                    let eb_from = edges[eb].from;
                    if !reach
                        .get(&ea_to)
                        .and_then(|v| v.get(eb_from))
                        .copied()
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    let sup = aa.support.min(ab.support) as f32;
                    if aa.hap == ab.hap {
                        if direct_lr_pairs.contains_key(&(ea, eb)) {
                            continue;
                        }
                        let entry = cis_agg
                            .entry((ea, eb))
                            .or_insert_with(|| vec![0.0f32; n_rna]);
                        if sup > entry[s] {
                            entry[s] = sup;
                        }
                    } else {
                        // Strict trans-conflict gate: never emit if direct read/LR cis exists in sample s.
                        let direct_cis_s = direct_read_pairs_per_sample[s]
                            .get(&(ea, eb))
                            .copied()
                            .unwrap_or(0.0);
                        if direct_cis_s >= 1.0 || direct_lr_pairs.contains_key(&(ea, eb)) {
                            continue;
                        }
                        let ok_strict = aa.support >= 4
                            && ab.support >= 4
                            && ((aa.purity >= 0.90
                                && ab.purity >= 0.90
                                && aa.p_val <= 0.015
                                && ab.p_val <= 0.015)
                                || (aa.via_fisher
                                    && ab.via_fisher
                                    && aa.purity >= 0.85
                                    && ab.purity >= 0.85
                                    && aa.p_val <= 0.01
                                    && ab.p_val <= 0.01));
                        if ok_strict {
                            let entry = trans_agg
                                .entry((ea, eb))
                                .or_insert_with(|| vec![0.0f32; n_rna]);
                            if sup > entry[s] {
                                entry[s] = sup;
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Deterministically rank and cap cis PhasedSubpaths & trans SnvTransConflicts.
    let mut cis_scored: Vec<(f32, usize, usize, Vec<f32>)> = cis_agg
        .into_iter()
        .map(|((ea, eb), cnts)| {
            let tot: f32 = cnts.iter().sum();
            (tot, ea, eb, cnts)
        })
        .collect();
    cis_scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    cis_scored.truncate(MAX_SNV_CIS_SUBPATHS_PER_LOCUS);
    cis_scored.sort_by_key(|x| (x.1, x.2));

    let cis_subpaths: Vec<PhasedSubpath> = cis_scored
        .into_iter()
        .map(|(_, ea, eb, counts_per_sample)| PhasedSubpath {
            edge_seq: smallvec![ea, eb],
            counts_per_sample,
            is_gapped: true,
            is_long_read: false,
            is_snv_phased: true,
            expected_span_bp: 0,
        })
        .collect();

    let mut trans_scored: Vec<(f32, usize, usize, Vec<f32>)> = trans_agg
        .into_iter()
        .map(|((ea, eb), cnts)| {
            let tot: f32 = cnts.iter().sum();
            (tot, ea, eb, cnts)
        })
        .collect();
    trans_scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    trans_scored.truncate(MAX_SNV_TRANS_CONFLICTS_PER_LOCUS);
    trans_scored.sort_by_key(|x| (x.1, x.2));

    let trans_conflicts: Vec<SnvTransConflict> = trans_scored
        .into_iter()
        .map(|(_, edge_a, edge_b, counts_per_sample)| SnvTransConflict {
            edge_a,
            edge_b,
            counts_per_sample,
        })
        .collect();

    if crate::flow::flow_prof_enabled() {
        use std::sync::atomic::Ordering;
        let tot_sites: u64 = snv_per_sample.iter().map(|i| i.sites.len() as u64).sum();
        if tot_sites > 0 {
            crate::flow::FLOW_SOLVE_PROFILE
                .n_snv_loci
                .fetch_add(1, Ordering::Relaxed);
            crate::flow::FLOW_SOLVE_PROFILE
                .n_snv_sites_used
                .fetch_add(tot_sites, Ordering::Relaxed);
        }
        if !cis_subpaths.is_empty() {
            crate::flow::FLOW_SOLVE_PROFILE
                .n_snv_cis_emitted
                .fetch_add(cis_subpaths.len() as u64, Ordering::Relaxed);
        }
        if !trans_conflicts.is_empty() {
            crate::flow::FLOW_SOLVE_PROFILE
                .n_snv_trans_emitted
                .fetch_add(trans_conflicts.len() as u64, Ordering::Relaxed);
        }
    }

    (cis_subpaths, trans_conflicts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::solve_nmf_flow;
    use crate::types::{
        CohortCalibration, RnaCalibration, SampleAffinityMatrix, SpliceGraph, Strand, StrandMode,
    };

    fn mk_exon(id: usize, start: u32, end: u32, cov: Vec<f32>, p_tss: f32, p_tes: f32) -> ExonNode {
        let n = cov.len();
        ExonNode {
            id,
            start,
            end,
            is_tss_candidate: p_tss >= 0.5,
            is_tes_candidate: p_tes >= 0.5,
            p_tss,
            p_tes,
            cov_per_sample: cov,
            cov_cv_per_sample: vec![0.1; n],
            adj_intron_cov_per_sample: vec![0.0; n],
        }
    }

    fn mk_edge(id: usize, from: usize, to: usize, kind: EdgeKind, cov: Vec<f32>) -> GraphEdge {
        let sup: f32 = cov.iter().sum();
        GraphEdge {
            id,
            from,
            to,
            kind,
            cov_per_sample: cov,
            eff_len: 100.0,
            overhang_entropy: 2.0,
            junc_canonical_logodds: 4.0,
            junc_active_sample_frac: 1.0,
            junc_support: sup,
            junc_phasing_ratio: 0.0,
        }
    }

    fn mk_calib(n: usize) -> CohortCalibration {
        CohortCalibration {
            rna: (0..n)
                .map(|i| RnaCalibration {
                    sample_name: format!("s{i}"),
                    strand_mode: StrandMode::Rf,
                    is_paired_end: true,
                    insert_median: 200.0,
                    insert_mad: 40.0,
                    insert_p99: 400.0,
                    mu_bg: 0.05,
                    alpha_bg: 0.2,
                    pre_mrna_ratio: 0.02,
                    norm_factor: 1.0,
                    mapped_bp: 1e7,
                    ..Default::default()
                })
                .collect(),
            nascent: Vec::new(),
            affinity: SampleAffinityMatrix::new(n, 0),
            long_reads: Vec::new(),
            ..Default::default()
        }
    }

    /// Distant 2-bubble locus (E0 -> {E1, E2} -> E3 [2 kb constitutive bridge] -> {E4, E5} -> E6)
    /// where Bubble 1 and Bubble 2 are separated by 2,000 bp (zero spanning short reads) and
    /// have identical 50/50 abundance in N=1 sample (zero covariation rank!).
    fn build_distant_2_bubble_graph(
        w_a: Vec<f32>,
        w_b: Vec<f32>,
    ) -> (Vec<ExonNode>, Vec<GraphEdge>) {
        let n = w_a.len();
        let tot: Vec<f32> = (0..n).map(|s| w_a[s] + w_b[s]).collect();
        let exons = vec![
            mk_exon(0, 1000, 1200, tot.clone(), 0.95, 0.01),
            mk_exon(1, 1500, 1650, w_a.clone(), 0.01, 0.01),
            mk_exon(2, 1800, 1950, w_b.clone(), 0.01, 0.01),
            mk_exon(3, 2500, 4500, tot.clone(), 0.01, 0.01), // 2 kb intermediate exon!
            mk_exon(4, 5000, 5150, w_a.clone(), 0.01, 0.01),
            mk_exon(5, 5300, 5450, w_b.clone(), 0.01, 0.01),
            mk_exon(6, 5800, 6100, tot.clone(), 0.01, 0.95),
        ];
        // Source = 7, Sink = 8
        let edges = vec![
            mk_edge(0, 7, 0, EdgeKind::SourceToExon, tot.clone()),
            mk_edge(1, 0, 1, EdgeKind::Splice, w_a.clone()), // B1_A
            mk_edge(2, 0, 2, EdgeKind::Splice, w_b.clone()), // B1_B
            mk_edge(3, 1, 3, EdgeKind::Splice, w_a.clone()), // B1_A exit
            mk_edge(4, 2, 3, EdgeKind::Splice, w_b.clone()), // B1_B exit
            mk_edge(5, 3, 4, EdgeKind::Splice, w_a.clone()), // B2_A
            mk_edge(6, 3, 5, EdgeKind::Splice, w_b.clone()), // B2_B
            mk_edge(7, 4, 6, EdgeKind::Splice, w_a),         // B2_A exit
            mk_edge(8, 5, 6, EdgeKind::Splice, w_b),         // B2_B exit
            mk_edge(9, 6, 8, EdgeKind::ExonToSink, tot),
        ];
        (exons, edges)
    }

    #[test]
    fn snv_multi_hop_haplotype_phasing_resolves_n1_equal_abundance_distant_2_bubble() {
        // N=1, equal abundance (25.0 vs 25.0), 2 kb between bubbles -> mathematically unidentifiable
        // without heterozygous SNV phasing.
        let (exons, edges) = build_distant_2_bubble_graph(vec![25.0], vec![25.0]);
        // Two het SNVs inside E3 (at 2600 near B1 exit, and 4400 near B2 entry) chained via SNV_mid=3500
        // with alternating trans/cis parity so ParityUf must solve a 3-node multi-hop block!
        let snv_input = vec![SampleLocusSnvInput {
            sites: vec![
                TileSnvSite {
                    pos: 2600,
                    ref_base: 0,
                    alt_base: 2,
                    ref_cnt: 25,
                    alt_cnt: 25,
                },
                TileSnvSite {
                    pos: 3500,
                    ref_base: 1,
                    alt_base: 3,
                    ref_cnt: 25,
                    alt_cnt: 25,
                },
                TileSnvSite {
                    pos: 4400,
                    ref_base: 0,
                    alt_base: 1,
                    ref_cnt: 25,
                    alt_cnt: 25,
                },
            ],
            // Edge 3 (B1_A) carries REF at 2600; Edge 4 (B1_B) carries ALT at 2600.
            // 2600 & 3500 are TRANS (c01=12, c10=12); 3500 & 4400 are CIS (c00=12, c11=12)
            // => 2600 & 4400 are TRANS! So H0 has (2600=REF, 4400=ALT) and H1 has (2600=ALT, 4400=REF).
            // Therefore Edge 5 (B2_A) carries ALT at 4400 (H0 = cis with Edge 3!),
            // and Edge 6 (B2_B) carries REF at 4400 (H1 = cis with Edge 4!).
            junc_links: vec![
                (2600, 3, 14, 0),
                (2600, 4, 0, 14),
                (4400, 5, 0, 14),
                (4400, 6, 14, 0),
            ],
            pair_links: vec![
                TileSnvPairLink {
                    pos1: 2600,
                    pos2: 3500,
                    c00: 0,
                    c01: 12,
                    c10: 12,
                    c11: 0,
                },
                TileSnvPairLink {
                    pos1: 3500,
                    pos2: 4400,
                    c00: 12,
                    c01: 0,
                    c10: 0,
                    c11: 12,
                },
            ],
        }];

        let (cis, trans) = extract_locus_snv_phasing(&exons, &edges, 1, &[], &snv_input);
        assert_eq!(cis.len(), 2, "expected 2 cis SNV subpaths, got {:?}", cis);
        assert!(cis.iter().all(|q| q.is_snv_phased && q.is_gapped));
        assert!(cis.iter().any(|q| q.edge_seq.as_slice() == [3, 5]));
        assert!(cis.iter().any(|q| q.edge_seq.as_slice() == [4, 6]));

        assert_eq!(
            trans.len(),
            2,
            "expected 2 trans conflicts, got {:?}",
            trans
        );
        assert!(trans.iter().any(|t| t.edge_a == 3 && t.edge_b == 6));
        assert!(trans.iter().any(|t| t.edge_a == 4 && t.edge_b == 5));

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 1000,
            end: 6100,
            strand: Strand::Plus,
            source_node: 7,
            sink_node: 8,
            exons,
            edges,
            phased_subpaths: cis,
            snv_trans_conflicts: trans,
            locus_bg_per_sample: vec![0.05],
            ..Default::default()
        };
        let out = solve_nmf_flow(&graph, &mk_calib(1));
        assert_eq!(
            out.len(),
            2,
            "SNV haplotype phasing must resolve exactly 2 true isoforms at N=1 equal abundance"
        );
        for tx in &out {
            assert_eq!(tx.identifiability.total_bubbles, 2);
            assert_eq!(tx.identifiability.phased_bubbles, 2);
            assert_eq!(tx.identifiability.snv_phased_bubbles, 2);
            assert!(
                tx.identifiability.snv_haplotype_support >= 10.0,
                "expected positive snv_haplotype_support, got {}",
                tx.identifiability.snv_haplotype_support
            );
            assert!(
                (tx.identifiability.identifiability_score - 1.0).abs() < 1e-5,
                "expected certified score 1.0, got {:?}",
                tx.identifiability
            );
        }
        // Verify exact true intron chains (zero chimeras!)
        let chains: Vec<Vec<(u32, u32)>> = out.iter().map(|t| t.introns.clone()).collect();
        let true_a = vec![(1200, 1500), (1650, 2500), (4500, 5000), (5150, 5800)];
        let true_b = vec![(1200, 1800), (1950, 2500), (4500, 5300), (5450, 5800)];
        assert!(
            chains.contains(&true_a),
            "missing true isoform A: {:?}",
            chains
        );
        assert!(
            chains.contains(&true_b),
            "missing true isoform B: {:?}",
            chains
        );
    }

    #[test]
    fn snv_phasing_never_pools_opposite_phase_donors_and_protects_biallelic_branches() {
        // Multi-donor N=2 cohort with OPPOSITE genotype phase between Donor 0 and Donor 1:
        // Donor 0: (3, 5) on REF, (4, 6) on ALT
        // Donor 1: (3, 5) on ALT, (4, 6) on REF
        // Per-sample diploid solving must produce POSITIVE cis support for BOTH donors without cancellation!
        let (exons, edges) = build_distant_2_bubble_graph(vec![20.0, 20.0], vec![20.0, 20.0]);
        let snv_inputs = vec![
            SampleLocusSnvInput {
                sites: vec![TileSnvSite {
                    pos: 3000,
                    ref_base: 0,
                    alt_base: 2,
                    ref_cnt: 20,
                    alt_cnt: 20,
                }],
                junc_links: vec![
                    (3000, 3, 12, 0),
                    (3000, 5, 12, 0),
                    (3000, 4, 0, 12),
                    (3000, 6, 0, 12),
                ],
                pair_links: Vec::new(),
            },
            SampleLocusSnvInput {
                sites: vec![TileSnvSite {
                    pos: 3000,
                    ref_base: 0,
                    alt_base: 2,
                    ref_cnt: 20,
                    alt_cnt: 20,
                }],
                junc_links: vec![
                    (3000, 3, 0, 10),
                    (3000, 5, 0, 10),
                    (3000, 4, 10, 0),
                    (3000, 6, 10, 0),
                ],
                pair_links: Vec::new(),
            },
        ];
        let (cis, trans) = extract_locus_snv_phasing(&exons, &edges, 2, &[], &snv_inputs);
        let q35 = cis
            .iter()
            .find(|q| q.edge_seq.as_slice() == [3, 5])
            .expect("cis [3, 5] must survive opposite-phase donors");
        assert_eq!(q35.counts_per_sample, vec![12.0, 10.0]);
        let q46 = cis
            .iter()
            .find(|q| q.edge_seq.as_slice() == [4, 6])
            .expect("cis [4, 6] must survive opposite-phase donors");
        assert_eq!(q46.counts_per_sample, vec![12.0, 10.0]);
        assert!(trans
            .iter()
            .any(|t| t.edge_a == 3 && t.edge_b == 6 && t.counts_per_sample == vec![12.0, 10.0]));

        // Biallelic branch protection: edge 6 is expressed 50/50 from BOTH haplotypes (h0=10, h1=10),
        // while edge 3 & edge 5 are H0-specific -> cis [3, 5] MUST be emitted, ZERO trans conflict on (3, 6)!
        let biallelic_input = vec![SampleLocusSnvInput {
            sites: vec![TileSnvSite {
                pos: 3000,
                ref_base: 0,
                alt_base: 2,
                ref_cnt: 25,
                alt_cnt: 25,
            }],
            junc_links: vec![
                (3000, 3, 14, 0),  // H0
                (3000, 5, 14, 0),  // H0
                (3000, 6, 10, 10), // biallelic (50/50)
            ],
            pair_links: Vec::new(),
        }];
        let (cis_bi, trans_bi) =
            extract_locus_snv_phasing(&exons, &edges, 1, &[], &biallelic_input);
        assert_eq!(cis_bi.len(), 1);
        assert_eq!(cis_bi[0].edge_seq.as_slice(), &[3, 5]);
        assert!(
            trans_bi.is_empty(),
            "biallelic edge 6 must NOT generate a false SnvTransConflict: {:?}",
            trans_bi
        );
    }

    #[test]
    fn snv_fisher_rescue_handles_strong_ase_competing_fork() {
        // Under 75/25 ASE (p0=0.75), edge 3 has (h0=6, h1=0) -> binom(6,6,0.75)=0.178 (too high alone),
        // while competing fork edge 4 has (h0=0, h1=6) -> Fisher([[6,0],[0,6]])=0.0022 <= 0.035!
        let (exons, edges) = build_distant_2_bubble_graph(vec![30.0], vec![10.0]);
        let ase_input = vec![SampleLocusSnvInput {
            sites: vec![TileSnvSite {
                pos: 3000,
                ref_base: 0,
                alt_base: 2,
                ref_cnt: 75,
                alt_cnt: 25,
            }],
            junc_links: vec![
                (3000, 3, 6, 0),
                (3000, 4, 0, 6),
                (3000, 5, 6, 0),
                (3000, 6, 0, 6),
            ],
            pair_links: Vec::new(),
        }];
        let (cis, _trans) = extract_locus_snv_phasing(&exons, &edges, 1, &[], &ase_input);
        assert!(
            cis.iter().any(|q| q.edge_seq.as_slice() == [3, 5]),
            "Fisher competing-fork rescue must assign H0 under 75/25 ASE: {:?}",
            cis
        );
        assert!(
            cis.iter().any(|q| q.edge_seq.as_slice() == [4, 6]),
            "Fisher competing-fork rescue must assign H1 under 75/25 ASE: {:?}",
            cis
        );
    }
}
