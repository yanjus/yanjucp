// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! VRP-specific LNS destroy operators on the giant-tour successor model of
//! [`crate::cvrp`] (customer removal, plugged into `yanju_search::LnsStrategy`
//! as [`yanju_search::LnsNeighbourhood::Custom`]).
//!
//! Removing a customer `c` releases `succ[c]` and `succ[pred(c)]` (so `c` can
//! leave its route and its neighbours can be re-linked). With only those arcs
//! free, a removed customer could only go back into one of the holes left by
//! the removal, so each operator also releases the outgoing arc of the
//! [`INSERTION_POINTS`] customers nearest to every removed customer: these are
//! the places where it can be re-inserted (`a -> c -> b` in place of `a -> b`).
//! Customers are released in the operator's removal order until about
//! [`LnsContext::relax`] successor variables are free (route removal: whole
//! routes until at least `relax` customers are removed), so the adaptive
//! neighbourhood size of `LnsStrategy` applies to these operators too. The
//! repair search (cheapest-arc successor branching) then rebuilds the
//! released part of the tour.

use std::sync::Arc;
use yanju_core::variables::VarId;
use yanju_search::{LnsContext, Neighbourhood, SplitMix64};

/// Out-arcs released around each removed customer (re-insertion points).
pub(crate) const INSERTION_POINTS: usize = 3;
/// Randomisation of the ranked selections (Ropke and Pisinger's `p`): rank
/// `floor(y^p * n)` is taken with `y` uniform in `[0, 1)`; larger = greedier.
const SHAW_P: i32 = 6;
const WORST_P: i32 = 3;
/// Longest string removed from one route by [`Removal::String`].
const MAX_STRING: usize = 10;

/// Customer-removal operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Removal {
    /// Shaw / related removal: grow a set of customers related to a random
    /// removed one by distance and time-window start (P. Shaw, CP 1998,
    /// <https://doi.org/10.1007/3-540-49481-2_30>).
    Shaw,
    /// Remove every customer of random routes.
    Route,
    /// Remove customers whose detour `d(p,c) + d(c,n) - d(p,n)` is largest
    /// (worst removal of Ropke and Pisinger, Transportation Science, 2006).
    WorstCost,
    /// SISR-like string removal: consecutive customers from the routes of a
    /// random customer's nearest neighbours (after J. Christiaens,
    /// G. Vanden Berghe, "Slack induction by string removals for vehicle
    /// routing problems", Transportation Science, 2020).
    String,
}

impl Removal {
    pub(crate) const ALL: [Removal; 4] = [
        Removal::Shaw,
        Removal::Route,
        Removal::WorstCost,
        Removal::String,
    ];
}

/// Problem data the operators need, in giant-tour node indices (`0..k` depot
/// copies, `k..k+c` customers), shared by every operator of one solve.
pub(crate) struct RemovalData {
    /// Successor variable of each giant node.
    pub(crate) succ: Vec<VarId>,
    /// Number of depot copies.
    pub(crate) k: usize,
    /// Arc lengths between giant nodes.
    pub(crate) dist: Arc<[Vec<i64>]>,
    /// Earliest service start of each giant node.
    pub(crate) earliest: Vec<i64>,
    /// Per customer giant node, the other customers by increasing distance.
    pub(crate) near: Vec<Vec<usize>>,
}

impl RemovalData {
    pub(crate) fn new(
        succ: Vec<VarId>,
        k: usize,
        dist: Arc<[Vec<i64>]>,
        earliest: Vec<i64>,
    ) -> Self {
        let nn = succ.len();
        let near = (0..nn)
            .map(|g| {
                if g < k {
                    return Vec::new();
                }
                let mut o: Vec<usize> = (k..nn).filter(|&h| h != g).collect();
                o.sort_by_key(|&h| (dist[g][h].min(dist[h][g]), h));
                o
            })
            .collect();
        RemovalData {
            succ,
            k,
            dist,
            earliest,
            near,
        }
    }
}

/// One customer-removal operator.
pub(crate) struct VrpRemoval {
    pub(crate) kind: Removal,
    pub(crate) data: Arc<RemovalData>,
}

impl VrpRemoval {
    pub(crate) fn new(kind: Removal, data: Arc<RemovalData>) -> Self {
        VrpRemoval { kind, data }
    }
}

/// Rank `floor(y^p * n)` of `n > 0` ranked items.
fn ranked(rng: &mut SplitMix64, n: usize, p: i32) -> usize {
    ((rng.unit_f64().powi(p) * n as f64) as usize).min(n - 1)
}

impl Neighbourhood for VrpRemoval {
    fn name(&self) -> &str {
        match self.kind {
            Removal::Shaw => "shaw",
            Removal::Route => "route",
            Removal::WorstCost => "worst-cost",
            Removal::String => "string",
        }
    }

    fn relax(&self, ctx: &LnsContext<'_>, rng: &mut SplitMix64, out: &mut Vec<VarId>) {
        let data = &*self.data;
        let (k, nn) = (data.k, data.succ.len());
        let cust = nn - k;
        if cust == 0 {
            return;
        }
        // Decode the incumbent tour.
        let nxt: Vec<usize> = data
            .succ
            .iter()
            .map(|v| usize::try_from(ctx.incumbent[v]).unwrap_or(0).min(nn - 1))
            .collect();
        let mut pred = vec![0usize; nn];
        for (g, &n) in nxt.iter().enumerate() {
            pred[n] = g;
        }
        let mut route_of = vec![usize::MAX; nn];
        let mut routes: Vec<Vec<usize>> = Vec::with_capacity(k);
        for m in 0..k {
            let mut r = Vec::new();
            let mut g = nxt[m];
            while g >= k && r.len() < cust {
                route_of[g] = routes.len();
                r.push(g);
                g = nxt[g];
            }
            routes.push(r);
        }
        // Upper bound on removed customers; the release loop below stops once
        // `ctx.relax` successor variables are free.
        let q = ctx.relax.clamp(1, cust);
        let mut removed = vec![false; nn];
        let mut list: Vec<usize> = Vec::with_capacity(q);
        let remove = |g: usize, removed: &mut Vec<bool>, list: &mut Vec<usize>| {
            if g >= k && !std::mem::replace(&mut removed[g], true) {
                list.push(g);
            }
        };
        let random_customer = |rng: &mut SplitMix64| k + rng.below(cust as u64) as usize;

        match self.kind {
            Removal::Shaw => {
                let dmax = data
                    .dist
                    .iter()
                    .flatten()
                    .copied()
                    .max()
                    .unwrap_or(1)
                    .max(1) as f64;
                let (emin, emax) = (k..nn).fold((i64::MAX, i64::MIN), |(lo, hi), g| {
                    (lo.min(data.earliest[g]), hi.max(data.earliest[g]))
                });
                let espan = (emax.saturating_sub(emin)).max(1) as f64;
                remove(random_customer(rng), &mut removed, &mut list);
                while list.len() < q {
                    let r = list[rng.below(list.len() as u64) as usize];
                    let mut cand: Vec<(f64, usize)> = (k..nn)
                        .filter(|&g| !removed[g])
                        .map(|g| {
                            let d = data.dist[r][g].min(data.dist[g][r]) as f64 / dmax;
                            let t = (data.earliest[r] - data.earliest[g]).abs() as f64 / espan;
                            (d + t, g)
                        })
                        .collect();
                    if cand.is_empty() {
                        break;
                    }
                    cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    let g = cand[ranked(rng, cand.len(), SHAW_P)].1;
                    remove(g, &mut removed, &mut list);
                }
            }
            Removal::Route => {
                let mut ids: Vec<usize> = (0..routes.len())
                    .filter(|&r| !routes[r].is_empty())
                    .collect();
                while list.len() < q && !ids.is_empty() {
                    let i = rng.below(ids.len() as u64) as usize;
                    for &g in &routes[ids.swap_remove(i)] {
                        remove(g, &mut removed, &mut list);
                    }
                }
            }
            Removal::WorstCost => {
                let mut cand: Vec<(i64, usize)> = (k..nn)
                    .map(|c| {
                        let (p, n) = (pred[c], nxt[c]);
                        let gain = data.dist[p][c]
                            .saturating_add(data.dist[c][n])
                            .saturating_sub(data.dist[p][n]);
                        (gain, c)
                    })
                    .collect();
                cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                while list.len() < q && !cand.is_empty() {
                    let i = ranked(rng, cand.len(), WORST_P);
                    remove(cand.remove(i).1, &mut removed, &mut list);
                }
            }
            Removal::String => {
                let seed = random_customer(rng);
                let mut touched = vec![false; routes.len()];
                for &c in std::iter::once(&seed).chain(&data.near[seed]) {
                    if list.len() >= q {
                        break;
                    }
                    let r = route_of[c];
                    if r == usize::MAX || std::mem::replace(&mut touched[r], true) {
                        continue;
                    }
                    let route = &routes[r];
                    let at = route.iter().position(|&g| g == c).unwrap_or(0);
                    let lmax = route.len().min(MAX_STRING).min(q - list.len()).max(1);
                    let len = 1 + rng.below(lmax as u64) as usize;
                    // A window of `len` positions containing `at`.
                    let lo = at.saturating_sub(len - 1);
                    let hi = at.min(route.len() - len);
                    let s = lo + rng.below((hi - lo + 1) as u64) as usize;
                    for &g in &route[s..s + len] {
                        remove(g, &mut removed, &mut list);
                    }
                }
            }
        }

        // Release the removed customers, their predecessors and the insertion
        // points, in removal order, until `ctx.relax` variables are free
        // (route removal always releases whole routes).
        let target = if self.kind == Removal::Route {
            usize::MAX
        } else {
            ctx.relax
        };
        let mut free = vec![false; nn];
        let mut n_free = 0;
        for &c in &list {
            if n_free >= target {
                break;
            }
            let ins = data.near[c]
                .iter()
                .copied()
                .filter(|&h| !removed[h])
                .take(INSERTION_POINTS);
            for g in [c, pred[c]].into_iter().chain(ins) {
                if !std::mem::replace(&mut free[g], true) {
                    out.push(data.succ[g]);
                    n_free += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use yanju_core::variables::Assignment;

    /// 2 depot copies (giant 0, 1) and 6 customers (giant 2..8) on a line at
    /// x = 10 * g; tour 0 -> 2 -> 3 -> 4 -> 1 -> 5 -> 6 -> 7 -> 0, so route 0 is
    /// {2, 3, 4} and route 1 is {5, 6, 7}. `succ[g] = VarId(g)`.
    fn setup(kind: Removal) -> (VrpRemoval, Vec<VarId>, Assignment) {
        let nn = 8;
        let x = |g: usize| if g < 2 { 0 } else { 10 * g as i64 };
        let dist: Vec<Vec<i64>> = (0..nn)
            .map(|i| (0..nn).map(|j| (x(i) - x(j)).abs()).collect())
            .collect();
        let succ: Vec<VarId> = (0..nn as u32).map(VarId).collect();
        let earliest = (0..nn).map(|g| 5 * g as i64).collect();
        let tour = [
            (0, 2),
            (2, 3),
            (3, 4),
            (4, 1),
            (1, 5),
            (5, 6),
            (6, 7),
            (7, 0),
        ];
        let inc: Assignment = tour
            .iter()
            .map(|&(a, b)| (VarId(a), i64::from(b)))
            .collect();
        (
            VrpRemoval::new(
                kind,
                Arc::new(RemovalData::new(succ.clone(), 2, dist.into(), earliest)),
            ),
            succ,
            inc,
        )
    }

    fn released(kind: Removal, fraction: f64, seed: u64) -> (Vec<VarId>, usize) {
        let (op, succ, inc) = setup(kind);
        LnsContext::scoped(&succ, &inc, 0, fraction, |ctx| {
            let mut out = Vec::new();
            op.relax(ctx, &mut SplitMix64::new(seed), &mut out);
            (out, ctx.relax)
        })
    }

    #[test]
    fn test_ranked_stays_in_range() {
        let mut rng = SplitMix64::new(3);
        for n in 1..50 {
            for _ in 0..20 {
                assert!(ranked(&mut rng, n, SHAW_P) < n);
            }
        }
    }

    #[test]
    fn test_operators_release_distinct_successors_close_to_the_target() {
        for kind in Removal::ALL {
            for fraction in [0.05, 0.3, 0.6, 1.0] {
                for seed in 0..40 {
                    let (out, relax) = released(kind, fraction, seed);
                    let set: HashSet<VarId> = out.iter().copied().collect();
                    assert_eq!(set.len(), out.len(), "{kind:?}: duplicates");
                    assert!(out.iter().all(|v| v.0 < 8), "{kind:?}: not a successor");
                    assert!(!out.is_empty(), "{kind:?}");
                    // One removed customer releases at most 2 + INSERTION_POINTS
                    // arcs (route removal: whole routes of 3 customers).
                    let slack = if kind == Removal::Route {
                        8
                    } else {
                        2 + INSERTION_POINTS
                    };
                    assert!(
                        out.len() < relax + slack,
                        "{kind:?} f {fraction}: {} for target {relax}",
                        out.len()
                    );
                }
            }
        }
    }

    #[test]
    fn test_removing_a_customer_frees_it_and_its_predecessor() {
        // Smallest neighbourhood: one customer c, so succ[c] and succ[pred c]
        // come first.
        let pred = [7usize, 4, 0, 2, 3, 1, 5, 6];
        for kind in Removal::ALL {
            for seed in 0..40 {
                let (out, _) = released(kind, 0.01, seed);
                let c = out[0].0 as usize;
                assert!(c >= 2, "{kind:?}: first release is a customer");
                assert_eq!(out[1].0 as usize, pred[c], "{kind:?}");
            }
        }
    }

    #[test]
    fn test_route_removal_takes_whole_routes() {
        // Route 0 = depot copy 0 + {2, 3, 4}; route 1 = depot copy 1 + {5, 6, 7}.
        let mut both = [false; 2];
        for seed in 0..20 {
            let (out, _) = released(Removal::Route, 0.3, seed);
            let set: HashSet<u32> = out.iter().map(|v| v.0).collect();
            let r0 = [0, 2, 3, 4].iter().all(|g| set.contains(g));
            let r1 = [1, 5, 6, 7].iter().all(|g| set.contains(g));
            assert!(r0 || r1, "{out:?}");
            both[usize::from(r1 && !r0)] = true;
        }
        assert_eq!(both, [true, true], "both routes get picked");
    }

    #[test]
    fn test_worst_cost_prefers_the_largest_detour() {
        // Customer 5 (x = 50) sits between depot (x = 0) and 6: detour
        // d(1,5) + d(5,6) - d(1,6) = 50 + 10 - 60 = 0; customer 4 ends route 0:
        // d(3,4) + d(4,depot) - d(3,depot) = 10 + 40 - 30 = 20, the largest,
        // with 7 (10 + 70 - 60 = 20): ties broken by node index.
        let mut hits = 0;
        for seed in 0..200 {
            let (out, _) = released(Removal::WorstCost, 0.01, seed);
            hits += usize::from(out[0].0 == 4);
        }
        assert!(hits > 80, "rank 0 chosen {hits}/200 times");
    }

    #[test]
    fn test_operators_are_deterministic_for_a_seed() {
        for kind in Removal::ALL {
            assert_eq!(released(kind, 0.5, 9), released(kind, 0.5, 9), "{kind:?}");
        }
    }
}
