// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic AND/OR search on a toy decomposable problem: optimal binary search
//! tree over weighted keys (OR = root choice per interval, AND = left/right).

use std::time::{Duration, Instant};

use yanju_core::{
    domain::{Domain, PropagResult},
    state::TrailingStateManager,
    variables::VarId,
    Solver,
};
use yanju_search::{and_or_search, AndOrConfig, AndOrProblem, AndOrResult, Expansion};

type Sv = Solver<TrailingStateManager>;
type Iv = (usize, usize);

#[derive(Clone, Debug, PartialEq)]
enum Tree {
    Empty,
    Node(Box<Tree>, usize, Box<Tree>),
}

fn tree_cost(t: &Tree, freq: &[i64], depth: i64) -> i64 {
    match t {
        Tree::Empty => 0,
        Tree::Node(l, r, rr) => {
            freq[*r] * depth + tree_cost(l, freq, depth + 1) + tree_cost(rr, freq, depth + 1)
        }
    }
}

struct Bst {
    freq: Vec<i64>,
    /// choice variable of interval (lo, hi) at index lo * (n + 1) + hi
    vars: Vec<VarId>,
    n: usize,
    bound_calls: u64,
    sleep: Duration,
}

impl Bst {
    fn new(freq: &[i64], forbidden: &[(usize, usize, usize)]) -> (Sv, Self) {
        let n = freq.len();
        let mut s = Sv::new();
        let mut vars = vec![VarId(0); (n + 1) * (n + 1)];
        for lo in 0..n {
            for hi in lo + 1..=n {
                vars[lo * (n + 1) + hi] =
                    s.add_int_var(Domain::from_range(lo as i64, hi as i64 - 1));
            }
        }
        for &(lo, hi, r) in forbidden {
            let (sm, store) = s.parts_mut();
            store
                .get_int_var_mut(vars[lo * (n + 1) + hi])
                .remove(r as i64, sm);
        }
        assert_ne!(s.propagate(), PropagResult::Failure);
        let p = Bst {
            freq: freq.to_vec(),
            vars,
            n,
            bound_calls: 0,
            sleep: Duration::ZERO,
        };
        (s, p)
    }
}

fn kids(lo: usize, hi: usize, r: usize) -> Vec<Iv> {
    [(lo, r), (r + 1, hi)]
        .into_iter()
        .filter(|c| c.0 < c.1)
        .collect()
}

impl AndOrProblem<TrailingStateManager> for Bst {
    type Node = Iv;
    type Key = Iv;
    type Solution = Tree;

    fn key(&mut self, _: &Sv, n: &Iv) -> Iv {
        *n
    }
    fn choice(&mut self, _: &Sv, &(lo, hi): &Iv) -> (VarId, Vec<i64>) {
        (
            self.vars[lo * (self.n + 1) + hi],
            (lo as i64..hi as i64).collect(),
        )
    }
    fn bound(&mut self, _: &mut Sv, _: &Iv, _: i64) -> PropagResult {
        self.bound_calls += 1;
        PropagResult::NoChange
    }
    fn expand(&mut self, _: &Sv, &(lo, hi): &Iv, r: i64) -> Expansion<Iv, Tree> {
        if !self.sleep.is_zero() {
            std::thread::sleep(self.sleep);
        }
        // An interval pays its total weight (every key one level deeper).
        let cost = self.freq[lo..hi].iter().sum();
        Expansion::And {
            cost,
            children: kids(lo, hi, r as usize),
        }
    }
    fn combine(&mut self, _: &Sv, &(lo, hi): &Iv, r: i64, sols: Vec<Tree>) -> Tree {
        let r = r as usize;
        let mut sols = sols.into_iter();
        let mut side = |c: Iv| {
            if c.0 < c.1 {
                sols.next().unwrap()
            } else {
                Tree::Empty
            }
        };
        let l = side((lo, r));
        let rr = side((r + 1, hi));
        Tree::Node(Box::new(l), r, Box::new(rr))
    }
}

/// Independent brute force: recursion over all trees honouring `forbidden`.
fn brute(freq: &[i64], forbidden: &[(usize, usize, usize)], lo: usize, hi: usize) -> Option<i64> {
    if lo >= hi {
        return Some(0);
    }
    let w: i64 = freq[lo..hi].iter().sum();
    (lo..hi)
        .filter(|&r| !forbidden.contains(&(lo, hi, r)))
        .filter_map(|r| {
            Some(w + brute(freq, forbidden, lo, r)? + brute(freq, forbidden, r + 1, hi)?)
        })
        .min()
}

fn run(
    freq: &[i64],
    forbidden: &[(usize, usize, usize)],
    cfg: AndOrConfig,
) -> (AndOrResult<Tree>, u64) {
    let (mut s, mut p) = Bst::new(freq, forbidden);
    let r = and_or_search(&mut s, &mut p, (0, freq.len()), &cfg);
    assert_eq!(s.depth(), 0);
    (r, p.bound_calls)
}

fn cfg(cache: bool, bound: bool) -> AndOrConfig {
    AndOrConfig {
        cache,
        bound,
        time_limit: None,
    }
}

#[test]
fn all_variants_find_brute_force_optimum_and_solution() {
    let mut seed = 99u64;
    let mut rnd = |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for _ in 0..25 {
        let n = 1 + rnd(7) as usize;
        let freq: Vec<i64> = (0..n).map(|_| rnd(9) as i64).collect();
        let mut forbidden = Vec::new();
        for lo in 0..n {
            for hi in lo + 1..=n {
                if hi - lo > 1 && rnd(6) == 0 {
                    forbidden.push((lo, hi, lo + rnd((hi - lo) as u64) as usize));
                }
            }
        }
        let expected = brute(&freq, &forbidden, 0, n);
        for (cache, bound) in [(true, true), (true, false), (false, true), (false, false)] {
            let (r, _) = run(&freq, &forbidden, cfg(cache, bound));
            assert!(!r.stats.timed_out);
            assert_eq!(r.cost, expected, "{freq:?} {forbidden:?} {cache} {bound}");
            match &r.solution {
                // Depth starting at 1 gives the interval-sum cost.
                Some(t) => assert_eq!(tree_cost(t, &freq, 1), expected.unwrap()),
                None => assert!(expected.is_none()),
            }
        }
    }
}

#[test]
fn cache_hits_and_bound_pruning_effects() {
    let freq = [3, 1, 4, 1, 5, 9, 2, 6];
    let (cached, bc) = run(&freq, &[], cfg(true, true));
    let (nocache, _) = run(&freq, &[], cfg(false, true));
    assert!(cached.stats.cache_hits > 0 && cached.stats.cache_entries > 0);
    assert_eq!(nocache.stats.cache_hits, 0);
    assert!(cached.stats.nodes < nocache.stats.nodes);
    assert!(bc > 0, "bound hook called");
    let (nobound, bc_off) = run(&freq, &[], cfg(true, false));
    assert_eq!(bc_off, 0);
    assert_eq!(nobound.cost, cached.cost);
    let (plain, _) = run(&freq, &[], cfg(false, false));
    assert!(nocache.stats.nodes <= plain.stats.nodes);
    assert_eq!(plain.cost, nocache.cost);
}

#[test]
fn infeasible_has_no_solution() {
    let forb: Vec<_> = (0..3).map(|r| (0, 3, r)).collect();
    let (r, _) = run(&[1, 2, 3], &forb, AndOrConfig::default());
    assert_eq!(r.cost, None);
    assert!(r.solution.is_none() && !r.stats.timed_out);
}

#[test]
fn timeout_immediate_and_mid_search() {
    let zero = AndOrConfig {
        time_limit: Some(Duration::ZERO),
        ..AndOrConfig::default()
    };
    let (r, _) = run(&[1; 10], &[], zero);
    assert!(r.stats.timed_out);
    assert_eq!(r.cost, None);

    let (mut s, mut p) = Bst::new(&[1; 16], &[]);
    p.sleep = Duration::from_millis(1);
    let c = AndOrConfig {
        cache: false,
        bound: false,
        time_limit: Some(Duration::from_millis(50)),
    };
    let t = Instant::now();
    let r = and_or_search(&mut s, &mut p, (0, 16), &c);
    assert!(r.stats.timed_out);
    assert!(t.elapsed() < Duration::from_secs(5));
    assert_eq!(s.depth(), 0, "solver restored after timeout");
    if let (Some(c), Some(t)) = (r.cost, &r.solution) {
        assert_eq!(tree_cost(t, &[1; 16], 1), c, "partial solution is valid");
    }
}

#[test]
fn caller_deadline_is_restored() {
    let far = Instant::now() + Duration::from_secs(3600);
    let (mut s, mut p) = Bst::new(&[1; 6], &[]);
    s.set_deadline(Some(far));
    let c = AndOrConfig {
        time_limit: Some(Duration::from_secs(60)),
        ..AndOrConfig::default()
    };
    let r = and_or_search(&mut s, &mut p, (0, 6), &c);
    assert!(!r.stats.timed_out);
    assert_eq!(s.deadline(), Some(far));

    // No time limit: the caller's deadline is untouched and still honoured.
    let (mut s, mut p) = Bst::new(&[1; 10], &[]);
    s.set_deadline(Some(Instant::now()));
    let r = and_or_search(&mut s, &mut p, (0, 10), &AndOrConfig::default());
    assert!(r.stats.timed_out);
    assert!(s.deadline().is_some());
}
