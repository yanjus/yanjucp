// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Tests for the domain-consistent `AllDifferent` (Régin): differential
//! checks against brute force, Hall-set cases, full-search equivalence with
//! the value-elimination level on all consistency algorithms, and
//! push/pop correctness on both state managers.

use crate::test_util::{doms_of, store_of, Rng};
use crate::{
    AllDiffLevel, AllDifferent, PropCounterLifo, PropCyclicSweep, PropFifo, Sum, VarFifoStamped,
};
use yanju_core::{
    domain::{Domain, DomainStorage, PropagResult},
    solver::Solver,
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::{Assignment, PropId, VarId, VariableStore},
    Propagator,
};

/// Random small instance: 1..=7 variables, sparse domains with holes over a
/// small window (negative values included), sometimes far-apart windows
/// (sparse value union), sometimes copies of an earlier domain, rarely empty.
fn random_doms(r: &mut Rng) -> Vec<Vec<i64>> {
    let n = 1 + r.below(7);
    let base = match r.below(10) {
        0 => -1_000_000,
        1 => i64::MAX - 8,
        2 => i64::MIN,
        _ => 0,
    };
    let far = r.chance(10);
    let width = 3 + r.below(6) as i64;
    let density = 25 + r.below(55) as u64;
    let mut doms: Vec<Vec<i64>> = Vec::new();
    for i in 0..n {
        if i > 0 && r.chance(25) {
            let k = r.below(i);
            doms.push(doms[k].clone());
            continue;
        }
        let shift = if far { r.range(0, 3) * (1i64 << 40) } else { 0 };
        let mut d: Vec<i64> = (0..width)
            .filter(|_| r.chance(density))
            .map(|k| {
                let off = if base == 0 { k - 3 } else { k };
                base.saturating_add(shift).saturating_add(off)
            })
            .collect();
        if d.is_empty() && !r.chance(2) {
            d.push(base.saturating_add(r.range(0, width - 1)));
        }
        d.sort_unstable();
        d.dedup();
        doms.push(d);
    }
    doms
}

/// Brute force: for every variable, the values that appear in some
/// all-different assignment; `None` if there is none. Exhaustive DFS over
/// assignments (skipping used values), stops once every value is supported.
fn brute(doms: &[Vec<i64>]) -> Option<Vec<Vec<i64>>> {
    fn dfs(
        doms: &[Vec<i64>],
        i: usize,
        cur: &mut Vec<i64>,
        sup: &mut [Vec<bool>],
        missing: &mut usize,
    ) -> bool {
        if i == doms.len() {
            for (k, &v) in cur.iter().enumerate() {
                let p = doms[k].iter().position(|&w| w == v).unwrap();
                if !sup[k][p] {
                    sup[k][p] = true;
                    *missing -= 1;
                }
            }
            return *missing == 0;
        }
        for &v in &doms[i] {
            if cur.contains(&v) {
                continue;
            }
            cur.push(v);
            let done = dfs(doms, i + 1, cur, sup, missing);
            cur.pop();
            if done {
                return true;
            }
        }
        false
    }
    let mut sup: Vec<Vec<bool>> = doms.iter().map(|d| vec![false; d.len()]).collect();
    let mut missing: usize = doms.iter().map(Vec::len).sum();
    dfs(doms, 0, &mut Vec::new(), &mut sup, &mut missing);
    if doms.iter().any(Vec::is_empty) || sup.iter().any(|s| !s.iter().any(|&b| b)) {
        return None;
    }
    Some(
        doms.iter()
            .zip(&sup)
            .map(|(d, s)| {
                d.iter()
                    .zip(s)
                    .filter(|(_, &b)| b)
                    .map(|(&v, _)| v)
                    .collect()
            })
            .collect(),
    )
}

fn gac(id: u32, vars: Vec<VarId>) -> AllDifferent<TrailingStateManager> {
    AllDifferent::with_level(PropId(id), vars, AllDiffLevel::Domain)
}

/// Propagate once at `level` on fresh state; `None` on failure.
fn run(doms: &[Vec<i64>], level: AllDiffLevel) -> Option<Vec<Vec<i64>>> {
    let (mut st, ids) = store_of::<TrailingStateManager>(doms);
    let mut sm = TrailingStateManager::new();
    let mut c = AllDifferent::with_level(PropId(0), ids.clone(), level);
    match c.propagate(&mut sm, &mut st) {
        PropagResult::Failure => None,
        r => {
            let after = doms_of(&st, &ids);
            assert_eq!(r == PropagResult::Changed, after != doms, "{doms:?}");
            // Idempotent: a second call never prunes.
            assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::NoChange);
            Some(after)
        }
    }
}

fn is_subset(a: &[Vec<i64>], b: &[Vec<i64>]) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| x.iter().all(|v| y.contains(v)))
}

// ---- (a) differential vs brute force -------------------------------------

#[test]
fn test_gac_matches_brute_force_on_random_instances() {
    let mut r = Rng::new(2024);
    let (mut sat, mut pruned, mut failed) = (0, 0, 0);
    for case in 0..25_000 {
        let doms = random_doms(&mut r);
        let expected = brute(&doms);
        let got = run(&doms, AllDiffLevel::Domain);
        assert_eq!(got, expected, "case {case}: {doms:?}");
        // Value elimination is sound and weaker.
        let ve = run(&doms, AllDiffLevel::ValueElim);
        if let Some(g) = &got {
            let ve = ve.unwrap_or_else(|| panic!("case {case}: VE failed on {doms:?}"));
            assert!(is_subset(g, &ve), "case {case}: {doms:?}");
        }
        match &got {
            None => failed += 1,
            Some(g) if *g != doms => pruned += 1,
            Some(_) => sat += 1,
        }
    }
    // The generator exercises every outcome.
    assert!(
        sat > 1000 && pruned > 1000 && failed > 1000,
        "{sat} {pruned} {failed}"
    );
}

// ---- (b) Hall sets / pigeonhole -------------------------------------------

#[test]
fn test_gac_hall_interval_prunes() {
    // x, y ∈ {1,2}  ⇒  z ∈ {1,2,3} loses 1 and 2.
    let got = run(
        &[vec![1, 2], vec![1, 2], vec![1, 2, 3]],
        AllDiffLevel::Domain,
    );
    assert_eq!(got, Some(vec![vec![1, 2], vec![1, 2], vec![3]]));
    // Value elimination sees nothing (no fixed variable).
    let ve = run(
        &[vec![1, 2], vec![1, 2], vec![1, 2, 3]],
        AllDiffLevel::ValueElim,
    );
    assert_eq!(ve, Some(vec![vec![1, 2], vec![1, 2], vec![1, 2, 3]]));
}

#[test]
fn test_gac_hall_set_with_holes_prunes() {
    // Non-interval Hall set {-5, 7} for x, y; z, w share {-5, 0, 7, 9}.
    let d = vec![
        vec![-5, 7],
        vec![-5, 7],
        vec![-5, 0, 7, 9],
        vec![-5, 0, 7, 9],
    ];
    let got = run(&d, AllDiffLevel::Domain);
    assert_eq!(
        got,
        Some(vec![vec![-5, 7], vec![-5, 7], vec![0, 9], vec![0, 9]])
    );
}

#[test]
fn test_gac_pigeonhole_fails_at_root() {
    for n in 2..=12i64 {
        // n + 1 variables over n values (with a hole: the span check of
        // value elimination does not see it).
        let vals: Vec<i64> = (0..=n).filter(|&v| v != n / 2).collect();
        let doms = vec![vals; n as usize + 1];
        assert_eq!(run(&doms, AllDiffLevel::Domain), None, "n = {n}");
        assert!(run(&doms, AllDiffLevel::ValueElim).is_some(), "n = {n}");
    }
}

#[test]
fn test_gac_permutation_fixes_by_chain() {
    // x0 ∈ {0}, x1 ∈ {0,1}, x2 ∈ {0,1,2}, ...: the unique solution is xi = i.
    let doms: Vec<Vec<i64>> = (0..6).map(|i| (0..=i).collect()).collect();
    let got = run(&doms, AllDiffLevel::Domain);
    assert_eq!(got, Some((0..6).map(|i| vec![i]).collect()));
}

#[test]
fn test_gac_free_value_keeps_all_edges() {
    // 2 variables, 3 values: every value has a support.
    let d = vec![vec![1, 2, 3], vec![1, 2, 3]];
    assert_eq!(run(&d, AllDiffLevel::Domain), Some(d.clone()));
}

#[test]
fn test_gac_repeated_variable_fails() {
    let (mut st, ids) = store_of::<TrailingStateManager>(&[vec![1, 2, 3]]);
    let mut sm = TrailingStateManager::new();
    let mut c = gac(0, vec![ids[0], ids[0]]);
    assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::Failure);
}

#[test]
fn test_gac_empty_scope_and_singleton() {
    let (mut st, ids) = store_of::<TrailingStateManager>(&[vec![4, 9]]);
    let mut sm = TrailingStateManager::new();
    assert_eq!(
        gac(0, vec![]).propagate(&mut sm, &mut st),
        PropagResult::NoChange
    );
    assert_eq!(
        gac(1, ids.clone()).propagate(&mut sm, &mut st),
        PropagResult::NoChange
    );
}

#[test]
fn test_gac_flags_and_scope() {
    let ids = vec![VarId(3), VarId(1), VarId(7)];
    let c = gac(4, ids.clone());
    assert_eq!(Propagator::<TrailingStateManager>::scope(&c), &ids[..]);
    assert!(Propagator::<TrailingStateManager>::is_idempotent(&c));
    assert!(Propagator::<TrailingStateManager>::is_stateless(&c));
    assert_eq!(c.level(), AllDiffLevel::Domain);
    assert_eq!(
        Propagator::<TrailingStateManager>::name(&c),
        "AllDifferentGac"
    );
    let ve = AllDifferent::<TrailingStateManager>::new(PropId(5), ids);
    assert_eq!(ve.level(), AllDiffLevel::ValueElim);
    assert!(Propagator::<TrailingStateManager>::is_stateless(&ve));
    assert_eq!(
        Propagator::<TrailingStateManager>::name(&ve),
        "AllDifferent"
    );
}

// ---- (d) push/pop on one long-lived propagator ----------------------------

/// Random walk of domain changes, `push`/`pop` and propagations on one
/// propagator instance (reused buffers, index built at a deeper level
/// then widened after `pop`). Every propagation must match brute force on
/// the current domains, and `pop` must restore the domains exactly.
fn trail_walk<S: StateManager>(mk: fn() -> S, seeds: u64) -> usize {
    let mut checked = 0;
    for seed in 0..seeds {
        let mut r = Rng::new(seed ^ 0x5EED);
        let doms = loop {
            let d = random_doms(&mut r);
            if d.len() >= 2 && d.iter().all(|x| !x.is_empty()) {
                break d;
            }
        };
        let (mut st, ids) = store_of::<S>(&doms);
        let mut sm = mk();
        let mut c = AllDifferent::<S>::with_level(PropId(0), ids.clone(), AllDiffLevel::Domain);
        let mut saved: Vec<Vec<Vec<i64>>> = Vec::new();
        let all: Vec<i64> = doms.iter().flatten().copied().collect();
        for _ in 0..60 {
            let empty = ids.iter().any(|&x| st.get_int_var(x).domain().is_empty());
            match r.below(10) {
                0..=2 if !empty => {
                    let x = ids[r.below(ids.len())];
                    let v = all[r.below(all.len())];
                    let xv = st.get_int_var_mut(x);
                    let _ = match r.below(4) {
                        0 => xv.assign(v, &mut sm),
                        1 => xv.update_min(v, &mut sm),
                        2 => xv.update_max(v, &mut sm),
                        _ => xv.remove(v, &mut sm),
                    };
                }
                3 | 4 => {
                    saved.push(doms_of(&st, &ids));
                    sm.push();
                }
                5 | 6 if sm.level() > 0 => {
                    sm.pop();
                    assert_eq!(Some(doms_of(&st, &ids)), saved.pop(), "seed {seed}");
                }
                _ if !empty => {
                    let before = doms_of(&st, &ids);
                    let res = c.propagate(&mut sm, &mut st);
                    let got = (res != PropagResult::Failure).then(|| doms_of(&st, &ids));
                    assert_eq!(got, brute(&before), "seed {seed}: {before:?}");
                    checked += 1;
                }
                _ => {}
            }
        }
    }
    checked
}

#[test]
fn test_gac_trail_walk_trailing() {
    assert!(trail_walk(TrailingStateManager::new, 1500) > 5000);
}

#[test]
fn test_gac_trail_walk_copying() {
    assert!(trail_walk(CopyingStateManager::new, 1500) > 5000);
}

#[test]
fn test_gac_index_widens_after_pop() {
    // First call at level 1 with x shrunk to {1,2}; after pop x gets back
    // 3 and 4 (outside the index built at the first call).
    let (mut st, ids) = store_of::<TrailingStateManager>(&[vec![1, 2, 3, 4], vec![1, 2]]);
    let mut sm = TrailingStateManager::new();
    let mut c = gac(0, ids.clone());
    sm.push();
    let _ = st.get_int_var_mut(ids[0]).update_max(2, &mut sm);
    assert_ne!(c.propagate(&mut sm, &mut st), PropagResult::Failure);
    sm.pop();
    let _ = st.get_int_var_mut(ids[1]).assign(1, &mut sm);
    assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::Changed);
    assert_eq!(doms_of(&st, &ids), vec![vec![2, 3, 4], vec![1]]);
}

// ---- (c) full search equivalence ------------------------------------------

/// Random model: 3..=7 variables, 1..=3 `AllDifferent`s (random scopes) and
/// sometimes a `Sum`.
#[derive(Debug)]
struct SearchModel {
    doms: Vec<Vec<i64>>,
    alldiffs: Vec<Vec<usize>>,
    sum: Option<(Vec<usize>, i64)>,
}

fn random_model(seed: u64) -> SearchModel {
    let mut r = Rng::new(seed);
    let n = 3 + r.below(5);
    let doms: Vec<Vec<i64>> = (0..n)
        .map(|_| loop {
            let d: Vec<i64> = (-2..=4).filter(|_| r.chance(60)).collect();
            if !d.is_empty() {
                break d;
            }
        })
        .collect();
    let scope = |r: &mut Rng| {
        let mut all: Vec<usize> = (0..n).collect();
        let k = 2 + r.below(n - 1);
        for i in 0..k {
            let j = i + r.below(n - i);
            all.swap(i, j);
        }
        all.truncate(k);
        all
    };
    let alldiffs = (0..1 + r.below(3)).map(|_| scope(&mut r)).collect();
    let sum = r.chance(40).then(|| {
        let s = scope(&mut r);
        (s, r.range(-2, 8))
    });
    SearchModel {
        doms,
        alldiffs,
        sum,
    }
}

/// `(nodes, sorted solutions)` of a full enumeration. `algo`: 0..=3 = AC-3,
/// AC-2001, AC-4, AC-6; anything else = the solver's default fix-point
/// (`QueueFixPoint`).
fn enumerate<S: StateManager + Default + 'static>(
    m: &SearchModel,
    level: AllDiffLevel,
    algo: usize,
) -> (u64, Vec<Vec<i64>>) {
    let mut s = Solver::<S>::new();
    let ids: Vec<VarId> = m
        .doms
        .iter()
        .map(|d| s.add_int_var(Domain::from_values(d)))
        .collect();
    match algo {
        0 => s.add_property(PropFifo::new()),
        1 => s.add_property(VarFifoStamped::new()),
        2 => s.add_property(PropCounterLifo::new()),
        3 => s.add_property(PropCyclicSweep::new()),
        _ => {}
    }
    let pick = |sc: &[usize]| sc.iter().map(|&i| ids[i]).collect::<Vec<_>>();
    for (k, sc) in m.alldiffs.iter().enumerate() {
        s.add_constraint(AllDifferent::<S>::with_level(
            PropId(k as u32),
            pick(sc),
            level,
        ));
    }
    if let Some((sc, t)) = &m.sum {
        s.add_constraint(Sum::<S>::new(PropId(99), pick(sc), *t));
    }
    let mut sols = Vec::new();
    let res = s.solve_all(|a: &Assignment| {
        sols.push(ids.iter().map(|x| a[x]).collect::<Vec<i64>>());
    });
    sols.sort();
    (res.stats.nodes, sols)
}

fn search_equivalence<S: StateManager + Default + 'static>(seeds: std::ops::Range<u64>) {
    let (mut fewer, mut with_sols) = (0, 0);
    let cases = seeds.end - seeds.start;
    for seed in seeds {
        let m = random_model(seed);
        let (ve_nodes, ve_sols) = enumerate::<S>(&m, AllDiffLevel::ValueElim, 4);
        let reference = enumerate::<S>(&m, AllDiffLevel::Domain, 4);
        assert_eq!(reference.1, ve_sols, "seed {seed}: {m:?}");
        assert!(reference.0 <= ve_nodes, "seed {seed}: {m:?}");
        for algo in 0..4 {
            assert_eq!(
                enumerate::<S>(&m, AllDiffLevel::Domain, algo),
                reference,
                "seed {seed}, algo #{algo}: {m:?}"
            );
        }
        fewer += usize::from(reference.0 < ve_nodes);
        with_sols += usize::from(!ve_sols.is_empty());
    }
    // Sanity: GAC strictly shrinks a sizeable share of the trees.
    let share = cases as usize / 20;
    assert!(fewer > share && with_sols > share, "{fewer} {with_sols}");
}

#[test]
fn test_gac_search_equivalence_trailing() {
    search_equivalence::<TrailingStateManager>(0..400);
}

#[test]
fn test_gac_search_equivalence_copying() {
    search_equivalence::<CopyingStateManager>(1000..1200);
}

// ---- Measurements (release, `--ignored --nocapture`) ---------------------

fn queens(n: usize, level: AllDiffLevel) -> (u64, u64, f64) {
    use crate::WeightedSum;
    let mut s = Solver::<TrailingStateManager>::new();
    let ni = n as i64;
    let q: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_range(0, ni - 1)))
        .collect();
    let d1: Vec<VarId> = (0..n)
        .map(|i| s.add_int_var(Domain::from_range(i as i64, ni - 1 + i as i64)))
        .collect();
    let d2: Vec<VarId> = (0..n)
        .map(|i| s.add_int_var(Domain::from_range(-(i as i64), ni - 1 - i as i64)))
        .collect();
    s.add_property(VarFifoStamped::new());
    s.add_constraint(AllDifferent::with_level(PropId(0), q.clone(), level));
    s.add_constraint(AllDifferent::with_level(PropId(1), d1.clone(), level));
    s.add_constraint(AllDifferent::with_level(PropId(2), d2.clone(), level));
    for i in 0..n {
        let off = i as i64;
        let id = 3 + 2 * i as u32;
        s.add_constraint(WeightedSum::new(
            PropId(id),
            vec![q[i], d1[i]],
            vec![1, -1],
            -off,
        ));
        s.add_constraint(WeightedSum::new(
            PropId(id + 1),
            vec![q[i], d2[i]],
            vec![1, -1],
            off,
        ));
    }
    let t = std::time::Instant::now();
    let mut count = 0u64;
    let res = s.solve_all(|_| count += 1);
    (count, res.stats.nodes, t.elapsed().as_secs_f64())
}

fn pigeonhole(n: usize, level: AllDiffLevel) -> (u64, f64) {
    // Value elimination's span check sees the pigeonhole on the bounds, so
    // the Hall set is hidden behind a hole: n + 1 variables over n values
    // spread on [0, n] minus one.
    let mut s = Solver::<TrailingStateManager>::new();
    let vals: Vec<i64> = (0..=n as i64).filter(|&v| v != 1).collect();
    let xs: Vec<VarId> = (0..=n)
        .map(|_| s.add_int_var(Domain::from_values(&vals)))
        .collect();
    s.add_property(VarFifoStamped::new());
    s.add_constraint(AllDifferent::with_level(PropId(0), xs, level));
    let t = std::time::Instant::now();
    let res = s.solve_all(|_| {});
    assert_eq!(res.stats.solutions_found, 0);
    (res.stats.nodes, t.elapsed().as_secs_f64())
}

#[test]
#[ignore = "measurement; run in release with --ignored --nocapture"]
fn measure_gac_vs_value_elim() {
    for level in [AllDiffLevel::ValueElim, AllDiffLevel::Domain] {
        let (sols, nodes, secs) = queens(12, level);
        println!("queens(12) {level:?}: {sols} solutions, {nodes} nodes, {secs:.3} s");
    }
    for n in [8, 10] {
        for level in [AllDiffLevel::ValueElim, AllDiffLevel::Domain] {
            let (nodes, secs) = pigeonhole(n, level);
            println!(
                "pigeonhole {}->{n} {level:?}: {nodes} nodes, {secs:.3} s",
                n + 1
            );
        }
    }
}

// ---- (d) wide domains -------------------------------------------------------

/// Random instance with a few wide domains (interval or with holes) next to
/// narrow ones, sometimes shifted far apart: many more values than variables,
/// so the pruning pass probes the values that reach no free value.
fn random_wide_doms(r: &mut Rng) -> Vec<Vec<i64>> {
    let n = 2 + r.below(4);
    let mut doms = Vec::new();
    for i in 0..n {
        let shift = if r.chance(15) { 1i64 << 40 } else { 0 };
        let d: Vec<i64> = if i < 2 && r.chance(70) {
            let lo = r.range(-10, 10);
            let hi = lo + r.range(15, 40);
            let holes = r.chance(50);
            (lo..=hi).filter(|_| !holes || r.chance(70)).collect()
        } else {
            (0..6).filter(|_| r.chance(40)).collect()
        };
        doms.push(d.into_iter().map(|v| v + shift).collect());
    }
    doms
}

#[test]
fn test_gac_matches_brute_force_on_wide_instances() {
    let mut r = Rng::new(77);
    let (mut sat, mut pruned, mut failed) = (0, 0, 0);
    for case in 0..4_000 {
        let doms = random_wide_doms(&mut r);
        let got = run(&doms, AllDiffLevel::Domain);
        assert_eq!(got, brute(&doms), "case {case}: {doms:?}");
        match &got {
            None => failed += 1,
            Some(g) if *g != doms => pruned += 1,
            Some(_) => sat += 1,
        }
    }
    assert!(
        sat > 100 && pruned > 100 && failed > 100,
        "{sat} {pruned} {failed}"
    );
}

#[test]
fn test_gac_value_union_of_far_and_chained_domains() {
    // Overlapping chain [0,9] [5,14] [12,20], a holey domain, and two
    // domains far away (one at the top of the i64 range).
    let doms = vec![
        (0..=9).collect::<Vec<i64>>(),
        (5..=14).collect(),
        (12..=20).collect(),
        vec![-3, 0, 64, 127, 128],
        vec![1 << 40, (1 << 40) + 2],
        vec![i64::MAX - 1, i64::MAX],
    ];
    let mut expected: Vec<i64> = doms.iter().flatten().copied().collect();
    expected.sort_unstable();
    expected.dedup();
    let (mut st, ids) = store_of::<TrailingStateManager>(&doms);
    let mut sm = TrailingStateManager::new();
    let mut g = crate::regin::Regin::new(&ids);
    assert_eq!(g.propagate(&mut sm, &mut st, &ids), PropagResult::NoChange);
    assert_eq!(g.indexed_values(), expected.len());
}

/// `n` variables over `[0, width)`, plus optionally the Hall set
/// `{0,1}, {0,1}, {0,1,2}` that forces 0, 1, 2 out of the wide domains.
fn wide_case(n: usize, width: i64, hall: bool) {
    let mut st = VariableStore::<TrailingStateManager>::new();
    let mut ids: Vec<VarId> = (0..n)
        .map(|_| st.add_int_var(Domain::from_range(0, width - 1)))
        .collect();
    if hall {
        for d in [vec![0, 1], vec![0, 1], vec![0, 1, 2]] {
            ids.push(st.add_int_var(Domain::from_values(&d)));
        }
    }
    let mut sm = TrailingStateManager::new();
    let mut g = crate::regin::Regin::new(&ids);
    let t = std::time::Instant::now();
    let r = g.propagate(&mut sm, &mut st, &ids);
    let first = t.elapsed();
    if hall {
        assert_eq!(r, PropagResult::Changed);
        for &x in &ids[..n] {
            let d = st.get_int_var(x).domain();
            assert_eq!(
                (d.min(), d.max(), d.size()),
                (3, width - 1, width as usize - 3)
            );
        }
        assert_eq!(st.get_int_var(ids[n + 2]).domain().value(), 2);
    } else {
        assert_eq!(r, PropagResult::NoChange);
    }
    assert_eq!(g.propagate(&mut sm, &mut st, &ids), PropagResult::NoChange);
    // Memory is O(#distinct values + n), not O(Σ|D|) = n·width.
    let v = g.indexed_values();
    let m = ids.len();
    assert_eq!(v, width as usize);
    assert!(
        g.max_buffer_capacity() <= 4 * (v + m) + 64,
        "{} > 4·({v} + {m})",
        g.max_buffer_capacity()
    );
    assert!(
        g.scratch_peak_bytes() <= 24 * (v + m) + 4096,
        "{} bytes of scratch",
        g.scratch_peak_bytes()
    );
    // Generous (debug build); building the union by sorting the Σ|D|
    // multiset costs ~5 s in release at 32×4e6.
    assert!(first.as_secs_f64() < 30.0, "first call took {first:?}");
}

#[test]
fn test_gac_wide_domains_first_call_is_compact() {
    wide_case(16, 1_000_000, false);
}

#[test]
fn test_gac_wide_domains_hall_set_prunes() {
    wide_case(16, 1_000_000, true);
}

// ---- (e) sparse (Discrete) domains -------------------------------------------

/// [`run`] with every domain built in `storage` (`None` if a domain cannot
/// be built in it, e.g. a Bitset over too wide a span).
fn run_with(doms: &[Vec<i64>], storage: DomainStorage) -> Option<Option<Vec<Vec<i64>>>> {
    let mut st = VariableStore::<TrailingStateManager>::new();
    let mut ids = Vec::new();
    for d in doms {
        ids.push(st.add_int_var(Domain::try_from_values_with_storage(d, storage)?));
    }
    let mut sm = TrailingStateManager::new();
    let mut c = gac(0, ids.clone());
    Some(match c.propagate(&mut sm, &mut st) {
        PropagResult::Failure => None,
        _ => {
            assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::NoChange);
            Some(doms_of(&st, &ids))
        }
    })
}

#[test]
fn regin_merges_wide_discrete_hulls_without_materializing_the_span() {
    let values = [
        vec![i64::MIN, i64::MAX],
        vec![i64::MIN, i64::MAX],
        vec![i64::MIN, 7, i64::MAX],
    ];
    for storage in [DomainStorage::Discrete, DomainStorage::Auto] {
        let mut store = VariableStore::new();
        let mut sm = TrailingStateManager::new();
        let ids: Vec<_> = values
            .iter()
            .map(|v| store.add_int_var(Domain::try_from_values_with_storage(v, storage).unwrap()))
            .collect();
        let mut g = crate::regin::Regin::new(&ids);
        assert_eq!(
            g.propagate(&mut sm, &mut store, &ids),
            PropagResult::Changed
        );
        assert_eq!(doms_of(&store, &ids)[2], vec![7]);
        // Three distinct values indexed, scratch independent of the 2^64 span.
        assert_eq!(g.indexed_values(), 3);
        assert!(g.scratch_peak_bytes() < 4096, "{}", g.scratch_peak_bytes());
        let mut c = gac(1, ids.clone());
        assert_eq!(c.propagate(&mut sm, &mut store), PropagResult::NoChange);
    }
}

#[test]
fn test_gac_sparse_cluster_inside_bitmap_width_uses_the_merge() {
    // One cluster of span 2^24 (fits MAX_DOMAIN_WIDTH) but only 7 edges:
    // a bitmap would need 2^18 words, the merge needs a few bytes.
    let hi = (1i64 << 24) - 1;
    let doms = vec![vec![0, hi], vec![0, hi], vec![0, 5, hi]];
    let (mut st, ids) = store_of::<TrailingStateManager>(&doms);
    let mut sm = TrailingStateManager::new();
    let mut g = crate::regin::Regin::new(&ids);
    assert_eq!(g.propagate(&mut sm, &mut st, &ids), PropagResult::Changed);
    assert_eq!(doms_of(&st, &ids)[2], vec![5]);
    assert!(g.scratch_peak_bytes() < 4096, "{}", g.scratch_peak_bytes());
}

/// Bitset vs Discrete on the same values, and Discrete after an injective
/// monotone relabelling `v -> v·K - 3` that spreads the values over ~2^62
/// (all-different only cares about value identity): same pruning, same
/// failure, and the same answer as brute force.
#[test]
fn test_gac_is_storage_and_relabelling_invariant() {
    const K: i64 = 1_000_000_007_000;
    let mut r = Rng::new(4242);
    let mut checked = 0;
    for case in 0..2_000 {
        let doms = if case % 2 == 0 {
            random_doms(&mut r)
        } else {
            random_wide_doms(&mut r)
        };
        let expected = brute(&doms);
        for storage in [DomainStorage::Bitset, DomainStorage::Discrete] {
            if let Some(got) = run_with(&doms, storage) {
                assert_eq!(got, expected, "case {case} {storage:?}: {doms:?}");
            }
        }
        let relabel = |v: i64| v.checked_mul(K).and_then(|x| x.checked_sub(3));
        let Some(spread) = doms
            .iter()
            .map(|d| d.iter().map(|&v| relabel(v)).collect::<Option<Vec<i64>>>())
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let want = expected.map(|e| {
            e.iter()
                .map(|d| d.iter().map(|&v| relabel(v).unwrap()).collect())
                .collect::<Vec<Vec<i64>>>()
        });
        assert_eq!(
            run_with(&spread, DomainStorage::Discrete).unwrap(),
            want,
            "case {case}: {spread:?}"
        );
        checked += 1;
    }
    assert!(checked > 1_200, "{checked}");
}
