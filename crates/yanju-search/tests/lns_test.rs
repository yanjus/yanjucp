// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LNS strategy behaviour: custom neighbourhoods, decision variables, size
//! adaptation, early stop on an exhausted full neighbourhood, and improvement
//! on a Golomb ruler from a poor first solution.

use std::sync::{Arc, Mutex};

use yanju_core::{
    domain::Domain,
    solver::{SolveConfig, SolveStatus, Solver},
    state::{StateManager, TrailingStateManager},
    variables::{PropId, VarId},
};
use yanju_propagators::{AllDifferent, WeightedSum};
use yanju_search::{LnsContext, LnsNeighbourhood, LnsStrategy, Neighbourhood, SplitMix64};

type Sv = Solver<TrailingStateManager>;

/// Golomb ruler with `marks` marks (`m_0 = 0`, differences `d_ij = m_j - m_i`
/// all different), minimise the last mark. Marks are vars `0..marks`.
fn golomb(marks: usize, max_len: i64) -> (Sv, VarId, Vec<VarId>) {
    let mut s = Sv::new();
    let mut pid = 0u32;
    let mut next = || {
        pid += 1;
        PropId(pid - 1)
    };
    let m: Vec<VarId> = (0..marks)
        .map(|i| {
            if i == 0 {
                s.add_int_var(Domain::from_range(0, 0))
            } else {
                s.add_int_var(Domain::from_range(1, max_len))
            }
        })
        .collect();
    let mut diffs = Vec::new();
    for i in 0..marks {
        for j in (i + 1)..marks {
            let d = s.add_int_var(Domain::from_range(1, max_len));
            s.add_constraint(WeightedSum::new(
                next(),
                vec![m[j], m[i], d],
                vec![1, -1, -1],
                0,
            ));
            diffs.push(d);
        }
    }
    s.add_constraint(AllDifferent::new(next(), diffs));
    let obj = m[marks - 1];
    (s, obj, m)
}

fn with_budget(s: &mut Sv, nodes: u64) {
    s.set_config(SolveConfig {
        node_limit: Some(nodes),
        ..SolveConfig::default()
    });
}

/// Records what it is shown; releases `release(ctx)`.
struct Probe {
    seen: Mutex<Vec<(Vec<VarId>, f64, usize)>>,
    release_all: bool,
}

impl Neighbourhood for Probe {
    fn name(&self) -> &str {
        "probe"
    }
    fn relax(&self, ctx: &LnsContext<'_>, _rng: &mut SplitMix64, out: &mut Vec<VarId>) {
        self.seen
            .lock()
            .unwrap()
            .push((ctx.vars.to_vec(), ctx.fraction, ctx.relax));
        if self.release_all {
            out.extend_from_slice(ctx.vars);
        }
    }
}

fn probe(release_all: bool) -> Arc<Probe> {
    Arc::new(Probe {
        seen: Mutex::new(Vec::new()),
        release_all,
    })
}

#[test]
fn test_lns_reaches_golomb_optimum_from_a_poor_first_solution() {
    // Input order finds a poor first ruler, which a non-adaptive LNS
    // releasing a random 30 % of all variables does not improve; the
    // adaptive scheme must reach the optimum.
    for seed in 1..=3 {
        let (mut s, obj, _) = golomb(6, 30);
        with_budget(&mut s, 30_000);
        let mut lns = LnsStrategy::new(0.3, u64::MAX);
        lns.repair_node_limit = Some(200);
        lns.seed = seed;
        let res = lns.solve(&mut s, obj);
        assert_eq!(res.status, SolveStatus::Sat);
        assert_eq!(res.objective_value, Some(17), "seed {seed}: optimum is 17");
        assert!(res.stats.nodes <= 30_000);
        assert_eq!(s.state_manager().level(), 0);
    }
}

#[test]
fn test_custom_neighbourhood_sees_decision_vars_without_objective_or_duplicates() {
    let (mut s, obj, marks) = golomb(5, 20);
    with_budget(&mut s, 5_000);
    let p = probe(false);
    let mut lns = LnsStrategy::new(0.5, 3);
    lns.neighbourhoods = vec![LnsNeighbourhood::Custom(p.clone())];
    let mut dec = marks.clone();
    dec.push(marks[1]); // duplicate
    dec.push(VarId(10_000)); // unknown
    lns.decision_vars = Some(dec);
    lns.solve(&mut s, obj);
    let seen = p.seen.lock().unwrap();
    assert_eq!(seen.len(), 3, "one call per iteration");
    let expected: Vec<VarId> = marks.iter().copied().filter(|&v| v != obj).collect();
    for (vars, _, relax) in seen.iter() {
        assert_eq!(vars, &expected);
        assert!((1..=vars.len()).contains(relax));
    }
}

#[test]
fn test_default_candidates_exclude_objective_and_root_constants() {
    let (mut s, obj, marks) = golomb(5, 20);
    with_budget(&mut s, 5_000);
    let p = probe(false);
    let mut lns = LnsStrategy::new(0.5, 1);
    lns.neighbourhoods = vec![LnsNeighbourhood::Custom(p.clone())];
    lns.solve(&mut s, obj);
    let seen = p.seen.lock().unwrap();
    let vars = &seen[0].0;
    assert!(!vars.contains(&obj));
    assert!(!vars.contains(&marks[0]), "m_0 is fixed at the root");
    assert_eq!(vars.len(), 5 + 10 - 2, "marks + differences - obj - m_0");
}

#[test]
fn test_adaptive_fraction_grows_on_exhausted_repairs_and_static_one_does_not() {
    // Releasing nothing: every repair is exhausted at once (Unsat).
    let (mut s, obj, _) = golomb(5, 20);
    with_budget(&mut s, 50_000);
    let p = probe(false);
    let mut lns = LnsStrategy::new(0.2, 12);
    lns.neighbourhoods = vec![LnsNeighbourhood::Custom(p.clone())];
    lns.solve(&mut s, obj);
    let fr: Vec<f64> = p.seen.lock().unwrap().iter().map(|x| x.1).collect();
    assert_eq!(fr.len(), 12);
    for w in fr.windows(2) {
        let want = (w[0] * LnsStrategy::GROW).min(1.0);
        assert!((w[1] - want).abs() < 1e-12, "{fr:?}");
    }
    assert_eq!(*fr.last().unwrap(), 1.0, "capped at 1");

    let (mut s, obj, _) = golomb(5, 20);
    with_budget(&mut s, 50_000);
    let p = probe(false);
    let mut lns = LnsStrategy::new(0.2, 5);
    lns.adaptive = false;
    lns.neighbourhoods = vec![LnsNeighbourhood::Custom(p.clone())];
    lns.solve(&mut s, obj);
    assert!(p.seen.lock().unwrap().iter().all(|x| x.1 == 0.2));
}

#[test]
fn test_exhausted_full_neighbourhood_stops_early_with_the_optimum() {
    // Everything released: the first repair finds the optimum, the second
    // proves nothing better exists, so LNS stops long before 1000 iterations.
    let (mut s, obj, _) = golomb(5, 20);
    with_budget(&mut s, 1_000_000);
    let p = probe(true);
    let mut lns = LnsStrategy::new(0.5, 1_000);
    lns.neighbourhoods = vec![LnsNeighbourhood::Custom(p.clone())];
    let res = lns.solve(&mut s, obj);
    assert_eq!(res.objective_value, Some(11), "5-mark optimum");
    assert!(p.seen.lock().unwrap().len() <= 2);
}

#[test]
fn test_lns_with_every_builtin_neighbourhood_alone_is_valid_and_deterministic() {
    for h in LnsNeighbourhood::defaults() {
        let run = |seed| {
            let (mut s, obj, marks) = golomb(6, 30);
            with_budget(&mut s, 3_000);
            let mut lns = LnsStrategy::new(0.3, u64::MAX);
            lns.neighbourhoods = vec![h.clone()];
            lns.repair_node_limit = Some(100);
            lns.seed = seed;
            let res = lns.solve(&mut s, obj);
            let sol = res.solution.clone().unwrap();
            // A valid ruler: strictly increasing marks, distinct differences.
            let m: Vec<i64> = marks.iter().map(|v| sol[v]).collect();
            let mut d: Vec<i64> = (0..6)
                .flat_map(|i| ((i + 1)..6).map(move |j| (i, j)))
                .map(|(i, j)| m[j] - m[i])
                .collect();
            assert!(d.iter().all(|&x| x > 0), "{h:?}: {m:?}");
            d.sort_unstable();
            d.dedup();
            assert_eq!(d.len(), 15, "{h:?}: {m:?}");
            assert_eq!(res.objective_value, Some(m[5]));
            (res.objective_value, res.stats.nodes)
        };
        assert_eq!(run(5), run(5), "{h:?}");
    }
}

#[test]
fn test_proof_is_reported_only_when_exhaustive() {
    let (mut s, obj, _) = golomb(5, 20);
    with_budget(&mut s, 1_000_000);
    let p = probe(true);
    let mut lns = LnsStrategy::new(0.5, 1_000);
    lns.neighbourhoods = vec![LnsNeighbourhood::Custom(p)];
    let (res, proven) = lns.solve_with_proof(&mut s, obj);
    assert_eq!(res.objective_value, Some(11));
    assert!(proven);
    // Same, but every repair is cut by a small node limit: no proof.
    let (mut s, obj, _) = golomb(6, 30);
    with_budget(&mut s, 20_000);
    let mut lns = LnsStrategy::new(0.3, 50);
    lns.repair_node_limit = Some(5);
    let (_, proven) = lns.solve_with_proof(&mut s, obj);
    assert!(!proven);
}

/// Sets the solver's cancel flag from inside the neighbourhood.
struct Canceller {
    flag: Arc<std::sync::atomic::AtomicBool>,
    calls: Mutex<u64>,
}

impl Neighbourhood for Canceller {
    fn name(&self) -> &str {
        "canceller"
    }
    fn relax(&self, ctx: &LnsContext<'_>, rng: &mut SplitMix64, out: &mut Vec<VarId>) {
        let mut c = self.calls.lock().unwrap();
        *c += 1;
        if *c == 3 {
            self.flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        out.push(ctx.vars[rng.below(ctx.vars.len() as u64) as usize]);
    }
}

#[test]
fn test_cancel_flag_stops_lns() {
    let (mut s, obj, _) = golomb(6, 30);
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    s.set_cancel_flag(Arc::clone(&flag));
    let c = Arc::new(Canceller {
        flag,
        calls: Mutex::new(0),
    });
    let mut lns = LnsStrategy::new(0.3, u64::MAX); // no limit at all
    lns.repair_node_limit = Some(100);
    lns.neighbourhoods = vec![LnsNeighbourhood::Custom(c.clone())];
    let res = lns.solve(&mut s, obj);
    assert_eq!(res.status, SolveStatus::Sat);
    assert!(
        *c.calls.lock().unwrap() <= 3,
        "stops right after the cancel"
    );
}

#[test]
fn test_zero_repair_limit_and_empty_candidates_make_progress() {
    // Repair limit 0 is raised to MIN_REPAIR_NODES: no zero-node spinning.
    let (mut s, obj, _) = golomb(5, 20);
    with_budget(&mut s, 50_000);
    let mut lns = LnsStrategy::new(0.3, 2_000_000);
    lns.repair_node_limit = Some(0);
    let res = lns.solve(&mut s, obj);
    assert!(res.stats.nodes >= 1_000, "{} nodes", res.stats.nodes);
    // No candidates: one full search with the remaining budget, then stop.
    let (mut s, obj, _) = golomb(5, 20);
    with_budget(&mut s, 50_000);
    let mut lns = LnsStrategy::new(0.3, 500);
    lns.repair_node_limit = Some(200);
    lns.decision_vars = Some(vec![]);
    let (res, proven) = lns.solve_with_proof(&mut s, obj);
    assert_eq!(res.objective_value, Some(11));
    assert!(proven);
}
