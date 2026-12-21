// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Tests for `Circuit`: differential checks against a brute enumeration of
//! Hamiltonian circuits and against a weaker reference propagator
//! (`OldCircuit`, subtour elimination on fixed chains only), root soundness and
//! idempotence, targeted cases for each filtering rule, and full-search
//! equivalence on every consistency algorithm and both state managers.

use crate::test_util::{doms_of, store_of, Rng};
use crate::{
    AllDiffLevel, Circuit, PropCounterLifo, PropCyclicSweep, PropFifo, Sum, VarFifoStamped,
};
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::Solver,
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::{Assignment, PropId, VarId, Variable, VariableStore},
    Propagator,
};

type SM = TrailingStateManager;

/// A weaker reference circuit propagator: subtour elimination on fixed
/// chains only, O(n²) per pass. `Circuit` must prune at least as much.
/// Reference for the differential tests.
struct OldCircuit<S: StateManager> {
    id: PropId,
    successors: Vec<VarId>,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Propagator<S> for OldCircuit<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let n = self.successors.len();
        if n == 0 {
            return PropagResult::NoChange;
        }
        let Ok(last) = i64::try_from(n - 1) else {
            return PropagResult::Failure;
        };
        let mut res = PropagResult::NoChange;
        let absorb = |res: &mut PropagResult, r: PropagResult| {
            *res = res.combine(r);
            r != PropagResult::Failure
        };
        loop {
            let mut changed = false;
            for (i, &x) in self.successors.iter().enumerate() {
                let xv = store.get_int_var_mut(x);
                let mut ops = [
                    xv.update_min(0, sm),
                    xv.update_max(last, sm),
                    PropagResult::NoChange,
                ];
                if n > 1 {
                    ops[2] = xv.remove(i as i64, sm);
                }
                for r in ops {
                    if !absorb(&mut res, r) {
                        return PropagResult::Failure;
                    }
                    changed |= r == PropagResult::Changed;
                }
            }
            for i in 0..n {
                let xi = store.get_int_var(self.successors[i]);
                if !xi.is_fixed() {
                    continue;
                }
                let val = xi.min();
                for (j, &y) in self.successors.iter().enumerate() {
                    if j != i {
                        let r = store.get_int_var_mut(y).remove(val, sm);
                        if !absorb(&mut res, r) {
                            return PropagResult::Failure;
                        }
                        changed |= r == PropagResult::Changed;
                    }
                }
            }
            for start in 0..n {
                let mut cur = start;
                let mut len = 0usize;
                loop {
                    let xv = store.get_int_var(self.successors[cur]);
                    if !xv.is_fixed() || len > n {
                        break;
                    }
                    cur = xv.min() as usize;
                    len += 1;
                    if cur == start {
                        break;
                    }
                }
                if cur == start && len > 0 {
                    if len < n {
                        return PropagResult::Failure;
                    }
                } else if len > n {
                    return PropagResult::Failure;
                } else if len + 1 < n {
                    let r = store
                        .get_int_var_mut(self.successors[cur])
                        .remove(start as i64, sm);
                    if !absorb(&mut res, r) {
                        return PropagResult::Failure;
                    }
                    changed |= r == PropagResult::Changed;
                }
            }
            if !changed {
                return res;
            }
        }
    }
    fn name(&self) -> &'static str {
        "OldCircuit"
    }
    fn scope(&self) -> &[VarId] {
        &self.successors
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn is_idempotent(&self) -> bool {
        true
    }
}

/// Random instance: 1..=7 successor variables with domains over `-1..=n`
/// (out-of-range values and self-loops included), some pre-fixed, and
/// sometimes a side constraint `Σ succ[i] over a subset == t`.
struct Inst {
    doms: Vec<Vec<i64>>,
    sum: Option<(Vec<usize>, i64)>,
}

fn random_inst(r: &mut Rng) -> Inst {
    let n = 1 + r.below(7);
    let density = 35 + r.below(60) as u64;
    let doms = (0..n)
        .map(|_| {
            if r.chance(12) {
                return vec![r.below(n + 2) as i64 - 1];
            }
            let mut d: Vec<i64> = (-1..=n as i64).filter(|_| r.chance(density)).collect();
            if d.is_empty() {
                d.push(r.below(n) as i64);
            }
            d
        })
        .collect();
    let sum = r.chance(25).then(|| {
        let sc: Vec<usize> = (0..n).filter(|_| r.chance(50)).collect();
        let t = (r.below(sc.len() * n + 1)) as i64;
        (sc, t)
    });
    Inst { doms, sum }
}

/// Every Hamiltonian circuit within the domains (and the side constraint),
/// by enumerating all permutations of `0..n`; sorted.
fn brute(inst: &Inst) -> Vec<Vec<i64>> {
    fn rec(inst: &Inst, perm: &mut Vec<i64>, used: &mut Vec<bool>, out: &mut Vec<Vec<i64>>) {
        let n = inst.doms.len();
        let i = perm.len();
        if i == n {
            // Single cycle through all n nodes?
            let (mut cur, mut len) = (0usize, 0usize);
            loop {
                cur = perm[cur] as usize;
                len += 1;
                if cur == 0 {
                    break;
                }
            }
            let sum_ok = inst
                .sum
                .as_ref()
                .is_none_or(|(sc, t)| sc.iter().map(|&j| perm[j]).sum::<i64>() == *t);
            if len == n && sum_ok {
                out.push(perm.clone());
            }
            return;
        }
        for v in 0..n {
            if !used[v] && inst.doms[i].contains(&(v as i64)) {
                used[v] = true;
                perm.push(v as i64);
                rec(inst, perm, used, out);
                perm.pop();
                used[v] = false;
            }
        }
    }
    let mut out = Vec::new();
    rec(
        inst,
        &mut Vec::new(),
        &mut vec![false; inst.doms.len()],
        &mut out,
    );
    out.sort();
    out
}

#[derive(Clone, Copy)]
enum Which {
    Old,
    New(AllDiffLevel),
}

fn circuit<S: StateManager + 'static>(
    w: Which,
    id: PropId,
    xs: Vec<VarId>,
) -> Box<dyn Propagator<S>> {
    match w {
        Which::Old => Box::new(OldCircuit {
            id,
            successors: xs,
            _marker: std::marker::PhantomData,
        }),
        Which::New(level) => Box::new(Circuit::with_level(id, xs, level)),
    }
}

/// Full enumeration: `(nodes, sorted solutions)`.
fn enumerate<S: StateManager + Default + 'static>(
    inst: &Inst,
    w: Which,
    algo: usize,
) -> (u64, Vec<Vec<i64>>) {
    let mut s = Solver::<S>::new();
    match algo {
        0 => s.add_property(PropFifo::new()),
        1 => s.add_property(VarFifoStamped::new()),
        2 => s.add_property(PropCounterLifo::new()),
        3 => s.add_property(PropCyclicSweep::new()),
        _ => {}
    }
    let ids: Vec<VarId> = inst
        .doms
        .iter()
        .map(|d| s.add_int_var(Domain::from_values(d)))
        .collect();
    struct Boxed<S: StateManager>(Box<dyn Propagator<S>>);
    impl<S: StateManager> Propagator<S> for Boxed<S> {
        fn propagate(&mut self, sm: &mut S, st: &mut VariableStore<S>) -> PropagResult {
            self.0.propagate(sm, st)
        }
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn id(&self) -> PropId {
            self.0.id()
        }
        fn scope(&self) -> &[VarId] {
            self.0.scope()
        }
        fn is_idempotent(&self) -> bool {
            self.0.is_idempotent()
        }
        fn is_stateless(&self) -> bool {
            self.0.is_stateless()
        }
    }
    s.add_constraint(Boxed(circuit::<S>(w, PropId(0), ids.clone())));
    if let Some((sc, t)) = &inst.sum {
        let xs = sc.iter().map(|&i| ids[i]).collect();
        s.add_constraint(Sum::<S>::new(PropId(1), xs, *t));
    }
    let mut sols = Vec::new();
    let res = s.solve_all(|a: &Assignment| {
        sols.push(ids.iter().map(|x| a[x]).collect::<Vec<i64>>());
    });
    sols.sort();
    (res.stats.nodes, sols)
}

/// Fresh state manager and store over `doms` (see [`store_of`]).
fn fresh(doms: &[Vec<i64>]) -> (SM, VariableStore<SM>, Vec<VarId>) {
    let (st, ids) = store_of(doms);
    (SM::new(), st, ids)
}

/// Root propagation on random instances: a failure only when there is no
/// circuit, every circuit survives, a second call is `NoChange`, and
/// `Circuit` prunes at least what the reference `OldCircuit` prunes.
#[test]
fn test_circuit_root_sound_idempotent_and_stronger_than_old() {
    let mut r = Rng::new(0xC1C);
    let (mut failed_new, mut failed_old, mut pruned_more) = (0, 0, 0);
    for _ in 0..20_000 {
        let mut inst = random_inst(&mut r);
        inst.sum = None;
        let sols = brute(&inst);
        let (mut sm, mut st, ids) = fresh(&inst.doms);
        let mut old = OldCircuit::<SM> {
            id: PropId(0),
            successors: ids.clone(),
            _marker: std::marker::PhantomData,
        };
        let old_res = old.propagate(&mut sm, &mut st);
        let old_doms = (old_res != PropagResult::Failure).then(|| doms_of(&st, &ids));
        for level in [AllDiffLevel::ValueElim, AllDiffLevel::Domain] {
            let (mut sm, mut st, ids) = fresh(&inst.doms);
            let mut c = Circuit::<SM>::with_level(PropId(0), ids.clone(), level);
            let res = c.propagate(&mut sm, &mut st);
            if res == PropagResult::Failure {
                assert!(sols.is_empty(), "{:?}: false failure", inst.doms);
                failed_new += 1;
                continue;
            }
            let doms = doms_of(&st, &ids);
            for s in &sols {
                for (i, v) in s.iter().enumerate() {
                    assert!(doms[i].contains(v), "{:?}: lost {s:?}", inst.doms);
                }
            }
            assert_eq!(
                c.propagate(&mut sm, &mut st),
                PropagResult::NoChange,
                "{:?}: not idempotent",
                inst.doms
            );
            match &old_doms {
                None => panic!("{:?}: old fails, new does not", inst.doms),
                Some(od) => {
                    for i in 0..doms.len() {
                        assert!(doms[i].iter().all(|v| od[i].contains(v)));
                    }
                    if doms != *od {
                        pruned_more += 1;
                    }
                }
            }
        }
        if old_res == PropagResult::Failure {
            failed_old += 1;
        }
    }
    eprintln!("root: new failed {failed_new} (both levels), old failed {failed_old}, pruned more {pruned_more}");
    assert!(pruned_more > 500, "the new rules never fire: {pruned_more}");
}

/// Full enumeration with the reference `OldCircuit` and with `Circuit`
/// (both AllDifferent levels) gives exactly the brute-force circuits;
/// `Circuit` never needs more nodes in total.
#[test]
fn test_circuit_solution_sets_match_brute_force_and_old() {
    let mut r = Rng::new(0xC1C2);
    let (mut nodes_old, mut nodes_ve, mut nodes_dom, mut with_sol) = (0u64, 0u64, 0u64, 0);
    for _ in 0..4_000 {
        let inst = random_inst(&mut r);
        let want = brute(&inst);
        let (no, so) = enumerate::<SM>(&inst, Which::Old, 9);
        let (nv, sv) = enumerate::<SM>(&inst, Which::New(AllDiffLevel::ValueElim), 9);
        let (nd, sd) = enumerate::<SM>(&inst, Which::New(AllDiffLevel::Domain), 9);
        assert_eq!(so, want, "old: {:?} {:?}", inst.doms, inst.sum);
        assert_eq!(sv, want, "value elim: {:?} {:?}", inst.doms, inst.sum);
        assert_eq!(sd, want, "domain: {:?} {:?}", inst.doms, inst.sum);
        nodes_old += no;
        nodes_ve += nv;
        nodes_dom += nd;
        with_sol += usize::from(!want.is_empty());
    }
    eprintln!("nodes: old {nodes_old}, value elim {nodes_ve}, domain {nodes_dom}; {with_sol} with circuits");
    assert!(with_sol > 300, "weak coverage: {with_sol}");
    assert!(nodes_ve < nodes_old && nodes_dom <= nodes_ve);
}

/// Same solutions and nodes on every consistency algorithm and both state
/// managers (push/pop symmetry of the stateless propagator).
#[test]
fn test_circuit_search_equivalent_across_algorithms_and_state_managers() {
    let mut r = Rng::new(0xC1C3);
    for _ in 0..600 {
        let inst = random_inst(&mut r);
        for level in [AllDiffLevel::ValueElim, AllDiffLevel::Domain] {
            let w = Which::New(level);
            let base = enumerate::<SM>(&inst, w, 9);
            for algo in 0..4 {
                assert_eq!(enumerate::<SM>(&inst, w, algo), base, "algo {algo}");
            }
            assert_eq!(enumerate::<CopyingStateManager>(&inst, w, 9), base);
        }
    }
}

#[test]
fn test_circuit_fails_when_graph_not_strongly_connected() {
    // Two triangles {0,1,2} and {3,4,5}, nothing fixed: no single rule but
    // reachability sees it.
    let doms = vec![
        vec![1, 2],
        vec![0, 2],
        vec![0, 1],
        vec![4, 5],
        vec![3, 5],
        vec![3, 4],
    ];
    let (mut sm, mut st, ids) = fresh(&doms);
    assert_eq!(
        Circuit::<SM>::new(PropId(0), ids).propagate(&mut sm, &mut st),
        PropagResult::Failure
    );
    // One-way bridge 2 -> 3, nothing back: still not strongly connected.
    let doms = vec![
        vec![1, 2],
        vec![0, 2],
        vec![0, 1, 3],
        vec![4, 5],
        vec![3, 5],
        vec![3, 4],
    ];
    let (mut sm, mut st, ids) = fresh(&doms);
    assert_eq!(
        Circuit::<SM>::new(PropId(0), ids).propagate(&mut sm, &mut st),
        PropagResult::Failure
    );
}

#[test]
fn test_circuit_single_predecessor_is_assigned() {
    // Only succ[2] can reach node 0.
    let doms = vec![vec![1, 2, 3], vec![2, 3], vec![0, 1, 3], vec![1, 2]];
    let (mut sm, mut st, ids) = fresh(&doms);
    let r = Circuit::<SM>::new(PropId(0), ids.clone()).propagate(&mut sm, &mut st);
    assert_eq!(r, PropagResult::Changed);
    assert!(st.get_int_var(ids[2]).is_fixed());
    assert_eq!(st.get_int_var(ids[2]).min(), 0);
}

#[test]
fn test_circuit_chain_end_cannot_close_the_chain() {
    // 0 -> 1 -> 2 fixed; succ[2] must not return to 0 (n = 4).
    let doms = vec![vec![1], vec![2], vec![0, 3], vec![0, 1, 2]];
    let (mut sm, mut st, ids) = fresh(&doms);
    let r = Circuit::<SM>::new(PropId(0), ids.clone()).propagate(&mut sm, &mut st);
    assert_eq!(r, PropagResult::Changed);
    assert_eq!(doms_of(&st, &ids), vec![vec![1], vec![2], vec![3], vec![0]]);
    // A closed subtour 0 -> 1 -> 0 fails.
    let doms = vec![vec![1], vec![0], vec![3], vec![2, 0]];
    let (mut sm, mut st, ids) = fresh(&doms);
    assert_eq!(
        Circuit::<SM>::new(PropId(0), ids).propagate(&mut sm, &mut st),
        PropagResult::Failure
    );
}

#[test]
fn test_circuit_edge_cases_and_name() {
    // n = 0: nothing to do.
    let (mut sm, mut st, _) = fresh(&[]);
    let mut c = Circuit::<SM>::new(PropId(0), vec![]);
    assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::NoChange);
    assert_eq!(Propagator::<SM>::name(&c), "Circuit");
    assert_eq!(c.level(), AllDiffLevel::ValueElim);
    // n = 1: the only circuit is 0 -> 0.
    let (mut sm, mut st, ids) = fresh(&[vec![-3, 0, 5]]);
    let mut c = Circuit::<SM>::new(PropId(0), ids.clone());
    assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::Changed);
    assert_eq!(doms_of(&st, &ids), vec![vec![0]]);
    // An empty successor domain fails.
    let (mut sm, mut st, ids) = fresh(&[vec![], vec![0, 2], vec![0, 1]]);
    assert!(st.get_int_var(ids[0]).domain().is_empty());
    let mut c = Circuit::<SM>::new(PropId(0), ids);
    assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::Failure);
    // A repeated variable can never form a circuit (n > 1).
    let mut st = VariableStore::<SM>::new();
    let x = st.add_int_var(Domain::from_values(&[0, 1, 2]));
    let y = st.add_int_var(Domain::from_values(&[0, 1, 2]));
    let mut sm = SM::new();
    let mut c = Circuit::<SM>::with_level(PropId(0), vec![x, x, y], AllDiffLevel::Domain);
    assert_eq!(c.propagate(&mut sm, &mut st), PropagResult::Failure);
}

/// Release-mode timing: `cargo test --release -p yanju-propagators -- --ignored
/// circuit_enumeration_timing --nocapture`. All Hamiltonian circuits of a
/// complete digraph (where the reference `OldCircuit` already never fails
/// late) and of random sparse digraphs (where reachability and single
/// predecessor cut dead ends), `OldCircuit` vs `Circuit`.
#[test]
#[ignore]
fn test_circuit_enumeration_timing() {
    let complete = |n: usize| Inst {
        doms: (0..n).map(|_| (0..n as i64).collect()).collect(),
        sum: None,
    };
    let mut r = Rng::new(0x5EED);
    let mut sparse = |n: usize, deg: usize| Inst {
        doms: (0..n)
            .map(|i| {
                let mut d: Vec<i64> = vec![((i + 1) % n) as i64]; // keep one circuit
                while d.len() < deg {
                    let v = r.below(n) as i64;
                    if v != i as i64 && !d.contains(&v) {
                        d.push(v);
                    }
                }
                d
            })
            .collect(),
        sum: None,
    };
    let cases = [
        ("complete n=9", complete(9)),
        ("sparse n=16 deg 4", sparse(16, 4)),
        ("sparse n=22 deg 3", sparse(22, 3)),
        ("sparse n=26 deg 3", sparse(26, 3)),
        ("sparse n=40 deg 3", sparse(40, 3)),
    ];
    for (name, inst) in &cases {
        for (label, w) in [
            ("old", Which::Old),
            ("new value elim", Which::New(AllDiffLevel::ValueElim)),
            ("new domain", Which::New(AllDiffLevel::Domain)),
        ] {
            let t = std::time::Instant::now();
            let (nodes, sols) = enumerate::<SM>(inst, w, 9);
            eprintln!(
                "{name}: {label}: {} circuits, {nodes} nodes, {:?}",
                sols.len(),
                t.elapsed()
            );
        }
    }
}
