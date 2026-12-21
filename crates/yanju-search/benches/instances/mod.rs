// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Deterministic, seeded hard-instance generators shared by the Criterion
//! bench `bench_hard` and the `heuristics_report` example (which pulls this
//! file in with `#[path]`). See BENCHMARKS.md, "Harder instances".
//!
//! Every generator returns an [`Inst`]: a fresh solver (default branching =
//! input order: first unfixed variable by creation order, smallest value),
//! plus the objective variable for minimisation problems.
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use yanju_core::{
    domain::Domain,
    solver::{SolveConfig, SolveResult, SolveStatus, Solver},
    state::{StateManager, TrailingStateManager},
    variables::{PropId, VarId, VariableStore},
    PropagResult, Propagator,
};
use yanju_propagators::{
    AllDifferent, Cumulative, PropCounterLifo, PropCyclicSweep, PropFifo, Sum, VarFifoStamped,
    WeightedSum,
};
use yanju_search::{
    DomDeg, DomWDeg, FirstFail, ImpactBased, LnsStrategy, RandomVal, RandomVar, RestartStrategy,
};

pub type Sv = Solver<TrailingStateManager>;

pub struct Inst {
    pub solver: Sv,
    /// `Some` for minimisation problems.
    pub obj: Option<VarId>,
}

/// Solver + running propagator-id counter.
struct B {
    s: Sv,
    next: u32,
}

/// Consistency algorithm used by the generators (`Solver::add_property` must be
/// called before any constraint is posted, so it is selected globally here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    SimpleFixPoint = 0,
    PropFifo,
    PropCounterLifo,
    PropCyclicSweep,
    VarFifoStamped,
}
static ALGO: AtomicU8 = AtomicU8::new(0);

/// Select the consistency algorithm of instances built from now on.
pub fn set_algo(a: Algo) {
    ALGO.store(a as u8, Ordering::Relaxed);
}

impl B {
    fn new() -> Self {
        let mut s = Sv::new();
        match ALGO.load(Ordering::Relaxed) {
            1 => s.add_property(PropFifo::new()),
            2 => s.add_property(PropCounterLifo::new()),
            3 => s.add_property(PropCyclicSweep::new()),
            4 => s.add_property(VarFifoStamped::new()),
            _ => {}
        }
        B { s, next: 0 }
    }
    fn var(&mut self, lo: i64, hi: i64) -> VarId {
        self.s.add_int_var(Domain::from_range(lo, hi))
    }
    fn pid(&mut self) -> PropId {
        self.next += 1;
        PropId(self.next - 1)
    }
    fn alldiff(&mut self, v: Vec<VarId>) {
        let id = self.pid();
        self.s.add_constraint(AllDifferent::new(id, v));
    }
    fn sum(&mut self, v: Vec<VarId>, total: i64) {
        let id = self.pid();
        self.s.add_constraint(Sum::new(id, v, total));
    }
    /// `sum(w[i] * v[i]) == total`
    fn lin(&mut self, v: Vec<VarId>, w: Vec<i64>, total: i64) {
        let id = self.pid();
        self.s.add_constraint(WeightedSum::new(id, v, w, total));
    }
    fn done(self, obj: Option<VarId>) -> Inst {
        Inst {
            solver: self.s,
            obj,
        }
    }
}

/// splitmix64, same generator family as yanju-search's randomised heuristics.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

// ---- Random binary CSP (Model B) ----------------------------------------

/// Extensional binary constraint: `ok[a * d + b]` = (a, b) allowed
/// (values are `0..d`). Revises both directions to a fix-point (AC on one
/// arc), so it is idempotent, and it is stateless.
struct BinTable {
    id: PropId,
    scope: [VarId; 2],
    d: usize,
    ok: Vec<bool>,
    buf: Vec<i64>,
}

impl BinTable {
    fn revise<S: StateManager>(
        &mut self,
        sm: &mut S,
        store: &mut VariableStore<S>,
        fwd: bool,
    ) -> PropagResult {
        let (x, y) = if fwd {
            (self.scope[0], self.scope[1])
        } else {
            (self.scope[1], self.scope[0])
        };
        self.buf.clear();
        self.buf.extend(store.get_int_var(x).domain().iter());
        let mut res = PropagResult::NoChange;
        for &a in &self.buf {
            let supported = store.get_int_var(y).domain().iter().any(|b| {
                let (i, j) = if fwd { (a, b) } else { (b, a) };
                self.ok[i as usize * self.d + j as usize]
            });
            if !supported {
                match store.get_int_var_mut(x).remove(a, sm) {
                    PropagResult::Failure => return PropagResult::Failure,
                    PropagResult::Changed => res = PropagResult::Changed,
                    PropagResult::NoChange => {}
                }
            }
        }
        res
    }
}

impl<S: StateManager> Propagator<S> for BinTable {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut res = PropagResult::NoChange;
        loop {
            let r1 = self.revise(sm, store, true);
            if r1 == PropagResult::Failure {
                return r1;
            }
            let r2 = self.revise(sm, store, false);
            if r2 == PropagResult::Failure {
                return r2;
            }
            res = res.combine(r1).combine(r2);
            if r2 == PropagResult::NoChange {
                return res;
            }
        }
    }
    fn name(&self) -> &'static str {
        "BinTable"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    fn is_stateless(&self) -> bool {
        true
    }
}

/// Model B random binary CSP: `n` variables of domain size `d`; exactly
/// `round(density * n(n-1)/2)` distinct variable pairs are constrained, and each
/// constraint forbids exactly `round(tightness * d^2)` distinct tuples.
/// Near the phase transition (`E[#solutions] = d^n (1-t)^m ~ 1`) about half
/// of the instances are satisfiable and the hardest ones need many nodes.
pub fn rb_csp(n: usize, d: usize, density: f64, tightness: f64, seed: u64) -> Inst {
    let mut rng = Rng(seed);
    let mut b = B::new();
    let vars: Vec<VarId> = (0..n).map(|_| b.var(0, d as i64 - 1)).collect();
    let mut pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
        .collect();
    let m = (density * pairs.len() as f64).round() as usize;
    for i in 0..m {
        let j = i + rng.below((pairs.len() - i) as u64) as usize;
        pairs.swap(i, j);
    }
    let forbid = (tightness * (d * d) as f64).round() as usize;
    for &(i, j) in &pairs[..m] {
        let mut ok = vec![true; d * d];
        let mut t: Vec<usize> = (0..d * d).collect();
        for k in 0..forbid {
            let r = k + rng.below((t.len() - k) as u64) as usize;
            t.swap(k, r);
            ok[t[k]] = false;
        }
        let id = b.pid();
        b.s.add_constraint(BinTable {
            id,
            scope: [vars[i], vars[j]],
            d,
            ok,
            buf: Vec::new(),
        });
    }
    b.done(None)
}

// ---- Langford L(2, n) ---------------------------------------------------

/// Langford pairing: two copies of each `k in 1..=n` in a sequence of `2n`
/// slots with exactly `k` slots between the two copies. `p_k` / `q_k = p_k+k+1`
/// are the positions; all `2n` positions are distinct. Satisfiable iff
/// `n mod 4 in {0, 3}` (so n=9, 10 are hard UNSAT proofs).
pub fn langford(n: usize) -> Inst {
    let mut b = B::new();
    let nn = n as i64;
    let p: Vec<VarId> = (1..=nn).map(|k| b.var(0, 2 * nn - k - 2)).collect();
    let q: Vec<VarId> = (1..=nn).map(|k| b.var(k + 1, 2 * nn - 1)).collect();
    for (i, (&pk, &qk)) in p.iter().zip(&q).enumerate() {
        b.lin(vec![qk, pk], vec![1, -1], i as i64 + 2);
    }
    b.alldiff(p.iter().chain(&q).copied().collect());
    b.done(None)
}

// ---- Magic square -------------------------------------------------------

/// `n x n` magic square with entries `1..=n^2`: all rows, columns and both
/// diagonals sum to `n(n^2+1)/2`; all cells distinct.
pub fn magic_square(n: usize) -> Inst {
    let mut b = B::new();
    let nn = (n * n) as i64;
    let c: Vec<VarId> = (0..n * n).map(|_| b.var(1, nn)).collect();
    let m = n as i64 * (nn + 1) / 2;
    for i in 0..n {
        b.sum((0..n).map(|j| c[i * n + j]).collect(), m);
        b.sum((0..n).map(|j| c[j * n + i]).collect(), m);
    }
    b.sum((0..n).map(|i| c[i * n + i]).collect(), m);
    b.sum((0..n).map(|i| c[i * n + n - 1 - i]).collect(), m);
    b.alldiff(c);
    b.done(None)
}

// ---- Golomb ruler -------------------------------------------------------

/// Golomb ruler with `marks` marks, minimise the last mark. `m_0 = 0`,
/// `d_ij = m_j - m_i` for all `i<j` (linear equalities), AllDifferent on all
/// differences (so marks are strictly increasing). No symmetry breaking.
/// Known optima: 7 marks 25, 8 marks 34, 9 marks 44, 10 marks 55.
pub fn golomb(marks: usize, max_len: i64) -> Inst {
    let mut b = B::new();
    let m: Vec<VarId> = (0..marks)
        .map(|i| {
            let lo = (i * (i + 1) / 2) as i64;
            if i == 0 {
                b.var(0, 0)
            } else {
                b.var(lo, max_len)
            }
        })
        .collect();
    let mut diffs = Vec::new();
    for i in 0..marks {
        for j in (i + 1)..marks {
            let d = b.var(1, max_len);
            b.lin(vec![m[j], m[i], d], vec![1, -1, -1], 0);
            diffs.push(d);
        }
    }
    b.alldiff(diffs);
    b.done(Some(m[marks - 1]))
}

// ---- n-queens -----------------------------------------------------------

/// n-queens, first solution: AllDifferent on rows and on the auxiliary
/// diagonals `q+i`, `q-i`, channelled by binary `WeightedSum`s. Queen variables
/// come first, so input-order branching places queens row by row.
pub fn queens(n: usize) -> Inst {
    let mut b = B::new();
    let ni = n as i64;
    let q: Vec<_> = (0..n).map(|_| b.var(1, ni)).collect();
    let d1: Vec<_> = (0..n).map(|i| b.var(1 + i as i64, ni + i as i64)).collect();
    let d2: Vec<_> = (0..n).map(|i| b.var(1 - i as i64, ni - i as i64)).collect();
    b.alldiff(q.clone());
    b.alldiff(d1.clone());
    b.alldiff(d2.clone());
    for i in 0..n {
        b.lin(vec![q[i], d1[i]], vec![1, -1], -(i as i64));
        b.lin(vec![q[i], d2[i]], vec![1, -1], i as i64);
    }
    b.done(None)
}

// ---- Job shop ft06 ------------------------------------------------------

/// ft06: 6 jobs x 6 machines, optimal makespan 55. Per job, the route as
/// `(machine, duration)` pairs. H. Fisher and G. L. Thompson, "Probabilistic
/// learning combinations of local job-shop scheduling rules", in Industrial
/// Scheduling (Muth and Thompson eds.), Prentice-Hall, 1963; data as in the
/// OR-Library `jobshop1.txt`.
pub const FT06: [[(usize, i64); 6]; 6] = [
    [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
    [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
    [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
    [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
    [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
    [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
];
pub const FT06_OPT: i64 = 55;

/// Job shop, minimise makespan. Start variables first (so input-order
/// branching decides starts before the auxiliary slack variables), then the
/// makespan variable, then one slack per precedence (`s_b = s_a + d_a + slack`,
/// and `makespan = s_last + d_last + slack`). One `Cumulative` (capacity 1)
/// per machine. Horizon `horizon`.
pub fn jobshop(jobs: &[[(usize, i64); 6]], horizon: i64) -> Inst {
    let mut b = B::new();
    let nj = jobs.len();
    let st: Vec<Vec<VarId>> = jobs
        .iter()
        .map(|j| j.iter().map(|_| b.var(0, horizon)).collect())
        .collect();
    let mk = b.var(0, horizon);
    for (j, job) in jobs.iter().enumerate() {
        for k in 0..job.len() {
            let slack = b.var(0, horizon);
            let (next, nw) = if k + 1 < job.len() {
                (st[j][k + 1], 1)
            } else {
                (mk, 1)
            };
            // next - st - slack = d
            b.lin(vec![next, st[j][k], slack], vec![nw, -1, -1], job[k].1);
        }
    }
    for m in 0..6 {
        let (mut starts, mut durs) = (Vec::new(), Vec::new());
        for j in 0..nj {
            for (k, &(mm, d)) in jobs[j].iter().enumerate() {
                if mm == m {
                    starts.push(st[j][k]);
                    durs.push(d);
                }
            }
        }
        let res = vec![1; starts.len()];
        let id = b.pid();
        b.s.add_constraint(Cumulative::new(id, starts, durs, res, 1));
    }
    b.done(Some(mk))
}

pub fn ft06() -> Inst {
    jobshop(&FT06, 130)
}

// ---- Heuristics and runners ---------------------------------------------

#[derive(Clone, Copy, Debug)]
pub enum Heur {
    /// Solver default: first unfixed variable in creation order, smallest value.
    Input,
    FirstFail,
    DomDeg,
    DomWDeg,
    Impact,
    RandomVar(u64),
    /// RandomVal over FirstFail.
    RandomValFF(u64),
}

impl Heur {
    pub fn label(&self) -> &'static str {
        match self {
            Heur::Input => "Input",
            Heur::FirstFail => "FirstFail",
            Heur::DomDeg => "DomDeg",
            Heur::DomWDeg => "DomWDeg",
            Heur::Impact => "Impact",
            Heur::RandomVar(_) => "RandomVar",
            Heur::RandomValFF(_) => "RandomVal(FF)",
        }
    }
    pub fn apply(&self, s: &mut Sv) {
        match *self {
            Heur::Input => {}
            Heur::FirstFail => s.set_branching(FirstFail),
            Heur::DomDeg => {
                let mut deg: HashMap<VarId, usize> = HashMap::new();
                for (_, sc) in s.constraint_scopes() {
                    for &v in sc {
                        *deg.entry(v).or_default() += 1;
                    }
                }
                s.set_branching(DomDeg::new(deg));
            }
            Heur::DomWDeg => {
                let h = DomWDeg::from_scopes(s.constraint_scopes());
                s.set_branching(h);
            }
            Heur::Impact => s.set_branching(ImpactBased::new()),
            Heur::RandomVar(seed) => s.set_branching(RandomVar::new(seed)),
            Heur::RandomValFF(seed) => s.set_branching(RandomVal::new(FirstFail, seed)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Strat {
    /// Depth first (branch and bound when the instance has an objective).
    Dfs,
    /// Luby restarts (satisfaction instances only; the restart strategy has no
    /// optimisation mode).
    Luby(u64),
    /// LNS with (destroy fraction, iterations, repair node limit); objective
    /// instances only.
    Lns(f64, u64, u64),
}

impl Strat {
    pub fn label(&self) -> String {
        match self {
            Strat::Dfs => "DFS".into(),
            Strat::Luby(u) => format!("Luby({u})"),
            Strat::Lns(..) => "LNS".into(),
        }
    }
}

pub struct Outcome {
    pub res: SolveResult,
    /// Search stopped on its own (Sat/Unsat proof for satisfaction; optimality
    /// proof for DFS minimisation) rather than on a limit.
    pub complete: bool,
}

/// Run `strat` on a fresh `inst` with `heur`, under total node/time limits.
pub fn run(
    mut inst: Inst,
    heur: Heur,
    strat: Strat,
    node_limit: u64,
    time_limit_ms: u64,
) -> Outcome {
    heur.apply(&mut inst.solver);
    inst.solver.set_config(SolveConfig {
        node_limit: Some(node_limit),
        time_limit_ms: Some(time_limit_ms),
        ..SolveConfig::default()
    });
    let s = &mut inst.solver;
    let res = match (strat, inst.obj) {
        (Strat::Luby(u), None) => RestartStrategy::luby(u).solve(s),
        (Strat::Lns(f, it, rep), Some(o)) => {
            let mut l = LnsStrategy::new(f, it);
            l.repair_node_limit = Some(rep);
            l.solve(s, o)
        }
        (_, Some(o)) => s.minimize(o),
        (_, None) => s.solve(),
    };
    let hit_limit = res.stats.nodes >= node_limit || res.stats.wall_time_ms >= time_limit_ms;
    let complete = match (strat, inst.obj) {
        (Strat::Lns(..), _) => false,
        (_, Some(_)) => {
            res.status == SolveStatus::Unsat || (res.status == SolveStatus::Sat && !hit_limit)
        }
        (_, None) => matches!(res.status, SolveStatus::Sat | SolveStatus::Unsat),
    };
    Outcome { res, complete }
}
