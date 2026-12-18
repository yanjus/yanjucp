// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Brute-force checks of the basic propagators (`arith`, `logic`, `table`,
//! `structure`) on random small instances, some with a variable repeated
//! in the scope:
//! * root propagation: every solution survives, failure only without one,
//!   the stated strength (domain consistency, or bounds supported over the
//!   other intervals), and a second call changes nothing;
//! * full search: the solutions are exactly the brute-force ones, on both
//!   state managers (which also exercises `Table`'s reversible state).

mod common;

use common::{doms_of, store_of, Rng};
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::Solver,
    state::{CopyingStateManager, StateManager, TrailingStateManager},
    variables::{Assignment, PropId, VarId, VariableStore},
    Propagator,
};
use yanju_propagators::{
    element_2d, Absolute, Equal, Inverse, IsEqual, IsEqualVar, IsLessOrEqual, IsLessOrEqualVar,
    IsOr, LessOrEqual, LexLeq, Maximum, Minimum, Mul, NegativeTable, NotEqual, Or, Table,
};

// ---- instances -----------------------------------------------------------

/// A constraint over the distinct variables `0..doms.len()` of an instance.
#[derive(Clone, Debug)]
enum Kind {
    Leq(usize, usize, i64),
    Eq(usize, usize, i64),
    Neq(usize, usize, i64),
    Abs(usize, usize),
    Mul(usize, usize, usize),
    Max(Vec<usize>, usize),
    Min(Vec<usize>, usize),
    IsEq(usize, usize, i64),
    IsLeq(usize, usize, i64),
    IsEqVar(usize, usize, usize),
    IsLeqVar(usize, usize, usize),
    Or(Vec<usize>),
    IsOr(usize, Vec<usize>),
    Table(Vec<usize>, Vec<Vec<i64>>),
    Neg(Vec<usize>, Vec<Vec<i64>>),
    Lex(Vec<usize>, Vec<usize>),
    Inverse(Vec<usize>, Vec<usize>),
    Elem2D(Vec<Vec<i64>>, usize, usize, usize),
}

/// Strength claimed for one variable.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Str {
    Domain,
    /// min and max supported with the other variables over their intervals.
    Bounds,
    None,
}

fn holds(k: &Kind, a: &[i64]) -> bool {
    let b = |i: usize| a[i] == 0 || a[i] == 1;
    match k {
        Kind::Leq(x, y, c) => a[*x] <= a[*y] + c,
        Kind::Eq(x, y, c) => a[*x] == a[*y] + c,
        Kind::Neq(x, y, c) => a[*x] != a[*y] + c,
        Kind::Abs(x, y) => a[*y] == a[*x].abs(),
        Kind::Mul(x, y, z) => a[*z] == a[*x] * a[*y],
        Kind::Max(xs, y) => a[*y] == xs.iter().map(|&i| a[i]).max().unwrap(),
        Kind::Min(xs, y) => a[*y] == xs.iter().map(|&i| a[i]).min().unwrap(),
        Kind::IsEq(bv, x, c) => b(*bv) && ((a[*bv] == 1) == (a[*x] == *c)),
        Kind::IsLeq(bv, x, c) => b(*bv) && ((a[*bv] == 1) == (a[*x] <= *c)),
        Kind::IsEqVar(bv, x, y) => b(*bv) && ((a[*bv] == 1) == (a[*x] == a[*y])),
        Kind::IsLeqVar(bv, x, y) => b(*bv) && ((a[*bv] == 1) == (a[*x] <= a[*y])),
        Kind::Or(bs) => bs.iter().all(|&i| b(i)) && bs.iter().any(|&i| a[i] == 1),
        Kind::IsOr(bv, bs) => {
            b(*bv) && bs.iter().all(|&i| b(i)) && ((a[*bv] == 1) == bs.iter().any(|&i| a[i] == 1))
        }
        Kind::Table(vs, ts) => ts
            .iter()
            .any(|t| vs.iter().zip(t).all(|(&i, &v)| a[i] == v)),
        Kind::Neg(vs, ts) => !ts
            .iter()
            .any(|t| vs.iter().zip(t).all(|(&i, &v)| a[i] == v)),
        Kind::Lex(xs, ys) => {
            let l: Vec<i64> = xs.iter().map(|&i| a[i]).collect();
            let r: Vec<i64> = ys.iter().map(|&i| a[i]).collect();
            l <= r
        }
        Kind::Inverse(f, g) => {
            let n = f.len() as i64;
            let ok = |v: i64| (0..n).contains(&v);
            f.iter().chain(g).all(|&i| ok(a[i]))
                && f.iter()
                    .enumerate()
                    .all(|(i, &fi)| a[g[a[fi] as usize]] == i as i64)
                && g.iter()
                    .enumerate()
                    .all(|(j, &gj)| a[f[a[gj] as usize]] == j as i64)
        }
        Kind::Elem2D(m, i, j, z) => {
            let (r, c) = (a[*i], a[*j]);
            r >= 0
                && (r as usize) < m.len()
                && c >= 0
                && (c as usize) < m[r as usize].len()
                && m[r as usize][c as usize] == a[*z]
        }
    }
}

/// The variables of the scope, in order, with repeats.
fn scope(k: &Kind) -> Vec<usize> {
    match k {
        Kind::Leq(x, y, _) | Kind::Eq(x, y, _) | Kind::Neq(x, y, _) => vec![*x, *y],
        Kind::Abs(x, y) => vec![*x, *y],
        Kind::Mul(x, y, z) => vec![*x, *y, *z],
        Kind::Max(xs, y) | Kind::Min(xs, y) => xs.iter().copied().chain([*y]).collect(),
        Kind::IsEq(b, x, _) | Kind::IsLeq(b, x, _) => vec![*b, *x],
        Kind::IsEqVar(b, x, y) | Kind::IsLeqVar(b, x, y) => vec![*b, *x, *y],
        Kind::Or(bs) => bs.clone(),
        Kind::IsOr(b, bs) => bs.iter().copied().chain([*b]).collect(),
        Kind::Table(vs, _) | Kind::Neg(vs, _) => vs.clone(),
        Kind::Lex(xs, ys) | Kind::Inverse(xs, ys) => xs.iter().chain(ys).copied().collect(),
        Kind::Elem2D(_, i, j, z) => vec![*i, *j, *z],
    }
}

/// Claimed strength per distinct variable (nothing when a variable repeats).
fn strength(k: &Kind, n: usize) -> Vec<Str> {
    let sc = scope(k);
    let mut sorted = sc.clone();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() < sc.len() {
        return vec![Str::None; n];
    }
    let mut s = vec![Str::None; n];
    match k {
        // Interval reasoning only (checked separately).
        Kind::Mul(..) => {}
        Kind::Max(..) | Kind::Min(..) => sc.iter().for_each(|&i| s[i] = Str::Bounds),
        // Channelling only (checked separately).
        Kind::Inverse(..) => {}
        _ => sc.iter().for_each(|&i| s[i] = Str::Domain),
    }
    s
}

fn make<S: StateManager>(k: &Kind, ids: &[VarId], sm: &mut S) -> Box<dyn Propagator<S>> {
    let v = |i: &usize| ids[*i];
    let vs = |is: &[usize]| is.iter().map(|i| ids[*i]).collect::<Vec<_>>();
    let id = PropId(0);
    match k {
        Kind::Leq(x, y, c) => Box::new(LessOrEqual::new(id, v(x), v(y), *c)),
        Kind::Eq(x, y, c) => Box::new(Equal::new(id, v(x), v(y), *c)),
        Kind::Neq(x, y, c) => Box::new(NotEqual::new(id, v(x), v(y), *c)),
        Kind::Abs(x, y) => Box::new(Absolute::new(id, v(x), v(y))),
        Kind::Mul(x, y, z) => Box::new(Mul::new(id, v(x), v(y), v(z))),
        Kind::Max(xs, y) => Box::new(Maximum::new(id, vs(xs), v(y))),
        Kind::Min(xs, y) => Box::new(Minimum::new(id, vs(xs), v(y))),
        Kind::IsEq(b, x, c) => Box::new(IsEqual::new(id, v(b), v(x), *c)),
        Kind::IsLeq(b, x, c) => Box::new(IsLessOrEqual::new(id, v(b), v(x), *c)),
        Kind::IsEqVar(b, x, y) => Box::new(IsEqualVar::new(id, v(b), v(x), v(y))),
        Kind::IsLeqVar(b, x, y) => Box::new(IsLessOrEqualVar::new(id, v(b), v(x), v(y))),
        Kind::Or(bs) => Box::new(Or::new(id, vs(bs))),
        Kind::IsOr(b, bs) => Box::new(IsOr::new(id, v(b), vs(bs))),
        Kind::Table(xs, ts) => Box::new(Table::new(id, vs(xs), ts, sm)),
        Kind::Neg(xs, ts) => Box::new(NegativeTable::new(id, vs(xs), ts)),
        Kind::Lex(xs, ys) => Box::new(LexLeq::new(id, vs(xs), vs(ys))),
        Kind::Inverse(f, g) => Box::new(Inverse::new(id, vs(f), vs(g))),
        Kind::Elem2D(m, i, j, z) => Box::new(element_2d(id, m, v(i), v(j), v(z), sm)),
    }
}

const KINDS: usize = 18;

/// A random instance of kind `t`: `(domains of the distinct variables, constraint)`.
fn random(r: &mut Rng, t: usize) -> (Vec<Vec<i64>>, Kind) {
    let small = |r: &mut Rng, n: usize| (0..n).map(|_| r.dom(-3, 3, 50)).collect::<Vec<_>>();
    let bools = |r: &mut Rng, n: usize| {
        (0..n)
            .map(|_| {
                if r.chance(10) {
                    r.dom(-1, 2, 50)
                } else {
                    r.dom(0, 1, 70)
                }
            })
            .collect::<Vec<_>>()
    };
    match t {
        0..=2 => {
            let mut d = small(r, 2);
            if t == 2 && r.chance(60) {
                // NotEqual prunes only once a side is fixed.
                let i = r.below(2);
                d[i].truncate(1);
            }
            let v = r.vars(2, 2);
            let c = r.range(-2, 2);
            let k = match t {
                0 => Kind::Leq(v[0], v[1], c),
                1 => Kind::Eq(v[0], v[1], c),
                _ => Kind::Neq(v[0], v[1], c),
            };
            (d, k)
        }
        3 => {
            let mut d = small(r, 2);
            d[1] = r.dom(-1, 3, 60);
            let v = r.vars(2, 2);
            (d, Kind::Abs(v[0], v[1]))
        }
        4 => {
            let mut d: Vec<Vec<i64>> = (0..3).map(|_| r.dom(-3, 3, 55)).collect();
            d[2] = r.dom(-9, 9, 45);
            let v = r.vars(3, 3);
            (d, Kind::Mul(v[0], v[1], v[2]))
        }
        5 | 6 => {
            let n = 2 + r.below(3);
            let d = small(r, n + 1);
            let v = r.vars(n + 1, n + 1);
            let (xs, y) = (v[..n].to_vec(), v[n]);
            (
                d,
                if t == 5 {
                    Kind::Max(xs, y)
                } else {
                    Kind::Min(xs, y)
                },
            )
        }
        7 | 8 => {
            let mut d = small(r, 2);
            d[0] = bools(r, 1).remove(0);
            let v = r.vars(2, 2);
            let c = r.range(-2, 2);
            (
                d,
                if t == 7 {
                    Kind::IsEq(v[0], v[1], c)
                } else {
                    Kind::IsLeq(v[0], v[1], c)
                },
            )
        }
        9 | 10 => {
            let mut d = small(r, 3);
            d[0] = bools(r, 1).remove(0);
            let v = r.vars(3, 3);
            let k = if t == 9 {
                Kind::IsEqVar(v[0], v[1], v[2])
            } else {
                Kind::IsLeqVar(v[0], v[1], v[2])
            };
            (d, k)
        }
        11 | 12 => {
            let n = 1 + r.below(4);
            let d = bools(r, n + 1);
            let v = r.vars(n + 1, n + 1);
            let k = if t == 11 {
                Kind::Or(v[..n].to_vec())
            } else {
                Kind::IsOr(v[n], v[..n].to_vec())
            };
            (d, k)
        }
        13 | 14 => {
            let nv = 1 + r.below(3);
            let ar = 1 + r.below(3);
            let d: Vec<Vec<i64>> = (0..nv).map(|_| r.dom(-1, 2, 70)).collect();
            let vs = r.vars(nv, ar);
            let nt = r.below(if t == 13 { 8 } else { 20 });
            let ts = (0..nt)
                .map(|_| (0..ar).map(|_| r.range(-1, 2)).collect())
                .collect();
            (
                d,
                if t == 13 {
                    Kind::Table(vs, ts)
                } else {
                    Kind::Neg(vs, ts)
                },
            )
        }
        15 => {
            let n = 1 + r.below(3);
            // Sparse domains, so that a suffix often cannot be <=.
            let d: Vec<Vec<i64>> = (0..2 * n).map(|_| r.dom(0, 2, 40)).collect();
            let v = r.vars(2 * n, 2 * n);
            (d, Kind::Lex(v[..n].to_vec(), v[n..].to_vec()))
        }
        16 => {
            let n = 1 + r.below(4);
            let d: Vec<Vec<i64>> = (0..2 * n).map(|_| r.dom(-1, n as i64, 70)).collect();
            let v = r.vars(2 * n, 2 * n);
            (d, Kind::Inverse(v[..n].to_vec(), v[n..].to_vec()))
        }
        _ => {
            let (rows, cols) = (1 + r.below(3), 1 + r.below(3));
            let m = (0..rows)
                .map(|_| (0..cols).map(|_| r.range(0, 3)).collect())
                .collect();
            let d = vec![r.dom(-1, 3, 70), r.dom(-1, 3, 70), r.dom(-1, 4, 60)];
            let v = r.vars(3, 3);
            (d, Kind::Elem2D(m, v[0], v[1], v[2]))
        }
    }
}

// ---- brute force -----------------------------------------------------------

fn solutions(doms: &[Vec<i64>], k: &Kind) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut cur = vec![0; doms.len()];
    fn rec(d: &[Vec<i64>], k: &Kind, i: usize, cur: &mut Vec<i64>, out: &mut Vec<Vec<i64>>) {
        if i == d.len() {
            if holds(k, cur) {
                out.push(cur.clone());
            }
            return;
        }
        for &v in &d[i] {
            cur[i] = v;
            rec(d, k, i + 1, cur, out);
        }
    }
    rec(doms, k, 0, &mut cur, &mut out);
    out
}

/// Is `val` of variable `var` supported with the other variables ranging
/// over the integer intervals of `doms`?
fn bounds_supported(doms: &[Vec<i64>], k: &Kind, var: usize, val: i64) -> bool {
    let box_: Vec<Vec<i64>> = doms
        .iter()
        .enumerate()
        .map(|(i, d)| {
            if i == var {
                vec![val]
            } else {
                (*d.iter().min().unwrap()..=*d.iter().max().unwrap()).collect()
            }
        })
        .collect();
    !solutions(&box_, k).is_empty()
}

// ---- tests -----------------------------------------------------------------

#[derive(Default, Debug)]
struct Seen {
    sat: usize,
    unsat: usize,
    pruned: usize,
}

#[test]
fn root_propagation_is_sound_strong_and_idempotent() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let mut seen: Vec<Seen> = (0..KINDS).map(|_| Seen::default()).collect();
    for round in 0..24_000 {
        let t = round % KINDS;
        let (doms, k) = random(&mut r, t);
        let sols = solutions(&doms, &k);
        let (mut sm, mut st, ids) = store_of(&doms);
        let mut p = make(&k, &ids, &mut sm);
        let res = p.propagate(&mut sm, &mut st);
        let ctx = || format!("{k:?} on {doms:?}");
        let s = &mut seen[t];
        if sols.is_empty() {
            s.unsat += 1;
        } else {
            s.sat += 1;
        }
        let strong = strength(&k, doms.len());
        if res == PropagResult::Failure {
            assert!(
                sols.is_empty(),
                "failure with solutions {sols:?}: {}",
                ctx()
            );
            continue;
        }
        let after = doms_of(&st, &ids);
        if after != doms {
            s.pruned += 1;
        }
        for sol in &sols {
            for (i, v) in sol.iter().enumerate() {
                assert!(
                    after[i].contains(v),
                    "solution {sol:?} lost, now {after:?}: {}",
                    ctx()
                );
            }
        }
        if strong.iter().all(|&s| s == Str::Domain) && !strong.is_empty() {
            assert!(
                !sols.is_empty(),
                "no solution but no failure, now {after:?}: {}",
                ctx()
            );
        }
        for (i, str_) in strong.iter().enumerate() {
            match str_ {
                Str::Domain => {
                    let mut proj: Vec<i64> = sols.iter().map(|s| s[i]).collect();
                    proj.sort_unstable();
                    proj.dedup();
                    assert_eq!(after[i], proj, "var {i} not domain consistent: {}", ctx());
                }
                Str::Bounds => {
                    let (lo, hi) = (after[i][0], *after[i].last().unwrap());
                    for v in [lo, hi] {
                        assert!(
                            bounds_supported(&after, &k, i, v),
                            "bound {v} of var {i} unsupported, now {after:?}: {}",
                            ctx()
                        );
                    }
                }
                Str::None => {}
            }
        }
        if let Kind::Mul(x, y, z) = &k {
            let ends = |i: usize| [after[i][0], *after[i].last().unwrap()];
            let p: Vec<i64> = ends(*x)
                .iter()
                .flat_map(|a| ends(*y).map(|b| a * b))
                .collect();
            let (lo, hi) = (*p.iter().min().unwrap(), *p.iter().max().unwrap());
            assert!(
                after[*z][0] >= lo && *after[*z].last().unwrap() <= hi,
                "{}",
                ctx()
            );
        }
        if let Kind::Inverse(f, g) = &k {
            for (a, b) in [(f, g), (g, f)] {
                for (i, &x) in a.iter().enumerate() {
                    for &j in &after[x] {
                        assert!((0..a.len() as i64).contains(&j), "{}", ctx());
                        assert!(after[b[j as usize]].contains(&(i as i64)), "{}", ctx());
                    }
                }
            }
        }
        assert_eq!(
            p.propagate(&mut sm, &mut st),
            PropagResult::NoChange,
            "second call changed {after:?}: {}",
            ctx()
        );
    }
    for (t, s) in seen.iter().enumerate() {
        println!("kind {t}: {s:?}");
    }
    for (t, s) in seen.iter().enumerate() {
        assert!(
            s.sat > 50 && s.unsat > 20 && s.pruned > 50,
            "kind {t} too trivial: {s:?}"
        );
    }
}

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

fn search<S: StateManager + Default + 'static>(doms: &[Vec<i64>], k: &Kind) -> Vec<Vec<i64>> {
    let mut s = Solver::<S>::new();
    let ids: Vec<VarId> = doms
        .iter()
        .map(|d| s.add_int_var(Domain::from_values(d)))
        .collect();
    let p = make::<S>(k, &ids, s.state_manager_mut());
    s.add_constraint(Boxed(p));
    let mut sols = Vec::new();
    s.solve_all(|a: &Assignment| sols.push(ids.iter().map(|x| a[x]).collect::<Vec<i64>>()));
    sols.sort();
    sols
}

#[test]
fn search_finds_exactly_the_solutions() {
    let mut r = Rng(0xD1B5_4A32_D192_ED03);
    for round in 0..9_000 {
        let (doms, k) = random(&mut r, round % KINDS);
        let mut want = solutions(&doms, &k);
        want.sort();
        assert_eq!(
            search::<TrailingStateManager>(&doms, &k),
            want,
            "{k:?} on {doms:?}"
        );
        assert_eq!(
            search::<CopyingStateManager>(&doms, &k),
            want,
            "{k:?} on {doms:?}"
        );
    }
}

/// A table with more than 64 tuples (several bitset words) and a deeper
/// search, against brute force.
#[test]
fn table_with_many_tuples() {
    let mut r = Rng(42);
    for _ in 0..40 {
        let doms: Vec<Vec<i64>> = (0..4).map(|_| r.dom(0, 5, 80)).collect();
        let ts: Vec<Vec<i64>> = (0..150)
            .map(|_| (0..4).map(|_| r.range(0, 5)).collect())
            .collect();
        let k = Kind::Table(vec![0, 1, 2, 3], ts);
        let mut want = solutions(&doms, &k);
        want.sort();
        assert_eq!(search::<TrailingStateManager>(&doms, &k), want);
        assert_eq!(search::<CopyingStateManager>(&doms, &k), want);
    }
}

#[test]
fn repeated_variable_in_a_table_is_not_a_solution() {
    // MaxiCP 1.0.0 accepts x = 0 here (docs/dev/upstream/maxicp-issues.md).
    let k = Kind::Table(vec![0, 0], vec![vec![2, 0], vec![0, 1]]);
    assert!(search::<TrailingStateManager>(&[vec![0, 1, 2]], &k).is_empty());
}

#[test]
fn extreme_values_do_not_overflow() {
    let (lo, hi) = (i64::MIN, i64::MAX);
    let cases: Vec<(Vec<Vec<i64>>, Kind)> = vec![
        (
            vec![vec![hi - 1, hi], vec![lo, lo + 1]],
            Kind::Leq(0, 1, hi),
        ),
        (vec![vec![lo, lo + 1], vec![hi - 1, hi]], Kind::Eq(0, 1, lo)),
        (vec![vec![lo, -1, 3], vec![1, 3, hi]], Kind::Abs(0, 1)),
        (
            vec![vec![lo, hi], vec![lo, hi], vec![lo, 0, hi]],
            Kind::Mul(0, 1, 2),
        ),
        (vec![vec![hi], vec![lo, hi]], Kind::Neq(0, 1, lo)),
        (vec![vec![0, 1], vec![hi - 1, hi]], Kind::IsLeq(0, 1, hi)),
    ];
    for (doms, k) in cases {
        let (mut sm, mut st, ids) = store_of(&doms);
        let mut p = make(&k, &ids, &mut sm);
        // holds() would overflow on these values: only check that the
        // propagators do not panic (overflow checks are on in tests).
        let _ = p.propagate(&mut sm, &mut st);
    }
}

/// Root fix-point of `k` on `doms`: `None` on failure.
fn root(doms: &[Vec<i64>], k: &Kind) -> Option<Vec<Vec<i64>>> {
    let (mut sm, mut st, ids) = store_of(doms);
    let mut p = make(k, &ids, &mut sm);
    (p.propagate(&mut sm, &mut st) != PropagResult::Failure).then(|| doms_of(&st, &ids))
}

#[test]
fn lex_is_strict_when_the_suffix_cannot_be_smaller() {
    // [x0, 2] <=lex [y0, 0] needs x0 < y0.
    let doms = vec![vec![0, 1], vec![2], vec![0, 1], vec![0]];
    let k = Kind::Lex(vec![0, 1], vec![2, 3]);
    assert_eq!(
        root(&doms, &k),
        Some(vec![vec![0], vec![2], vec![1], vec![0]])
    );
    // [x0, 1] <=lex [y0, 1]: equal suffix allowed, x0 <= y0 only.
    let doms = vec![vec![0, 1], vec![1], vec![0, 1], vec![1]];
    assert_eq!(root(&doms, &k), Some(doms.clone()));
}

#[test]
fn clause_with_a_repeated_variable() {
    // OR(b, c, b) with c = 0: b = 1.
    let k = Kind::Or(vec![0, 1, 0]);
    assert_eq!(
        root(&[vec![0, 1], vec![0]], &k),
        Some(vec![vec![1], vec![0]])
    );
    let k = Kind::Or(vec![0, 0]);
    assert_eq!(root(&[vec![0, 1]], &k), Some(vec![vec![1]]));
}
