// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Propagators of the decision-tree model: ports of the CPMpy port's smoke
//! tests (`tests/unit/test_tree_propagators.py`, with OscaR's semantics
//! where they differ) and brute-force solution counts on both state
//! managers, with the default fix-point and AC-3.

use yanju_core::state::StateManager;
use yanju_core::{
    CopyingStateManager, Decision, DecisionKind, Domain, PropId, PropagResult, SearchControl,
    Solver, TrailingStateManager, VarId,
};
use yanju_mining::data::LabeledBinaryDb;
use yanju_mining::tree::{
    class_columns, AllDiffExcept0, CoverSizeSR, Dummy, DummyEnd, Minimum2, SplitPossible,
    SplitUseful,
};
use yanju_propagators::prop_fifo::PropFifo;

type TS = Solver<TrailingStateManager>;

fn var<S: StateManager>(s: &mut Solver<S>, lo: i64, hi: i64) -> VarId {
    s.add_int_var(Domain::from_range(lo, hi))
}

fn bounds<S: StateManager>(s: &Solver<S>, v: VarId) -> (i64, i64) {
    let x = s.store().get_int_var(v);
    (x.min(), x.max())
}

fn count_solutions<S: StateManager>(s: &mut Solver<S>) -> u64 {
    let r = s.solve_all_with(|_| SearchControl::Continue);
    r.stats.solutions_found
}

/// All transactions of class 1 (so the class-1 columns are the whole db).
fn positive_db(rows: Vec<Vec<u32>>, n_items: usize) -> LabeledBinaryDb {
    let n = rows.len();
    LabeledBinaryDb::new(rows, vec![1; n], Some(n_items)).unwrap()
}

const TINY: [&[u32]; 3] = [&[1, 2], &[2, 3], &[1, 3]];

fn tiny() -> LabeledBinaryDb {
    positive_db(TINY.iter().map(|r| r.to_vec()).collect(), 4)
}

// ---- CPMpy smoke-test ports ------------------------------------------------

#[test]
fn cover_size_sr_all_take_has_solutions() {
    let db = tiny();
    let mut s = TS::new();
    let take = vec![var(&mut s, 0, 3), var(&mut s, 0, 3)];
    let sup = var(&mut s, 0, 3);
    let p = CoverSizeSR::new(
        PropId(0),
        take,
        vec![],
        sup,
        class_columns(&db, 1),
        s.state_manager_mut(),
    )
    .unwrap();
    s.add_constraint(p);
    // Every pair of take values is a solution with sup = its cover size.
    assert_eq!(count_solutions(&mut s), 16);
}

#[test]
fn cover_size_sr_empty_paths_give_full_cover() {
    let db = tiny();
    let mut s = TS::new();
    let sup = var(&mut s, 0, 3);
    let p = CoverSizeSR::new(
        PropId(0),
        vec![],
        vec![],
        sup,
        class_columns(&db, 1),
        s.state_manager_mut(),
    )
    .unwrap();
    s.add_constraint(p);
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, sup), (3, 3));
}

#[test]
fn dummy_parent_zero_forces_children_zero() {
    let mut s = TS::new();
    let (dp, dl, dr) = (var(&mut s, 0, 0), var(&mut s, 0, 1), var(&mut s, 0, 1));
    let (sl, sr) = (var(&mut s, 1, 10), var(&mut s, 1, 10));
    s.add_constraint(Dummy::new(PropId(0), dp, dl, dr, sl, sr));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, dl), (0, 0));
    assert_eq!(bounds(&s, dr), (0, 0));
}

#[test]
fn dummy_parent_split_forces_non_empty_children() {
    let mut s = TS::new();
    let (dp, dl, dr) = (var(&mut s, 1, 1), var(&mut s, 0, 1), var(&mut s, 0, 1));
    let (sl, sr) = (var(&mut s, 0, 10), var(&mut s, 0, 10));
    s.add_constraint(Dummy::new(PropId(0), dp, dl, dr, sl, sr));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, sl), (1, 10));
    assert_eq!(bounds(&s, sr), (1, 10));
    assert_eq!(bounds(&s, dl), (0, 1));
}

#[test]
fn dummy_end_parent_split_forces_non_empty_leaves() {
    let mut s = TS::new();
    let dp = var(&mut s, 1, 1);
    let (sl, sr) = (var(&mut s, 0, 5), var(&mut s, 0, 5));
    s.add_constraint(DummyEnd::new(PropId(0), dp, sl, sr));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, sl), (1, 5));
    assert_eq!(bounds(&s, sr), (1, 5));
    // Undecided parent: nothing.
    let mut s = TS::new();
    let dp = var(&mut s, 0, 1);
    let (sl, sr) = (var(&mut s, 0, 5), var(&mut s, 0, 5));
    s.add_constraint(DummyEnd::new(PropId(0), dp, sl, sr));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, sl), (0, 5));
}

#[test]
fn split_impossible_if_sum_too_small() {
    let mut s = TS::new();
    let d = var(&mut s, 0, 1);
    let (p, m, sum) = (var(&mut s, 1, 10), var(&mut s, 1, 10), var(&mut s, 0, 4));
    s.add_constraint(SplitPossible::new(PropId(0), d, p, m, sum, 3));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, d), (0, 0));
}

#[test]
fn split_forced_enforces_sum_lower_bound() {
    let mut s = TS::new();
    let d = var(&mut s, 1, 1);
    let (p, m, sum) = (var(&mut s, 1, 10), var(&mut s, 1, 10), var(&mut s, 0, 20));
    s.add_constraint(SplitPossible::new(PropId(0), d, p, m, sum, 2));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, sum), (4, 20));
}

#[test]
fn split_possible_pure_node_does_not_split() {
    let mut s = TS::new();
    let d = var(&mut s, 0, 3);
    let (p, m, sum) = (var(&mut s, 0, 0), var(&mut s, 0, 10), var(&mut s, 0, 20));
    s.add_constraint(SplitPossible::new(PropId(0), d, p, m, sum, 1));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, d), (0, 0));
    // A pure node forced to split fails.
    let mut s = TS::new();
    let d = var(&mut s, 1, 3);
    let (p, m, sum) = (var(&mut s, 0, 10), var(&mut s, 0, 0), var(&mut s, 0, 20));
    s.add_constraint(SplitPossible::new(PropId(0), d, p, m, sum, 1));
    assert_eq!(s.propagate(), PropagResult::Failure);
}

/// The CPMpy port asserts `mini_sum > error_ub` here; OscaR's
/// `CstSplitUseful` enforces `miniSum < min(countP, countM)` (a split must
/// improve on the leaf), which is what is ported.
#[test]
fn split_useful_decision_bounds_the_error() {
    let mut s = TS::new();
    let d = var(&mut s, 1, 1);
    let (ms, p, m) = (var(&mut s, 0, 10), var(&mut s, 5, 10), var(&mut s, 5, 8));
    s.add_constraint(SplitUseful::new(PropId(0), d, ms, p, m));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, ms), (0, 7));
    // And the counts above the error.
    let mut s = TS::new();
    let d = var(&mut s, 1, 1);
    let (ms, p, m) = (var(&mut s, 3, 10), var(&mut s, 0, 10), var(&mut s, 0, 8));
    s.add_constraint(SplitUseful::new(PropId(0), d, ms, p, m));
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert_eq!(bounds(&s, p), (4, 10));
    assert_eq!(bounds(&s, m), (4, 8));
}

/// The CPMpy port expects infeasibility here (`mini_sum <= error_ub`); with
/// OscaR's semantics it is infeasible only when no count can exceed the error.
#[test]
fn split_useful_infeasible_when_no_improvement_possible() {
    let mut s = TS::new();
    let d = var(&mut s, 1, 1);
    let (ms, p, m) = (var(&mut s, 5, 5), var(&mut s, 1, 5), var(&mut s, 1, 5));
    s.add_constraint(SplitUseful::new(PropId(0), d, ms, p, m));
    assert_eq!(s.propagate(), PropagResult::Failure);
    // A node that may not split is unconstrained.
    let mut s = TS::new();
    let d = var(&mut s, 0, 1);
    let (ms, p, m) = (var(&mut s, 5, 5), var(&mut s, 1, 5), var(&mut s, 1, 5));
    s.add_constraint(SplitUseful::new(PropId(0), d, ms, p, m));
    assert_ne!(s.propagate(), PropagResult::Failure);
}

// ---- Brute-force solution counts ------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Number of `(take, reject)` value tuples (values `0..n_items`) whose
/// cover in `db` lies in `lo..=hi`.
fn brute_cover_count(db: &LabeledBinaryDb, nt: usize, nr: usize, lo: usize, hi: usize) -> u64 {
    let n_items = db.n_items();
    let k = nt + nr;
    let mut vals = vec![0usize; k];
    let mut count = 0;
    loop {
        let cover = db
            .rows()
            .iter()
            .filter(|r| {
                vals[..nt]
                    .iter()
                    .all(|&v| v != 0 && r.contains(&(v as u32)))
                    && vals[nt..]
                        .iter()
                        .all(|&v| v == 0 || !r.contains(&(v as u32)))
            })
            .count();
        if (lo..=hi).contains(&cover) {
            count += 1;
        }
        // Next tuple.
        let mut i = 0;
        loop {
            if i == k {
                return count;
            }
            vals[i] += 1;
            if vals[i] < n_items {
                break;
            }
            vals[i] = 0;
            i += 1;
        }
    }
}

fn cover_size_case<S: StateManager + Default>(
    db: &LabeledBinaryDb,
    nt: usize,
    nr: usize,
    lo: usize,
    hi: usize,
    ac3: bool,
) -> u64 {
    let mut s = Solver::<S>::new();
    if ac3 {
        s.add_property(PropFifo::new());
    }
    let top = db.n_items() as i64 - 1;
    let take: Vec<VarId> = (0..nt).map(|_| var(&mut s, 0, top)).collect();
    let reject: Vec<VarId> = (0..nr).map(|_| var(&mut s, 0, top)).collect();
    let sup = var(&mut s, lo as i64, hi as i64);
    let p = CoverSizeSR::new(
        PropId(0),
        take,
        reject,
        sup,
        class_columns(db, 1),
        s.state_manager_mut(),
    )
    .unwrap();
    s.add_constraint(p);
    count_solutions(&mut s)
}

#[test]
fn cover_size_sr_solution_counts_match_brute_force() {
    let mut rng = Rng(0xDEC1_5104);
    for case in 0..40 {
        let n_feat = 1 + rng.below(4) as u32;
        let n_rows = 1 + rng.below(12) as usize;
        let rows: Vec<Vec<u32>> = (0..n_rows)
            .map(|_| (1..=n_feat).filter(|_| rng.below(2) == 0).collect())
            .collect();
        let db = positive_db(rows, n_feat as usize + 1);
        let nt = rng.below(3) as usize;
        let nr = rng.below(3) as usize;
        let lo = rng.below(n_rows as u64 + 1) as usize;
        let hi = lo + rng.below((n_rows - lo) as u64 + 1) as usize;
        let expected = brute_cover_count(&db, nt, nr, lo, hi);
        let ac3 = case % 2 == 0;
        assert_eq!(
            cover_size_case::<TrailingStateManager>(&db, nt, nr, lo, hi, ac3),
            expected,
            "trailing case {case}: {:?} nt {nt} nr {nr} sup {lo}..={hi}",
            db.rows()
        );
        assert_eq!(
            cover_size_case::<CopyingStateManager>(&db, nt, nr, lo, hi, !ac3),
            expected,
            "copying case {case}"
        );
    }
}

#[test]
fn cover_size_sr_push_pop_restores_cover() {
    let db = tiny();
    let mut s = TS::new();
    let t = var(&mut s, 0, 3);
    let r = var(&mut s, 0, 3);
    let sup = var(&mut s, 0, 3);
    let p = CoverSizeSR::new(
        PropId(0),
        vec![t],
        vec![r],
        sup,
        class_columns(&db, 1),
        s.state_manager_mut(),
    )
    .unwrap();
    s.add_constraint(p);
    assert_ne!(s.propagate(), PropagResult::Failure);
    let assign = |v, x| Decision {
        var_id: v,
        value: x,
        kind: DecisionKind::Assign,
    };
    for (tv, rv, expected) in [(1, 2, 1), (2, 3, 1), (1, 0, 2), (0, 1, 0), (3, 3, 0)] {
        s.push_node();
        let ok = s.apply(&assign(t, tv)) != PropagResult::Failure
            && s.apply(&assign(r, rv)) != PropagResult::Failure
            && s.propagate() != PropagResult::Failure;
        assert!(ok, "t={tv} r={rv}");
        assert_eq!(bounds(&s, sup), (expected, expected), "t={tv} r={rv}");
        s.pop_node();
        assert_eq!(bounds(&s, sup), (0, 3));
    }
    // sup >= 2 prunes take = 0 (it empties the cover).
    s.push_node();
    let (sm, store) = s.parts_mut();
    assert_ne!(
        store.get_int_var_mut(sup).update_min(2, sm),
        PropagResult::Failure
    );
    assert_ne!(s.propagate(), PropagResult::Failure);
    assert!(!s.store().get_int_var(t).contains(0));
    s.pop_node();
    assert!(s.store().get_int_var(t).contains(0));
}

fn small_count<S: StateManager + Default>(build: impl Fn(&mut Solver<S>) -> u64) -> u64 {
    let mut s = Solver::<S>::new();
    build(&mut s)
}

#[test]
fn minimum2_and_all_diff_except0_counts() {
    // z = min(x, y) over x, y in 0..=3, z in 1..=2: tuples with min in {1, 2}.
    let expected_min = (0..=3i64)
        .flat_map(|x| (0..=3i64).map(move |y| x.min(y)))
        .filter(|z| (1..=2).contains(z))
        .count() as u64;
    let build_min = |s: &mut Solver<TrailingStateManager>| {
        let (x, y, z) = (var(s, 0, 3), var(s, 0, 3), var(s, 1, 2));
        s.add_constraint(Minimum2::new(PropId(0), x, y, z));
        count_solutions(s)
    };
    assert_eq!(small_count(build_min), expected_min);
    let build_min_c = |s: &mut Solver<CopyingStateManager>| {
        s.add_property(PropFifo::new());
        let (x, y, z) = (var(s, 0, 3), var(s, 2, 5), var(s, 0, 9));
        s.add_constraint(Minimum2::new(PropId(0), x, y, z));
        count_solutions(s)
    };
    assert_eq!(small_count(build_min_c), 16);
    // Distinct non-zero values among 3 variables in 0..=3.
    let expected_ad = (0..64u32)
        .filter(|k| {
            let v = [k % 4, (k / 4) % 4, k / 16];
            (0..3).all(|i| (0..3).all(|j| i == j || v[i] == 0 || v[i] != v[j]))
        })
        .count() as u64;
    let build_ad = |s: &mut Solver<TrailingStateManager>| {
        let vars = vec![var(s, 0, 3), var(s, 0, 3), var(s, 0, 3)];
        s.add_constraint(AllDiffExcept0::new(PropId(0), vars));
        count_solutions(s)
    };
    assert_eq!(small_count(build_ad), expected_ad);
}

#[test]
fn tree_propagators_declare_honest_flags() {
    use yanju_core::Propagator;
    let mut s = TS::new();
    let v: Vec<VarId> = (0..5).map(|_| var(&mut s, 0, 3)).collect();
    let db = tiny();
    let c: CoverSizeSR<TrailingStateManager> = CoverSizeSR::new(
        PropId(0),
        vec![v[0]],
        vec![v[1]],
        v[2],
        class_columns(&db, 1),
        s.state_manager_mut(),
    )
    .unwrap();
    assert!(!c.is_idempotent() && !c.is_stateless());
    assert_eq!(c.scope(), &[v[0], v[1], v[2]]);
    let sp: SplitPossible<TrailingStateManager> =
        SplitPossible::new(PropId(1), v[0], v[1], v[2], v[3], 2);
    assert!(sp.is_idempotent() && sp.is_stateless() && sp.scope().len() == 4);
    let su: SplitUseful<TrailingStateManager> = SplitUseful::new(PropId(2), v[0], v[1], v[2], v[3]);
    assert!(su.is_idempotent() && su.is_stateless() && su.scope().len() == 4);
    let d: Dummy<TrailingStateManager> = Dummy::new(PropId(3), v[0], v[1], v[2], v[3], v[4]);
    assert_eq!(d.scope().len(), 5);
    let de: DummyEnd<TrailingStateManager> = DummyEnd::new(PropId(4), v[0], v[1], v[2]);
    assert_eq!(de.scope().len(), 3);
    // Column 0 must be empty (epsilon).
    let mut bad: Vec<_> = class_columns(&db, 1).to_vec();
    bad.swap(0, 1);
    assert!(CoverSizeSR::new(
        PropId(5),
        vec![],
        vec![],
        v[0],
        bad.into(),
        s.state_manager_mut()
    )
    .is_err());
}
