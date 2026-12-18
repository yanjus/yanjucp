// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The incremental `WeightedSum` / `Sum` (reversible sum of the fixed terms,
//! three or more non-zero weights) reaches the same fix-point as the
//! stateless reference at every node of random walks (decisions, push /
//! pop), under both state managers.

use proptest::prelude::*;
use yanju_core::domain::Domain;
use yanju_core::solver::Solver;
use yanju_core::state::{CopyingStateManager, StateManager, TrailingStateManager};
use yanju_core::variables::{PropId, VarId};
use yanju_core::PropagResult;
use yanju_propagators::{Sum, WeightedSum};

#[derive(Clone, Debug)]
enum Step {
    Push,
    Pop,
    Min(usize, i64),
    Max(usize, i64),
    Assign(usize, i64),
    Remove(usize, i64),
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        3 => Just(Step::Push),
        2 => Just(Step::Pop),
        2 => (any::<usize>(), -12i64..12).prop_map(|(i, v)| Step::Min(i, v)),
        2 => (any::<usize>(), -12i64..12).prop_map(|(i, v)| Step::Max(i, v)),
        1 => (any::<usize>(), -12i64..12).prop_map(|(i, v)| Step::Assign(i, v)),
        2 => (any::<usize>(), -12i64..12).prop_map(|(i, v)| Step::Remove(i, v)),
    ]
}

type Doms = Vec<Vec<i64>>;

struct Model<S: StateManager> {
    s: Solver<S>,
    xs: Vec<VarId>,
}

impl<S: StateManager + Default> Model<S> {
    fn new(doms: &[Vec<i64>], w: &[i64], total: i64, kind: u8) -> Self {
        let mut s = Solver::<S>::new();
        let mut xs: Vec<VarId> = doms
            .iter()
            .map(|d| s.add_int_var(Domain::from_values(d)))
            .collect();
        // A repeated variable now and then.
        if w.len() > doms.len() {
            xs.push(xs[0]);
        }
        match kind {
            0 => s.add_constraint(WeightedSum::new(PropId(0), xs.clone(), w.to_vec(), total)),
            1 => s.add_constraint(WeightedSum::stateless(
                PropId(0),
                xs.clone(),
                w.to_vec(),
                total,
            )),
            2 => s.add_constraint(Sum::new(PropId(0), xs.clone(), total)),
            _ => s.add_constraint(WeightedSum::stateless(
                PropId(0),
                xs.clone(),
                vec![1; xs.len()],
                total,
            )),
        };
        Model { s, xs }
    }

    fn doms(&self) -> Doms {
        self.xs
            .iter()
            .map(|&x| self.s.store().get_int_var(x).domain().iter().collect())
            .collect()
    }

    fn apply(&mut self, st: &Step) -> Option<PropagResult> {
        let n = self.xs.len();
        let (sm, store) = self.s.parts_mut();
        let r = match *st {
            Step::Push | Step::Pop => return None,
            Step::Min(i, v) => store.get_int_var_mut(self.xs[i % n]).update_min(v, sm),
            Step::Max(i, v) => store.get_int_var_mut(self.xs[i % n]).update_max(v, sm),
            Step::Assign(i, v) => store.get_int_var_mut(self.xs[i % n]).assign(v, sm),
            Step::Remove(i, v) => store.get_int_var_mut(self.xs[i % n]).remove(v, sm),
        };
        Some(if r == PropagResult::Failure {
            r
        } else {
            self.s.propagate()
        })
    }
}

/// Run `inc` and `reference` in lockstep; their domains must agree.
fn lockstep<S: StateManager + Default>(
    doms: &[Vec<i64>],
    w: &[i64],
    total: i64,
    steps: &[Step],
    sum: bool,
) {
    let (ki, kr) = if sum { (2, 3) } else { (0, 1) };
    let mut a = Model::<S>::new(doms, w, total, ki);
    let mut b = Model::<S>::new(doms, w, total, kr);
    let (ra, rb) = (a.s.propagate(), b.s.propagate());
    assert_eq!(
        ra == PropagResult::Failure,
        rb == PropagResult::Failure,
        "root"
    );
    if ra == PropagResult::Failure {
        return;
    }
    assert_eq!(a.doms(), b.doms(), "root domains");
    let mut depth = 0;
    for (k, st) in steps.iter().enumerate() {
        match st {
            Step::Push => {
                a.s.push_node();
                b.s.push_node();
                depth += 1;
            }
            Step::Pop => {
                if depth > 0 {
                    a.s.pop_node();
                    b.s.pop_node();
                    depth -= 1;
                }
            }
            _ => {
                let (ra, rb) = (a.apply(st).unwrap(), b.apply(st).unwrap());
                assert_eq!(
                    ra == PropagResult::Failure,
                    rb == PropagResult::Failure,
                    "step {k} {st:?}"
                );
                if ra == PropagResult::Failure {
                    if depth == 0 {
                        return;
                    }
                    a.s.pop_node();
                    b.s.pop_node();
                    depth -= 1;
                }
            }
        }
        assert_eq!(a.doms(), b.doms(), "step {k} {st:?}");
    }
}

fn instance() -> impl Strategy<Value = (Doms, Vec<i64>, i64)> {
    (3usize..7).prop_flat_map(|n| {
        (
            proptest::collection::vec(
                prop_oneof![
                    (-6i64..6, 1i64..8).prop_map(|(lo, w)| (lo..lo + w).collect::<Vec<_>>()),
                    proptest::collection::btree_set(-8i64..8, 1..8)
                        .prop_map(|s| s.into_iter().collect()),
                ],
                n,
            ),
            // One extra weight: the first variable repeated.
            proptest::collection::vec(-3i64..=3, n..=n + 1),
            -15i64..15,
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1500))]
    #[test]
    fn incremental_matches_stateless((doms, w, total) in instance(), steps in proptest::collection::vec(step(), 1..60)) {
        lockstep::<TrailingStateManager>(&doms, &w, total, &steps, false);
        lockstep::<CopyingStateManager>(&doms, &w, total, &steps, false);
        lockstep::<TrailingStateManager>(&doms, &w, total, &steps, true);
    }
}

/// The NV itemset queries: `Σ c_i·x_i − cost = 0` over many 0/1 items.
#[test]
fn many_booleans_with_a_cost_variable() {
    let n = 80;
    let doms: Vec<Vec<i64>> = (0..n)
        .map(|_| vec![0, 1])
        .chain([(0..=200).collect()])
        .collect();
    let mut w: Vec<i64> = (0..n).map(|i| 1 + (i as i64 * 7) % 10).collect();
    w.push(-1);
    let steps: Vec<Step> = (0..n)
        .flat_map(|i| [Step::Push, Step::Assign(i, (i % 3 == 0) as i64)])
        .chain((0..n / 2).map(|_| Step::Pop))
        .chain((0..n).map(|i| Step::Assign(n - 1 - i, 0)))
        .collect();
    lockstep::<TrailingStateManager>(&doms, &w, 0, &steps, false);
}
