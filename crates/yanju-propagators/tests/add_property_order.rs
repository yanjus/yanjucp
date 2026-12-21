// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! `Solver::add_property` after `add_constraint` must move the posted
//! propagators to the new algorithm, in release builds too: dropping them
//! would, e.g., report an unsatisfiable model as solved.

use yanju_core::{
    domain::Domain,
    solver::{SolveStatus, Solver},
    state::TrailingStateManager,
    variables::{PropId, VarId, VariableStore},
    ConsistencyAlgorithm, PropagResult, Propagator,
};
use yanju_propagators::{AllDifferent, PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped};

type SM = TrailingStateManager;
type SetAlgo = Box<dyn Fn(&mut Solver<SM>)>;

/// Pigeonhole n+1 → n with value-elimination AllDifferent: unsatisfiable,
/// but only provable by search.
fn pigeonhole(s: &mut Solver<SM>, n: i64) {
    let vars: Vec<VarId> = (0..=n)
        .map(|_| s.add_int_var(Domain::from_range(0, n - 1)))
        .collect();
    s.add_constraint(AllDifferent::new(PropId(0), vars));
}

fn reference(n: i64) -> (SolveStatus, u64) {
    let mut s = Solver::<SM>::new();
    s.add_property(PropFifo::<SM>::new());
    pigeonhole(&mut s, n);
    let r = s.solve();
    (r.status, r.stats.nodes)
}

#[test]
fn test_add_property_after_constraints_keeps_them() {
    let (status, nodes) = reference(6);
    assert_eq!(status, SolveStatus::Unsat);
    let algos: Vec<SetAlgo> = vec![
        Box::new(|s| s.add_property(PropFifo::<SM>::new())),
        Box::new(|s| s.add_property(PropCounterLifo::<SM>::new())),
        Box::new(|s| s.add_property(PropCyclicSweep::<SM>::new())),
        Box::new(|s| s.add_property(VarFifoStamped::<SM>::new())),
    ];
    for set in &algos {
        // Posted under the default fix-point (`QueueFixPoint`), then switched.
        let mut s = Solver::<SM>::new();
        pigeonhole(&mut s, 6);
        set(&mut s);
        let r = s.solve();
        assert_eq!(r.status, SolveStatus::Unsat, "constraints were dropped");
        assert_eq!(r.stats.nodes, nodes);
    }
    // Switching twice (AC-3 → AC-6 → AC-2001) keeps them too.
    let mut s = Solver::<SM>::new();
    s.add_property(PropFifo::<SM>::new());
    pigeonhole(&mut s, 6);
    s.add_property(PropCyclicSweep::<SM>::new());
    s.add_property(VarFifoStamped::<SM>::new());
    assert_eq!(s.solve().status, SolveStatus::Unsat);
}

/// A third-party algorithm that keeps the default `take_propagators` (None).
struct Opaque(Vec<Box<dyn Propagator<SM>>>);

impl ConsistencyAlgorithm<SM> for Opaque {
    fn add_propagator(&mut self, p: Box<dyn Propagator<SM>>) {
        self.0.push(p);
    }
    fn fix_point(&mut self, sm: &mut SM, store: &mut VariableStore<SM>) -> PropagResult {
        for p in &mut self.0 {
            if p.propagate(sm, store) == PropagResult::Failure {
                return PropagResult::Failure;
            }
        }
        PropagResult::NoChange
    }
}

#[test]
#[should_panic(expected = "cannot hand back")]
fn test_add_property_panics_when_constraints_cannot_be_moved() {
    // Holds in release builds too: never a silent drop.
    let mut s = Solver::<SM>::new();
    s.add_property(Opaque(Vec::new()));
    pigeonhole(&mut s, 3);
    s.add_property(PropFifo::<SM>::new());
}
