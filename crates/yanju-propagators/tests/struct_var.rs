// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! Structured variables (`yanju_core::StructVar`) end to end: decisions
//! (`Refine`/`Refute`), solution detection, and change-driven scheduling
//! between structured and integer variables under every consistency
//! algorithm and both state managers.

use std::any::Any;
use yanju_core::state::RevTriPartition;
use yanju_core::variables::{Variable, VariableStore};
use yanju_core::{
    BranchingHeuristic, CopyingStateManager, Decision, DecisionKind, Domain, PropId, PropagResult,
    Propagator, SearchControl, Solver, StateManager, StructVar, TrailingStateManager, VarId,
};
use yanju_propagators::{PropCounterLifo, PropCyclicSweep, PropFifo, VarFifoStamped};

/// A toy subset variable over `0..n`: op 0 = include(arg), refuted by
/// exclude(arg).
struct SubsetVar<S: StateManager> {
    part: RevTriPartition<S>,
    changes: u64,
}

impl<S: StateManager> SubsetVar<S> {
    fn include(&mut self, v: u32, sm: &mut S) -> PropagResult {
        if self.part.is_excluded(v) {
            self.changes += 1;
            return PropagResult::Failure;
        }
        if self.part.include(v, sm) {
            self.changes += 1;
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    fn exclude(&mut self, v: u32, sm: &mut S) -> PropagResult {
        if self.part.is_included(v) {
            self.changes += 1;
            return PropagResult::Failure;
        }
        if self.part.exclude(v, sm) {
            self.changes += 1;
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
}

impl<S: StateManager> StructVar<S> for SubsetVar<S> {
    fn kind(&self) -> &'static str {
        "subset"
    }
    fn is_fixed(&self) -> bool {
        self.part.n_possible() == 0
    }
    fn changes(&self) -> u64 {
        self.changes
    }
    fn apply(&mut self, op: u32, arg: i64, positive: bool, sm: &mut S) -> PropagResult {
        assert_eq!(op, 0);
        let v = arg as u32;
        if positive {
            self.include(v, sm)
        } else {
            self.exclude(v, sm)
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn subset<S: StateManager>(store: &mut VariableStore<S>, id: VarId) -> &mut SubsetVar<S> {
    store
        .struct_var_mut::<SubsetVar<S>>(id)
        .expect("a SubsetVar")
}

/// `card = |set|`, both directions (bounds).
struct Card {
    id: PropId,
    scope: [VarId; 2],
}

impl<S: StateManager> Propagator<S> for Card {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [set, card] = self.scope;
        let (inc, pos) = {
            let s = subset(store, set);
            (s.part.n_included() as i64, s.part.n_possible() as i64)
        };
        let mut changed = false;
        let c = store.get_int_var_mut(card);
        for r in [c.update_min(inc, sm), c.update_max(inc + pos, sm)] {
            match r {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => changed = true,
                PropagResult::NoChange => {}
            }
        }
        let (lo, hi) = (c.min(), c.max());
        let s = subset(store, set);
        if pos > 0 && hi == inc {
            s.part.exclude_all_possible(sm);
            s.changes += 1;
            changed = true;
        } else if pos > 0 && lo == inc + pos {
            s.part.include_all_possible(sm);
            s.changes += 1;
            changed = true;
        }
        if changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }
    fn name(&self) -> &'static str {
        "Card"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
}

/// Element 0 in the set forbids element 1 (only touches the set).
struct NotBoth {
    id: PropId,
    scope: [VarId; 1],
}

impl<S: StateManager> Propagator<S> for NotBoth {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let s = subset(store, self.scope[0]);
        if s.part.is_included(0) {
            return s.exclude(1, sm);
        }
        if s.part.is_included(1) {
            return s.exclude(0, sm);
        }
        PropagResult::NoChange
    }
    fn name(&self) -> &'static str {
        "NotBoth"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
    // A wrong claim on purpose: the scheduler must ignore it for a
    // structured scope (its changes are not covered by `VarStamp`s).
    fn is_stateless(&self) -> bool {
        true
    }
}

/// `y != 3` on an integer variable (stateless, integer scope only).
struct NotThree {
    id: PropId,
    scope: [VarId; 1],
}

impl<S: StateManager> Propagator<S> for NotThree {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        store.get_int_var_mut(self.scope[0]).remove(3, sm)
    }
    fn name(&self) -> &'static str {
        "NotThree"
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

/// Branch on the set first (include the smallest possible element), then on
/// the integer variables (min value).
struct SetFirst(VarId);

impl<S: StateManager> BranchingHeuristic<S> for SetFirst {
    fn next_decision(&mut self, vars: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let s = vars
            .struct_var::<SubsetVar<S>>(self.0)
            .expect("a SubsetVar");
        if let Some(&v) = s.part.possible().iter().min() {
            return Some(Decision {
                var_id: self.0,
                value: i64::from(v),
                kind: DecisionKind::Refine(0),
            });
        }
        vars.int_vars().find(|x| !x.is_fixed()).map(|x| Decision {
            var_id: x.id(),
            value: x.min(),
            kind: DecisionKind::Assign,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Algo {
    Default,
    PropFifo,
    VarFifoStamped,
    PropCounterLifo,
    PropCyclicSweep,
}

const N: u32 = 6;

/// Subsets of `0..N` with cardinality in `2..=4`, not 3, not containing both
/// 0 and 1, enumerated as (sorted members, card).
fn run<S: StateManager + Default>(algo: Algo) -> Vec<(Vec<u32>, i64)> {
    let mut s = Solver::<S>::new();
    match algo {
        Algo::Default => {}
        Algo::PropFifo => s.add_property(PropFifo::new()),
        Algo::VarFifoStamped => s.add_property(VarFifoStamped::new()),
        Algo::PropCounterLifo => s.add_property(PropCounterLifo::new()),
        Algo::PropCyclicSweep => s.add_property(PropCyclicSweep::new()),
    }
    let card = s.add_int_var(Domain::from_range(2, 4));
    let part = RevTriPartition::new(N as usize, s.state_manager_mut());
    let set = s
        .store_mut()
        .add_struct_var(Box::new(SubsetVar::<S> { part, changes: 0 }));
    assert!(set.is_structured() && !card.is_structured());
    s.add_constraint(Card {
        id: PropId(0),
        scope: [set, card],
    });
    s.add_constraint(NotBoth {
        id: PropId(1),
        scope: [set],
    });
    s.add_constraint(NotThree {
        id: PropId(2),
        scope: [card],
    });
    s.set_branching(SetFirst(set));
    let mut sols = Vec::new();
    s.solve_all_with(|store| {
        let v = store.struct_var::<SubsetVar<S>>(set).unwrap();
        assert!(v.is_fixed());
        let mut members = v.part.included().to_vec();
        members.sort_unstable();
        sols.push((members, store.get_int_var(card).min()));
        SearchControl::Continue
    });
    let n = sols.len();
    sols.sort();
    sols.dedup();
    assert_eq!(n, sols.len(), "a solution was enumerated twice");
    sols
}

fn brute_force() -> Vec<(Vec<u32>, i64)> {
    let mut out = Vec::new();
    for mask in 0u32..(1 << N) {
        let members: Vec<u32> = (0..N).filter(|b| mask & (1 << b) != 0).collect();
        let c = members.len() as i64;
        let both = members.contains(&0) && members.contains(&1);
        if (2..=4).contains(&c) && c != 3 && !both {
            out.push((members, c));
        }
    }
    out.sort();
    out
}

#[test]
fn struct_var_enumeration_matches_brute_force_everywhere() {
    let want = brute_force();
    assert!(!want.is_empty());
    for algo in [
        Algo::Default,
        Algo::PropFifo,
        Algo::VarFifoStamped,
        Algo::PropCounterLifo,
        Algo::PropCyclicSweep,
    ] {
        assert_eq!(run::<TrailingStateManager>(algo), want, "Trailing {algo:?}");
        assert_eq!(run::<CopyingStateManager>(algo), want, "Copying {algo:?}");
    }
}

#[test]
fn struct_var_ids_and_typed_access() {
    let mut s = Solver::<TrailingStateManager>::new();
    let x = s.add_int_var(Domain::from_range(0, 1));
    let part = RevTriPartition::new(3, s.state_manager_mut());
    let set = s
        .store_mut()
        .add_struct_var(Box::new(SubsetVar::<TrailingStateManager> {
            part,
            changes: 0,
        }));
    assert_eq!(x, VarId(0));
    assert_eq!(set, VarId::structured(0));
    assert_eq!(set.struct_index(), 0);
    assert_eq!(s.store().num_struct_vars(), 1);
    assert_eq!(s.store().struct_var_ids().collect::<Vec<_>>(), vec![set]);
    assert_eq!(s.store().struct_var_dyn(set).kind(), "subset");
    // Wrong type: `None`, not a panic.
    assert!(s.store().struct_var::<NotBothVar>(set).is_none());
    // The solution test covers structured variables: an unfixed set keeps
    // `all_fixed()` false even when every integer variable is fixed.
    let (sm, store) = s.parts_mut();
    assert_eq!(
        store.get_int_var_mut(x).assign(1, sm),
        PropagResult::Changed
    );
    assert!(!s.store().all_fixed());
}

/// A second structured type, for the failed downcast above.
struct NotBothVar;

impl<S: StateManager> StructVar<S> for NotBothVar {
    fn kind(&self) -> &'static str {
        "none"
    }
    fn is_fixed(&self) -> bool {
        true
    }
    fn changes(&self) -> u64 {
        0
    }
    fn apply(&mut self, _: u32, _: i64, _: bool, _: &mut S) -> PropagResult {
        PropagResult::NoChange
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
