// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! yanju-propagators: propagation engines (`PropFifo`, `VarFifoStamped`,
//! `PropCounterLifo`, `PropCyclicSweep`), textbook binary arc consistency
//! (`binary`), the arc-oriented engine `ArcNetwork`, textbook n-ary
//! generalised arc consistency (`nary`) and built-in global constraints.
//! See specs.md § Feature 2: Pluggable Propagation.

pub mod arc_network;
pub mod arith;
pub mod automaton;
pub mod binary;
pub mod bitset;
#[cfg(test)]
mod circuit_tests;
pub mod constraints;
#[cfg(test)]
mod interrupt_tests;
pub mod lex;
pub mod logic;
pub mod nary;
pub mod packing;
pub mod prop_counter_lifo;
pub mod prop_cyclic_sweep;
pub mod prop_fifo;
mod regin;
#[cfg(test)]
mod regin_tests;
pub mod regular;
pub mod reif;
mod sched;
pub mod seqvar;
pub mod structure;
pub mod table;
#[cfg(test)]
mod test_util;
pub mod unary;
mod util;
pub mod var_fifo_stamped;

pub use arc_network::{ArcCounters, ArcNetwork};
pub use arith::{Absolute, Equal, LessOrEqual, Maximum, Minimum, Mul, NotEqual};
pub use automaton::{Automaton, Regular};
pub use bitset::{dense_mode, set_dense_mode, BitSet, ReversibleSparseBitSet};
pub use constraints::{
    AllDiffLevel, AllDifferent, Among, Circuit, Cumulative, Element, Gcc, Sequence, Sum,
    WeightedSum,
};
pub use lex::{lex_filter, LexLessBool};
pub use logic::{IsEqual, IsEqualVar, IsLessOrEqual, IsLessOrEqualVar, IsOr, Or};
pub use packing::BinPacking;
pub use prop_counter_lifo::PropCounterLifo;
pub use prop_cyclic_sweep::PropCyclicSweep;
pub use prop_fifo::PropFifo;
// `Regular` at the root is the automaton one (the general form); the DFA
// propagator used by the pattern-variable symbol view is `regular::Regular`.
pub use regular::RegularDfa;
pub use reif::{BoolSumReif, ImplyEq, Reif};
pub use structure::{Inverse, LexLeq};
pub use table::{element_2d, NegativeTable, Table};
pub use unary::Unary;
pub use var_fifo_stamped::VarFifoStamped;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    use yanju_core::{
        domain::PropagResult,
        state::TrailingStateManager,
        variables::{PropId, VariableStore},
        ConsistencyAlgorithm, Propagator,
    };

    type SM = TrailingStateManager;

    /// No-op propagator that fails while `fail` is set.
    struct Toggle {
        id: u32,
        fail: Arc<AtomicBool>,
    }
    impl Propagator<SM> for Toggle {
        fn propagate(&mut self, _: &mut SM, _: &mut VariableStore<SM>) -> PropagResult {
            if self.fail.load(Ordering::Relaxed) {
                PropagResult::Failure
            } else {
                PropagResult::NoChange
            }
        }
        fn name(&self) -> &'static str {
            "Toggle"
        }
        fn id(&self) -> PropId {
            PropId(self.id)
        }
        fn is_idempotent(&self) -> bool {
            true
        }
    }

    fn check_last_failure(mut algo: impl ConsistencyAlgorithm<SM>) {
        let fail = Arc::new(AtomicBool::new(true));
        algo.add_propagator(Box::new(Toggle {
            id: 5,
            fail: Arc::new(AtomicBool::new(false)),
        }));
        algo.add_propagator(Box::new(Toggle {
            id: 7,
            fail: Arc::clone(&fail),
        }));
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        assert_eq!(algo.last_failure(), None);
        assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Failure);
        assert_eq!(algo.last_failure(), Some(PropId(7)));
        // Reset at the start of the next fix-point.
        fail.store(false, Ordering::Relaxed);
        assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
        assert_eq!(algo.last_failure(), None);
    }

    #[test]
    fn test_last_failure_reported_by_all_ac_algorithms() {
        check_last_failure(PropFifo::<SM>::new());
        check_last_failure(VarFifoStamped::<SM>::new());
        check_last_failure(PropCounterLifo::<SM>::new());
        check_last_failure(PropCyclicSweep::<SM>::new());
    }

    #[test]
    fn test_all_ac_algorithms_and_default_fix_point_agree_on_random_models() {
        // Deterministic seeds; every model is checked at the root fix-point and
        // over a full enumeration (same node count, same solutions).
        let consistent = test_util::cross_check(10_000, 400);
        assert!(consistent > 50, "too few consistent models: {consistent}");
    }

    /// Writes seq var 0 (whose id aliases int var 0): `fix_first` fixes
    /// position 0, `follow` then removes possible position 2. The change is
    /// invisible to the int-var signatures, so the fallback must wake `follow`.
    #[test]
    fn test_ac_algorithms_wake_on_changes_outside_int_vars() {
        use yanju_core::{domain::Domain, variables::VarId};
        struct FixFirst;
        impl Propagator<SM> for FixFirst {
            fn propagate(&mut self, sm: &mut SM, st: &mut VariableStore<SM>) -> PropagResult {
                let s = st.get_seq_var_mut(VarId(0));
                if s.possible().contains(0) {
                    s.fix_position(0, 0, sm)
                } else {
                    PropagResult::NoChange
                }
            }
            fn name(&self) -> &'static str {
                "FixFirst"
            }
            fn id(&self) -> PropId {
                PropId(0)
            }
            fn is_idempotent(&self) -> bool {
                true
            }
            fn scope(&self) -> &[VarId] {
                &[VarId(0)]
            }
        }
        struct Follow;
        impl Propagator<SM> for Follow {
            fn propagate(&mut self, sm: &mut SM, st: &mut VariableStore<SM>) -> PropagResult {
                let s = st.get_seq_var_mut(VarId(0));
                if s.fixed_positions().contains(0) {
                    s.remove_possible(2, sm)
                } else {
                    PropagResult::NoChange
                }
            }
            fn name(&self) -> &'static str {
                "Follow"
            }
            fn id(&self) -> PropId {
                PropId(1)
            }
            fn is_idempotent(&self) -> bool {
                true
            }
            fn scope(&self) -> &[VarId] {
                &[VarId(0)]
            }
        }
        fn run(mut algo: impl ConsistencyAlgorithm<SM>, with_int_var: bool) {
            let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
            if with_int_var {
                st.add_int_var(Domain::from_range(0, 3));
            }
            st.add_seq_var(3);
            algo.add_propagator(Box::new(Follow));
            algo.add_propagator(Box::new(FixFirst));
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Changed);
            let possible: Vec<i64> = st.get_seq_var(VarId(0)).possible().iter().collect();
            assert_eq!(possible, [1], "with_int_var = {with_int_var}");
        }
        for with_int_var in [false, true] {
            run(PropFifo::<SM>::new(), with_int_var);
            run(VarFifoStamped::<SM>::new(), with_int_var);
            run(PropCounterLifo::<SM>::new(), with_int_var);
            run(PropCyclicSweep::<SM>::new(), with_int_var);
        }
    }

    /// A non-idempotent propagator is re-revised for its own changes until
    /// its fix-point; an idempotent one is not.
    #[test]
    fn test_ac_algorithms_requeue_non_idempotent_reviser() {
        use test_util::{root_fix_point, Con, Model};
        use yanju_core::variables::VarId;
        let model = Model {
            doms: vec![(0..8).collect(), (0..8).collect()],
            cons: vec![Con::Lt(VarId(0), VarId(1), true, true)],
        };
        let expected = Some(vec![(0..7).collect(), (1..8).collect()]);
        assert_eq!(root_fix_point(&model, PropFifo::<SM>::new()), expected);
        assert_eq!(
            root_fix_point(&model, VarFifoStamped::<SM>::new()),
            expected
        );
        assert_eq!(
            root_fix_point(&model, PropCounterLifo::<SM>::new()),
            expected
        );
        assert_eq!(
            root_fix_point(&model, PropCyclicSweep::<SM>::new()),
            expected
        );
    }
}

#[cfg(test)]
mod stamp_entry_tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use yanju_core::{
        domain::{Domain, PropagResult},
        state::{StateManager, TrailingStateManager},
        variables::{PropId, VarId, VariableStore},
        ConsistencyAlgorithm, Propagator,
    };

    type SM = TrailingStateManager;

    type MakeAlgo = fn() -> Box<dyn ConsistencyAlgorithm<SM>>;

    fn algos() -> [MakeAlgo; 4] {
        [
            || Box::new(PropFifo::<SM>::new()),
            || Box::new(VarFifoStamped::<SM>::new()),
            || Box::new(PropCounterLifo::<SM>::new()),
            || Box::new(PropCyclicSweep::<SM>::new()),
        ]
    }

    #[test]
    fn test_incremental_fix_points_match_scratch_on_random_walks() {
        for make in algos() {
            assert!(test_util::random_walk(0, 300, 60, make) > 1000);
        }
    }

    /// Same walks with Discrete domains in the long-lived store (compared
    /// against from-scratch fix-points on default-storage copies).
    #[test]
    fn test_incremental_fix_points_on_discrete_domains_match_scratch() {
        for make in algos() {
            let n =
                test_util::random_walk_with(0, 150, 60, make, yanju_core::DomainStorage::Discrete);
            assert!(n > 500, "{n}");
        }
    }

    /// Every built-in propagator under every AC-x: forced Bitset and forced
    /// Discrete storage give the same root domains, node counts and solutions.
    #[test]
    fn test_bitset_and_discrete_storages_agree_on_random_models() {
        let consistent = test_util::cross_check_storage(20_000, 300);
        assert!(consistent > 40, "too few consistent models: {consistent}");
    }

    /// Models whose domains mix small values with values near ±2^40, 10^12
    /// and the i64 limits (Discrete storage): every algorithm enumerates
    /// exactly the brute-force solutions (no lost or spurious solution).
    #[test]
    fn test_wide_sparse_models_match_brute_force() {
        let sat = test_util::wide_oracle_check(0, 400);
        assert!(sat > 40, "too few satisfiable models: {sat}");
    }

    /// `x != y` (scoped), counting its revisions; `stateless` is configurable.
    struct Neq {
        xy: [VarId; 2],
        calls: Arc<AtomicUsize>,
        stateless: bool,
    }
    impl Propagator<SM> for Neq {
        fn propagate(&mut self, sm: &mut SM, st: &mut VariableStore<SM>) -> PropagResult {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut res = PropagResult::NoChange;
            for (a, b) in [(0, 1), (1, 0)] {
                if st.get_int_var(self.xy[a]).domain().is_fixed() {
                    let v = st.get_int_var(self.xy[a]).min();
                    res = res.combine(st.get_int_var_mut(self.xy[b]).remove(v, sm));
                    if res == PropagResult::Failure {
                        return res;
                    }
                }
            }
            res
        }
        fn name(&self) -> &'static str {
            "Neq"
        }
        fn id(&self) -> PropId {
            PropId(0)
        }
        fn scope(&self) -> &[VarId] {
            &self.xy
        }
        fn is_stateless(&self) -> bool {
            self.stateless
        }
    }

    /// The dangerous case for a "parent was at a fix-point" argument: the
    /// first fix-point runs inside a pushed level; after `pop()` the root
    /// domains were never propagated. Restores bump stamps, so the next
    /// fix-point still revises the constraint.
    #[test]
    fn test_fix_point_after_pop_to_never_propagated_level() {
        for make in algos() {
            let mut algo = make();
            let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
            let x = st.add_int_var(Domain::from_values(&[1]));
            let y = st.add_int_var(Domain::from_range(1, 3));
            let calls = Arc::new(AtomicUsize::new(0));
            algo.add_propagator(Box::new(Neq {
                xy: [x, y],
                calls: Arc::clone(&calls),
                stateless: true,
            }));
            sm.push();
            let _ = st.get_int_var_mut(y).remove(1, &mut sm);
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            sm.pop();
            assert!(st.get_int_var(y).contains(1));
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Changed);
            assert!(!st.get_int_var(y).contains(1));
        }
    }

    /// Stateless propagators whose scope did not change are skipped; stateful
    /// ones and changes through `domain_mut` are always seen.
    #[test]
    fn test_fix_point_entry_skips_only_unchanged_stateless_scopes() {
        for make in algos() {
            let mut algo = make();
            let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
            let v: Vec<VarId> = (0..4)
                .map(|_| st.add_int_var(Domain::from_range(0, 3)))
                .collect();
            let (pure, stateful) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            algo.add_propagator(Box::new(Neq {
                xy: [v[0], v[1]],
                calls: Arc::clone(&pure),
                stateless: true,
            }));
            algo.add_propagator(Box::new(Neq {
                xy: [v[2], v[3]],
                calls: Arc::clone(&stateful),
                stateless: false,
            }));
            let counts = || {
                (
                    pure.load(Ordering::Relaxed),
                    stateful.load(Ordering::Relaxed),
                )
            };
            // First fix-point: everything (post-time check).
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            assert_eq!(counts(), (1, 1));
            // Nothing changed: only the stateful one.
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            assert_eq!(counts(), (1, 2));
            // A change outside the pure scope.
            sm.push();
            let _ = st.get_int_var_mut(v[2]).remove(3, &mut sm);
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            assert_eq!(counts(), (1, 3));
            // A change inside it.
            let _ = st.get_int_var_mut(v[0]).assign(2, &mut sm);
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Changed);
            assert!(!st.get_int_var(v[1]).contains(2));
            assert!(counts().0 > 1);
            let c = counts().0;
            // pop restores v0/v1: the pure one is revised again.
            sm.pop();
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            assert!(counts().0 > c);
            let c = counts().0;
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            assert_eq!(counts().0, c);
            // Untrailed model edit at level 0 after a fix-point is seen.
            st.get_int_var_mut(v[1]).domain_mut().assign(1);
            st.get_int_var_mut(v[0]).domain_mut().remove(0);
            *st.get_int_var_mut(v[0]).domain_mut() = Domain::from_range(1, 2);
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Changed);
            assert_eq!(
                st.get_int_var(v[0]).domain().iter().collect::<Vec<_>>(),
                [2]
            );
            assert!(counts().0 > c);
            let c = counts().0;
            // A propagator added later is revised by the next fix-point.
            let late = Arc::new(AtomicUsize::new(0));
            algo.add_propagator(Box::new(Neq {
                xy: [v[0], v[1]],
                calls: Arc::clone(&late),
                stateless: true,
            }));
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            assert_eq!(late.load(Ordering::Relaxed), 1);
            assert_eq!(counts().0, c);
        }
    }

    /// After a failing fix-point (no commit) and the `pop()` that follows,
    /// propagators touched by the failed propagation are revised again.
    #[test]
    fn test_fix_point_after_failure_and_pop() {
        for make in algos() {
            let mut algo = make();
            let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
            let x = st.add_int_var(Domain::from_range(1, 2));
            let y = st.add_int_var(Domain::from_range(1, 2));
            let z = st.add_int_var(Domain::from_range(1, 2));
            for xy in [[x, y], [y, z], [x, z]] {
                algo.add_propagator(Box::new(Neq {
                    xy,
                    calls: Arc::new(AtomicUsize::new(0)),
                    stateless: true,
                }));
            }
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            sm.push();
            let _ = st.get_int_var_mut(x).assign(1, &mut sm);
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Failure);
            sm.pop();
            sm.push();
            let _ = st.get_int_var_mut(x).remove(1, &mut sm);
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::Failure);
            sm.pop();
            assert_eq!(algo.fix_point(&mut sm, &mut st), PropagResult::NoChange);
            assert_eq!(st.get_int_var(x).domain().size(), 2);
        }
    }
}
