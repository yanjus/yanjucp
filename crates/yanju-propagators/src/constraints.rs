// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Built-in global constraints as Propagator implementations.
//! See specs.md § Feature 2 — Built-in global constraints.
//! Unit tests: #[cfg(test)] at bottom.

mod alldiff;
mod circuit;
mod counting;
mod cumulative;
mod element;
mod linear;
mod sequence;

pub use alldiff::{AllDiffLevel, AllDifferent};
pub use circuit::Circuit;
pub use counting::{Among, Gcc};
pub use cumulative::Cumulative;
pub use element::Element;
pub use linear::{Sum, WeightedSum};
pub use sequence::Sequence;

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{
        domain::{Domain, PropagResult},
        state::TrailingStateManager,
        variables::{PropId, VarId, Variable, VariableStore},
        Propagator,
    };

    type SM = TrailingStateManager;

    // --- AllDifferent ---

    #[test]
    fn test_all_different_on_distinct_singletons_returns_no_change() {
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_values(&[1]));
        let y = store.add_int_var(Domain::from_values(&[2]));
        let z = store.add_int_var(Domain::from_values(&[3]));
        let mut c = AllDifferent::new(PropId(0), vec![x, y, z]);
        let result = c.propagate(&mut sm, &mut store);
        assert_eq!(result, PropagResult::NoChange);
    }

    #[test]
    fn test_all_different_singleton_propagates_to_peers() {
        // x={1}, y={1,2,3} → after AllDifferent → y={2,3}
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_values(&[1]));
        let y = store.add_int_var(Domain::from_range(1, 3));
        let mut c = AllDifferent::new(PropId(0), vec![x, y]);
        let result = c.propagate(&mut sm, &mut store);
        assert_eq!(result, PropagResult::Changed);
        assert!(!store.get_int_var(y).contains(1));
        assert_eq!(store.get_int_var(y).size(), 2);
    }

    #[test]
    fn test_all_different_all_singletons_same_value_returns_failure() {
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_values(&[5]));
        let y = store.add_int_var(Domain::from_values(&[5]));
        let mut c = AllDifferent::new(PropId(0), vec![x, y]);
        let result = c.propagate(&mut sm, &mut store);
        assert_eq!(result, PropagResult::Failure);
    }

    #[test]
    fn test_all_different_on_non_overlapping_ranges_returns_no_change() {
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(1, 3));
        let y = store.add_int_var(Domain::from_range(4, 6));
        let mut c = AllDifferent::new(PropId(0), vec![x, y]);
        let result = c.propagate(&mut sm, &mut store);
        assert_ne!(result, PropagResult::Failure);
    }

    // --- Sum ---

    #[test]
    fn test_sum_propagates_bounds_on_two_vars() {
        // x ∈ {1..5}, y ∈ {1..5}, x+y=6 → after Sum: x ∈ {1..5}, y = 6-x
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(1, 5));
        let y = store.add_int_var(Domain::from_range(1, 5));
        let mut c = Sum::new(PropId(1), vec![x, y], 6);
        let result = c.propagate(&mut sm, &mut store);
        assert_ne!(result, PropagResult::Failure);
        // After propagation, x+y=6, so x ∈ [1,5] and y ∈ [1,5] remain consistent
        // y_max ≤ 6 - x_min = 5; y_min ≥ 6 - x_max = 1 → no change here
    }

    #[test]
    fn test_sum_infeasible_returns_failure() {
        // x ∈ {1,2}, y ∈ {1,2}, x+y = 100 → no support
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_range(1, 2));
        let y = store.add_int_var(Domain::from_range(1, 2));
        let mut c = Sum::new(PropId(1), vec![x, y], 100);
        let result = c.propagate(&mut sm, &mut store);
        assert_eq!(result, PropagResult::Failure);
    }

    // --- Circuit ---

    #[test]
    fn test_circuit_valid_permutation_does_not_fail() {
        // successors = [1,2,3,0] is a valid circuit 0→1→2→3→0
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let n = 4;
        let ids: Vec<VarId> = (0..n)
            .map(|i| {
                // successor[i] is fixed to form a circuit
                let next = (i + 1) % n;
                store.add_int_var(Domain::from_values(&[next as i64]))
            })
            .collect();
        let mut c = Circuit::new(PropId(2), ids);
        let result = c.propagate(&mut sm, &mut store);
        assert_ne!(result, PropagResult::Failure);
    }

    #[test]
    fn test_circuit_self_loop_returns_failure_for_single_node() {
        // A self-loop (i → i) is invalid in a Hamiltonian circuit with n > 1
        let mut sm = SM::new();
        let mut store = VariableStore::<SM>::new();
        let x = store.add_int_var(Domain::from_values(&[0])); // 0→0, self-loop
        let y = store.add_int_var(Domain::from_range(0, 1));
        let mut c = Circuit::new(PropId(2), vec![x, y]);
        let result = c.propagate(&mut sm, &mut store);
        assert_eq!(result, PropagResult::Failure);
    }
}

// ---- Overflow and edge cases ---------------------------------------------

#[cfg(test)]
mod edge_case_tests {
    use super::*;
    use yanju_core::{
        domain::{Domain, PropagResult},
        state::TrailingStateManager,
        variables::{PropId, VarId, VariableStore},
        Propagator, Solver,
    };

    type SM = TrailingStateManager;
    const MAX: i64 = i64::MAX;
    const MIN: i64 = i64::MIN;

    fn vals(st: &VariableStore<SM>, x: VarId) -> Vec<i64> {
        st.get_int_var(x).domain().iter().collect()
    }

    // Linear sums: an intermediate i64 overflow must cause neither a
    // spurious Failure nor a spurious pruning.

    #[test]
    fn test_sum3_overflow_adjacent_keeps_solution() {
        // x + y + z = MAX, x ∈ {MAX-1, MAX}, y ∈ {-1, 0}, z ∈ {0, 1}:
        // (MAX, 0, 0), (MAX-1, 0, 1), (MAX, -1, 1) are solutions.
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let x = st.add_int_var(Domain::from_values(&[MAX - 1, MAX]));
        let y = st.add_int_var(Domain::from_values(&[-1, 0]));
        let z = st.add_int_var(Domain::from_values(&[0, 1]));
        let r = Sum::new(PropId(0), vec![x, y, z], MAX).propagate(&mut sm, &mut st);
        assert_ne!(r, PropagResult::Failure);
        assert_eq!(vals(&st, x), vec![MAX - 1, MAX]);
        assert_eq!(vals(&st, y), vec![-1, 0]);
        assert_eq!(vals(&st, z), vec![0, 1]);
    }

    #[test]
    fn test_wsum2_support_overflow_keeps_solution() {
        // 2x - y = MAX with x = 2^62, y = 1 (2·2^62 overflows i64).
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let x = st.add_int_var(Domain::from_values(&[1i64 << 62]));
        let y = st.add_int_var(Domain::from_values(&[1]));
        let r =
            WeightedSum::new(PropId(0), vec![x, y], vec![2, -1], MAX).propagate(&mut sm, &mut st);
        assert_ne!(r, PropagResult::Failure);
        assert_eq!(vals(&st, x), vec![1i64 << 62]);
    }

    #[test]
    fn test_wsum2_negative_weight_on_min_keeps_solution() {
        // -x + y = 0, x, y ∈ {MIN, MIN+1}: (MIN, MIN) and (MIN+1, MIN+1).
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let x = st.add_int_var(Domain::from_values(&[MIN, MIN + 1]));
        let y = st.add_int_var(Domain::from_values(&[MIN, MIN + 1]));
        let r = WeightedSum::new(PropId(0), vec![x, y], vec![-1, 1], 0).propagate(&mut sm, &mut st);
        assert_ne!(r, PropagResult::Failure);
        assert_eq!(vals(&st, x), vec![MIN, MIN + 1]);
        assert_eq!(vals(&st, y), vec![MIN, MIN + 1]);
    }

    #[test]
    fn test_wsum3_bounds_overflow_on_irrelevant_value() {
        // -x + y + z = 0, x ∈ {MIN, MIN+1}, y = MIN+1, z = 0 → x = MIN+1.
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let x = st.add_int_var(Domain::from_values(&[MIN, MIN + 1]));
        let y = st.add_int_var(Domain::from_values(&[MIN + 1]));
        let z = st.add_int_var(Domain::from_values(&[0]));
        let r = WeightedSum::new(PropId(0), vec![x, y, z], vec![-1, 1, 1], 0)
            .propagate(&mut sm, &mut st);
        assert_eq!(r, PropagResult::Changed);
        assert_eq!(vals(&st, x), vec![MIN + 1]);
    }

    #[test]
    fn test_wsum3_intermediate_overflow_keeps_solution() {
        // x + y - z = MAX with x = MAX, y = 1, z = 1 (x + y overflows).
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let x = st.add_int_var(Domain::from_values(&[MAX]));
        let y = st.add_int_var(Domain::from_values(&[1]));
        let z = st.add_int_var(Domain::from_values(&[1]));
        let r = WeightedSum::new(PropId(0), vec![x, y, z], vec![1, 1, -1], MAX)
            .propagate(&mut sm, &mut st);
        assert_eq!(r, PropagResult::NoChange);
    }

    #[test]
    fn test_wsum3_bound_beyond_i64_fails() {
        // x + y + z = MAX with y, z ∈ {MIN} forces x = MAX - 2·MIN > i64::MAX.
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let x = st.add_int_var(Domain::from_values(&[MAX - 1, MAX]));
        let y = st.add_int_var(Domain::from_values(&[MIN]));
        let z = st.add_int_var(Domain::from_values(&[MIN]));
        let r = Sum::new(PropId(0), vec![x, y, z], MAX).propagate(&mut sm, &mut st);
        assert_eq!(r, PropagResult::Failure);
    }

    // An i128-overflowing sum must still reject a fully fixed non-solution,
    // in both directions.
    #[test]
    fn test_wsum_i128_overflow_rejects_fixed_non_solution() {
        for (v, w) in [(MIN, MIN), (MIN, MAX), (MAX, MAX)] {
            let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
            let x = st.add_int_var(Domain::from_values(&[v]));
            let y = st.add_int_var(Domain::from_values(&[v]));
            let z = st.add_int_var(Domain::from_values(&[0]));
            let r = WeightedSum::new(PropId(0), vec![x, y, z], vec![w, w, 1], 0)
                .propagate(&mut sm, &mut st);
            assert_eq!(r, PropagResult::Failure, "v={v} w={w}");
        }
    }

    // Sequence: the gap scan steps over fixed positions, prunes the
    // positions after the first gap, and fails on a fixed position after it.

    #[test]
    fn test_sequence_gap_scan_skips_fixed_positions() {
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let q = st.add_seq_var(5);
        assert_eq!(
            st.get_seq_var_mut(q).fix_position(0, 0, &mut sm),
            PropagResult::Changed
        );
        assert_eq!(
            st.get_seq_var_mut(q).fix_position(2, 1, &mut sm),
            PropagResult::Changed
        );
        // possible = {1, 3, 4}: 0,1,2,3,4 can still be a gap-free prefix.
        let r = Sequence::new(PropId(0), q).propagate(&mut sm, &mut st);
        assert_eq!(r, PropagResult::NoChange);
        let after: Vec<i64> = st.get_seq_var(q).possible().iter().collect();
        assert_eq!(after, vec![1, 3, 4]);
    }

    #[test]
    fn test_sequence_prunes_after_gap_and_is_idempotent() {
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let q = st.add_seq_var(4);
        let _ = st.get_seq_var_mut(q).fix_position(0, 0, &mut sm);
        let _ = st.get_seq_var_mut(q).remove_possible(2, &mut sm);
        let mut p = Sequence::new(PropId(0), q);
        assert_eq!(p.propagate(&mut sm, &mut st), PropagResult::Changed);
        assert_eq!(p.propagate(&mut sm, &mut st), PropagResult::NoChange);
        let after: Vec<i64> = st.get_seq_var(q).possible().iter().collect();
        assert_eq!(after, vec![1]);
    }

    #[test]
    fn test_sequence_fixed_after_gap_fails() {
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let q = st.add_seq_var(5);
        let _ = st.get_seq_var_mut(q).fix_position(0, 0, &mut sm);
        let _ = st.get_seq_var_mut(q).fix_position(3, 1, &mut sm);
        let _ = st.get_seq_var_mut(q).remove_possible(1, &mut sm);
        let r = Sequence::new(PropId(0), q).propagate(&mut sm, &mut st);
        assert_eq!(r, PropagResult::Failure);
    }

    // Cumulative: a start whose end overflows is pruned, not a Failure.

    #[test]
    fn test_cumulative_far_start_is_pruned_not_failed() {
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let s = st.add_int_var(Domain::from_values(&[MAX - 10, MAX - 2]));
        let r =
            Cumulative::new(PropId(0), vec![s], vec![5], vec![1], 1).propagate(&mut sm, &mut st);
        assert_eq!(r, PropagResult::Changed);
        assert_eq!(vals(&st, s), vec![MAX - 10]);
    }

    // Propagator::scope() on all 9 constraints, seen through the solver.

    #[test]
    fn test_constraint_scopes_reported_by_solver() {
        let mut solver = Solver::<SM>::new();
        let v: Vec<VarId> = (0..4)
            .map(|_| solver.add_int_var(Domain::from_range(0, 3)))
            .collect();
        let q = solver.add_seq_var(3);
        solver.add_constraint(AllDifferent::new(PropId(0), vec![v[0], v[1]]));
        solver.add_constraint(Sum::new(PropId(1), vec![v[1], v[2]], 3));
        solver.add_constraint(WeightedSum::new(PropId(2), vec![v[0], v[3]], vec![1, 1], 3));
        solver.add_constraint(Element::new(PropId(3), vec![v[1], v[2]], v[0], v[3]));
        solver.add_constraint(Circuit::new(PropId(4), vec![v[0], v[1], v[2]]));
        solver.add_constraint(Cumulative::new(
            PropId(5),
            vec![v[2], v[3]],
            vec![1, 1],
            vec![1, 1],
            1,
        ));
        solver.add_constraint(Sequence::new(PropId(6), q));
        solver.add_constraint(Among::new(PropId(7), vec![v[0], v[1]], vec![1], v[2]));
        solver.add_constraint(Gcc::new(PropId(8), vec![v[1], v[3]], vec![], vec![]));
        let scopes: Vec<(PropId, Vec<VarId>)> = solver
            .constraint_scopes()
            .map(|(p, s)| (p, s.to_vec()))
            .collect();
        assert_eq!(
            scopes,
            vec![
                (PropId(0), vec![v[0], v[1]]),
                (PropId(1), vec![v[1], v[2]]),
                (PropId(2), vec![v[0], v[3]]),
                (PropId(3), vec![v[1], v[2], v[0], v[3]]),
                (PropId(4), vec![v[0], v[1], v[2]]),
                (PropId(5), vec![v[2], v[3]]),
                (PropId(6), vec![q]),
                (PropId(7), vec![v[0], v[1], v[2]]),
                (PropId(8), vec![v[1], v[3]]),
            ]
        );
    }

    // Gcc: a value listed twice in `lower` counts once with its largest
    // bound, and an overflowing total demand fails.

    #[test]
    fn test_gcc_duplicate_lower_bounds_use_max() {
        let (mut sm, mut st) = (SM::new(), VariableStore::<SM>::new());
        let a = st.add_int_var(Domain::from_range(0, 2));
        let b = st.add_int_var(Domain::from_range(0, 2));
        // Value 1 listed twice: counts once with lo = 2 → need 2 ≤ 2 vars.
        let mut ok = Gcc::new(PropId(0), vec![a, b], vec![(1, 1), (1, 2)], vec![]);
        assert_eq!(ok.propagate(&mut sm, &mut st), PropagResult::Changed);
        assert_eq!(vals(&st, a), vec![1]);
        assert_eq!(vals(&st, b), vec![1]);
        // need 3 > 2 vars.
        let mut ko = Gcc::new(PropId(1), vec![a, b], vec![(1, 2), (2, 1)], vec![]);
        assert_eq!(ko.propagate(&mut sm, &mut st), PropagResult::Failure);
        // need overflows usize.
        let mut big = Gcc::new(PropId(2), vec![a, b], vec![(1, usize::MAX), (2, 1)], vec![]);
        assert_eq!(big.propagate(&mut sm, &mut st), PropagResult::Failure);
    }
}
