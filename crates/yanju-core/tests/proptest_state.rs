// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Property-based tests for StateManager invariants.
//! Uses `proptest` to verify that push/pop are inverses, domains are monotone, etc.
//! See specs.md § Testing Strategy — Property-based (proptest).

use proptest::prelude::*;
use yanju_core::{
    domain::{Domain, PropagResult},
    state::{
        CopyingStateManager, RevSparseSet, RevTriPartition, RevWords, ReversiblePrimitive,
        StateManager, TrailingStateManager,
    },
    variables::{VarId, Variable, VariableStore},
};

proptest! {
    /// push() then pop() restores the value to exactly what it was before push().
    #[test]
    fn prop_push_pop_are_inverses(value in -1000i64..1000) {
        let mut sm = TrailingStateManager::new();
        let mut x = sm.make_reversible_int(value);
        let new_value = value.wrapping_add(1);
        sm.push();
        x.set(new_value, &mut sm);
        sm.pop();
        prop_assert_eq!(x.get(), value);
    }

    /// Multiple sets between push and pop: pop always restores to the value at push time.
    #[test]
    fn prop_multiple_sets_restore_to_push_value(
        initial in -500i64..500,
        changes in prop::collection::vec(-500i64..500, 1..10)
    ) {
        let mut sm = TrailingStateManager::new();
        let mut x = sm.make_reversible_int(initial);
        sm.push();
        for &v in &changes {
            x.set(v, &mut sm);
        }
        sm.pop();
        prop_assert_eq!(x.get(), initial);
    }

    /// CopyingStateManager: push() then pop() restores the value exactly.
    #[test]
    fn prop_copying_push_pop_are_inverses(
        initial in -500i64..500,
        changes in prop::collection::vec(-500i64..500, 1..10)
    ) {
        let mut sm = CopyingStateManager::new();
        let mut x = sm.make_reversible_int(initial);
        sm.push();
        for &v in &changes {
            x.set(v, &mut sm);
        }
        sm.pop();
        prop_assert_eq!(x.get(), initial);
        prop_assert_eq!(sm.level(), 0);
    }

    /// Nested push/pop on a VariableStore domain: each pop restores exactly
    /// the domain (size, min, max) seen at the matching push.
    #[test]
    fn prop_domain_push_pop_are_inverses_through_store(
        lo in 1i64..20,
        hi in 21i64..60,
        removes in prop::collection::vec(1i64..60, 1..12)
    ) {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let id = store.add_int_var(Domain::from_range(lo, hi));
        let mut snapshots: Vec<(usize, i64, i64)> = Vec::new();
        for &val in &removes {
            let v = store.get_int_var(id);
            snapshots.push((v.size(), v.min(), v.max()));
            sm.push();
            if store.get_int_var_mut(id).remove(val, &mut sm) == PropagResult::Failure {
                break;
            }
        }
        while let Some((size, min, max)) = snapshots.pop() {
            sm.pop();
            let v = store.get_int_var(id);
            prop_assert_eq!((v.size(), v.min(), v.max()), (size, min, max));
        }
        prop_assert_eq!(sm.level(), 0);
        prop_assert_eq!(store.get_int_var(id).size(), usize::try_from(hi - lo + 1).unwrap());
    }

    /// Level is monotonically correct: push increments, pop decrements.
    #[test]
    fn prop_level_tracks_push_pop_depth(depth in 1usize..20) {
        let mut sm = TrailingStateManager::new();
        for _ in 0..depth {
            sm.push();
        }
        prop_assert_eq!(sm.level(), depth);
        for _ in 0..depth {
            sm.pop();
        }
        prop_assert_eq!(sm.level(), 0);
    }

    /// Domain removal is monotone: size never increases after remove.
    #[test]
    fn prop_domain_remove_is_monotone(
        lo in 1i64..50,
        hi in 51i64..100,
        removes in prop::collection::vec(1i64..100, 0..20)
    ) {
        let mut d = Domain::from_range(lo, hi);
        let initial_size = d.size();
        let mut prev_size = initial_size;
        for val in removes {
            let result = d.remove(val);
            let new_size = d.size();
            prop_assert!(new_size <= prev_size, "size increased after remove");
            if result == PropagResult::Failure {
                prop_assert!(d.is_empty());
                break;
            }
            prev_size = new_size;
        }
    }

    /// Propagation is monotone: once a value is removed from a domain, it stays removed.
    #[test]
    fn prop_domain_remove_is_permanent(
        lo in 1i64..50,
        hi in 51i64..100,
        val in 1i64..100,
    ) {
        let mut d = Domain::from_range(lo, hi);
        let was_in_domain = d.contains(val);
        let result = d.remove(val);
        if was_in_domain && result != PropagResult::Failure {
            prop_assert!(!d.contains(val), "value reappeared after remove");
        }
    }

    /// Assigning a value of the domain leaves exactly that value (a fixed
    /// singleton with `min == max == val`).
    #[test]
    fn prop_domain_assign_gives_singleton(
        lo in 1i64..50,
        hi in 51i64..100,
        val in 1i64..100,
    ) {
        let mut d = Domain::from_range(lo, hi);
        if val >= lo && val <= hi {
            let result = d.assign(val);
            prop_assert_ne!(result, PropagResult::Failure);
            prop_assert!(d.is_fixed());
            prop_assert_eq!(d.min(), val);
            prop_assert_eq!(d.max(), val);
        }
    }
}

/// Random nested walk on one Discrete (wide) or Bitset variable under a
/// state manager: every `pop()` restores exactly the values seen at the
/// matching `push()`, and the stamp changes whenever a restore changes the
/// contents.
fn discrete_walk<S: StateManager + Default>(
    vals: &[i64],
    storage: yanju_core::DomainStorage,
    ops: &[(u8, usize)],
) -> Result<(), TestCaseError> {
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let Some(d) = Domain::try_from_values_with_storage(vals, storage) else {
        return Ok(());
    };
    let id = store.add_int_var(d);
    let mut saved: Vec<Vec<i64>> = Vec::new(); // contents at each push
    for &(op, k) in ops {
        let x = vals[k % vals.len()];
        match op % 6 {
            0 | 1 => {
                saved.push(store.get_int_var(id).domain().iter().collect());
                sm.push();
            }
            2 if !saved.is_empty() => {
                let before: Vec<i64> = store.get_int_var(id).domain().iter().collect();
                let before_stamp = store.var_stamp(id);
                sm.pop();
                let want = saved.pop().unwrap();
                let got: Vec<i64> = store.get_int_var(id).domain().iter().collect();
                // A restore that changes the contents must change the stamp.
                if got != before {
                    prop_assert_ne!(store.var_stamp(id), before_stamp);
                }
                prop_assert_eq!(got, want);
            }
            _ if store.get_int_var(id).domain().is_empty() => {}
            3 => {
                let _ = store.get_int_var_mut(id).remove(x, &mut sm);
            }
            4 => {
                let _ = store.get_int_var_mut(id).update_min(x, &mut sm);
            }
            _ => {
                let _ = store.get_int_var_mut(id).update_max(x, &mut sm);
            }
        }
    }
    while let Some(want) = saved.pop() {
        sm.pop();
        let got: Vec<i64> = store.get_int_var(id).domain().iter().collect();
        prop_assert_eq!(got, want);
    }
    prop_assert_eq!(store.get_int_var(id).domain().storage(), storage);
    Ok(())
}

proptest! {
    #[test]
    fn prop_discrete_and_bitset_push_pop_are_inverses_for_both_managers(
        slots in prop::collection::btree_set(-1000i64..1000, 1..200),
        ops in prop::collection::vec((0u8..6, 0usize..1000), 1..60),
    ) {
        use yanju_core::DomainStorage::{Bitset, Discrete};
        let dense: Vec<i64> = slots.iter().copied().collect();
        let wide: Vec<i64> = slots.iter().map(|&s| s * 1_000_000_007).collect();
        for vals in [&dense, &wide] {
            for storage in [Bitset, Discrete] {
                if storage == Bitset && vals == &wide {
                    continue;
                }
                discrete_walk::<TrailingStateManager>(vals, storage, &ops)?;
                discrete_walk::<CopyingStateManager>(vals, storage, &ops)?;
            }
        }
    }
}

/// Snapshot of everything a mixed walk touches.
type MixedState = (Vec<u64>, Vec<u32>, i64, Vec<i64>);

fn mixed_state<S: StateManager>(
    words: &[RevWords],
    set: &RevSparseSet<S>,
    int: &S::ReversibleInt,
    store: &VariableStore<S>,
    id: VarId,
) -> MixedState {
    let mut live: Vec<u32> = set.iter().collect();
    live.sort_unstable();
    (
        words.iter().flat_map(|w| w.words()).collect(),
        live,
        int.get(),
        store.get_int_var(id).domain().iter().collect(),
    )
}

/// Random interleaving of push / pop / `RevWords::set` (two arrays) /
/// `RevSparseSet` removals / reversible-int writes / domain removals:
/// every `pop()` restores exactly the state seen at the matching `push()`,
/// and level-0 writes are permanent.
fn mixed_walk<S: StateManager + Default>(ops: &[(u8, usize, u64)]) -> Result<(), TestCaseError> {
    let mut sm = S::default();
    let mut store = VariableStore::<S>::new();
    let id = store.add_int_var(Domain::from_range(0, 99));
    let mut words = [
        RevWords::new(3, u64::MAX),
        RevWords::from_words(vec![1, 2, 3, 4, 5, 6, 7]),
    ];
    let mut set = RevSparseSet::new(20, &mut sm);
    let mut int = sm.make_reversible_int(0);
    let mut saved: Vec<MixedState> = Vec::new();
    for &(op, k, w) in ops {
        match op % 7 {
            0 => {
                saved.push(mixed_state(&words, &set, &int, &store, id));
                sm.push();
            }
            1 => {
                if let Some(want) = saved.pop() {
                    sm.pop();
                    prop_assert_eq!(mixed_state(&words, &set, &int, &store, id), want);
                }
            }
            2 | 3 => {
                let arr = &mut words[k % 2];
                let i = k % arr.len();
                arr.set(i, w, &mut sm);
                prop_assert_eq!(arr.get(i), w);
            }
            4 => {
                let v = (k % 20) as u32;
                let was = set.contains(v);
                prop_assert_eq!(set.remove(v, &mut sm), was);
                prop_assert!(!set.contains(v));
            }
            5 => int.set(w as i64, &mut sm),
            _ => {
                if store.get_int_var(id).size() > 1 {
                    let _ = store.get_int_var_mut(id).remove((k % 100) as i64, &mut sm);
                }
            }
        }
    }
    while let Some(want) = saved.pop() {
        sm.pop();
        prop_assert_eq!(mixed_state(&words, &set, &int, &store, id), want);
    }
    prop_assert_eq!(sm.level(), 0);
    Ok(())
}

proptest! {
    #[test]
    fn prop_rev_words_and_sparse_set_push_pop_are_inverses_mixed_with_domains(
        ops in prop::collection::vec((0u8..7, 0usize..1000, 0u64..8), 1..120),
    ) {
        mixed_walk::<TrailingStateManager>(&ops)?;
        mixed_walk::<CopyingStateManager>(&ops)?;
    }
}

/// `(included, possible, excluded)`, each sorted.
type TriState = (Vec<u32>, Vec<u32>, Vec<u32>);

fn tri_state<S: StateManager>(p: &RevTriPartition<S>) -> TriState {
    let sorted = |s: &[u32]| {
        let mut v = s.to_vec();
        v.sort_unstable();
        v
    };
    (
        sorted(p.included()),
        sorted(p.possible()),
        sorted(p.excluded()),
    )
}

/// Random include / exclude / bulk operations interleaved with push / pop:
/// the three sets always partition the universe, membership queries agree
/// with the slices, and every `pop()` restores the state of its `push()`.
fn tri_partition_walk<S: StateManager + Default>(ops: &[(u8, u32)]) -> Result<(), TestCaseError> {
    const N: u32 = 12;
    let mut sm = S::default();
    let mut p = RevTriPartition::new(N as usize, &mut sm);
    let mut saved: Vec<TriState> = Vec::new();
    for &(op, v) in ops {
        let v = v % (N + 2); // a few values outside the universe
        match op % 7 {
            0 | 1 => {
                saved.push(tri_state(&p));
                sm.push();
            }
            2 => {
                if let Some(want) = saved.pop() {
                    sm.pop();
                    prop_assert_eq!(tri_state(&p), want);
                }
            }
            3 => {
                let was = p.is_possible(v);
                prop_assert_eq!(p.include(v, &mut sm), was);
            }
            4 => {
                let was = p.is_possible(v);
                prop_assert_eq!(p.exclude(v, &mut sm), was);
            }
            5 => p.include_all_possible(&mut sm),
            _ => p.exclude_all_possible(&mut sm),
        }
        let (inc, pos, exc) = tri_state(&p);
        let mut all: Vec<u32> = inc.iter().chain(&pos).chain(&exc).copied().collect();
        all.sort_unstable();
        prop_assert_eq!(all, (0..N).collect::<Vec<_>>());
        for x in 0..N + 2 {
            prop_assert_eq!(p.is_included(x), inc.contains(&x));
            prop_assert_eq!(p.is_possible(x), pos.contains(&x));
            prop_assert_eq!(p.is_excluded(x), exc.contains(&x));
        }
    }
    while let Some(want) = saved.pop() {
        sm.pop();
        prop_assert_eq!(tri_state(&p), want);
    }
    Ok(())
}

proptest! {
    #[test]
    fn prop_rev_tri_partition_push_pop_are_inverses(
        ops in prop::collection::vec((any::<u8>(), any::<u32>()), 0..120)
    ) {
        tri_partition_walk::<TrailingStateManager>(&ops)?;
        tri_partition_walk::<CopyingStateManager>(&ops)?;
    }
}
