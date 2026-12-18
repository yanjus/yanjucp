// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Search observers must not change the search, and the search loop must not
//! allocate per node when no observer is installed or when the observer did
//! not opt into domain events. Uses a counting global allocator (per thread,
//! so concurrently running tests do not interfere).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use yanju_core::{
    domain::{Domain, PropagResult},
    solver::{SolveStats, Solver},
    state::{StateManager, TrailingStateManager},
    Decision, PropId, SearchObserver, VarId,
};

mod common;
use common::NotEq;

struct Counting;

thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: forwards to `System`; only bumps a thread-local counter.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocs() -> u64 {
    ALLOCS.with(|c| c.get())
}

/// `n` pairwise-different variables over `n - 1` values: unsat, (n-1)!-ish nodes.
fn pigeons(n: usize) -> Solver<TrailingStateManager> {
    pigeons_over(n, 1)
}

/// [`pigeons`] over the values `{0, stride, 2·stride, …}`; a huge stride
/// gives Discrete domains (same search, value for value).
fn pigeons_over(n: usize, stride: i64) -> Solver<TrailingStateManager> {
    let mut s = Solver::<TrailingStateManager>::new();
    let vals: Vec<i64> = (0..n as i64 - 1).map(|k| k * stride).collect();
    let vars: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_values(&vals)))
        .collect();
    let mut id = 0;
    for i in 0..n {
        for j in i + 1..n {
            s.add_constraint(NotEq {
                id: PropId(id),
                vars: [vars[i], vars[j]],
            });
            id += 1;
        }
    }
    s
}

/// Counts calls; no domain events.
struct Counter(u64);

impl<S: StateManager> SearchObserver<S> for Counter {
    fn on_push(&mut self, _depth: u32, _d: &Decision) {
        self.0 += 1;
    }
    fn on_pop(&mut self, _depth: u32) {
        self.0 += 1;
    }
}

/// Opts into domain events, counts them, never allocates itself.
struct DomainCounter(u64);

impl<S: StateManager> SearchObserver<S> for DomainCounter {
    fn wants_domain_events(&self) -> bool {
        true
    }
    fn on_domain_pruned(&mut self, _depth: u32, _var: VarId, _value: i64) {
        self.0 += 1;
    }
    fn on_var_fixed(&mut self, _depth: u32, _var: VarId, _value: i64) {
        self.0 += 1;
    }
}

/// Second solve (after a warm-up that sizes the trail and observer buffers):
/// (stats, allocations).
fn measure(observer: Option<Box<dyn SearchObserver<TrailingStateManager>>>) -> (SolveStats, u64) {
    measure_on(pigeons(7), observer)
}

fn measure_on(
    mut s: Solver<TrailingStateManager>,
    observer: Option<Box<dyn SearchObserver<TrailingStateManager>>>,
) -> (SolveStats, u64) {
    if let Some(o) = observer {
        s.set_observer(o);
    }
    let _ = s.solve();
    let before = allocs();
    let res = s.solve();
    (res.stats, allocs() - before)
}

fn key(s: &SolveStats) -> (u64, u64, u64, u64) {
    (
        s.nodes,
        s.backtracks,
        s.solutions_found,
        s.propagation_calls,
    )
}

#[test]
fn test_observer_keeps_counts_and_allocation_behaviour() {
    let (plain, plain_allocs) = measure(None);
    assert!(
        plain.nodes > 1000,
        "non-trivial search ({} nodes)",
        plain.nodes
    );
    // Exact search statistics of this model (pinned: an observer, or the
    // observer plumbing, must never change the search).
    assert_eq!(key(&plain), (1439, 1438, 0, 1439));
    // No per-node allocation: at most 3 (decision stack growth + result)
    // for ~1400 nodes.
    assert!(
        plain_allocs <= 3,
        "{plain_allocs} allocations without observer"
    );

    let (counted, counted_allocs) = measure(Some(Box::new(Counter(0))));
    assert_eq!(key(&counted), key(&plain));
    assert_eq!(
        counted_allocs, plain_allocs,
        "an observer without domain events adds no allocation"
    );

    let (domain, domain_allocs) = measure(Some(Box::new(DomainCounter(0))));
    assert_eq!(key(&domain), key(&plain));
    assert_eq!(
        domain_allocs, plain_allocs,
        "domain events reuse the mirror buffers (small domains stay inline)"
    );
}

/// Discrete domains (values spread over 5·10^12) give the same search and
/// the same allocation profile: the trail saves activity words only, and the
/// shared universe is never copied.
#[test]
fn test_discrete_domains_search_identically_without_allocating() {
    let wide = pigeons_over(7, 1_000_000_000_000);
    for v in wide.store().int_vars() {
        assert_eq!(v.domain().storage(), yanju_core::DomainStorage::Discrete);
    }
    let (plain, plain_allocs) = measure(None);
    let (stats, allocs) = measure_on(wide, None);
    assert_eq!(key(&stats), key(&plain));
    assert_eq!(
        allocs, plain_allocs,
        "{allocs} allocations with discrete domains"
    );
    let (domain, domain_allocs) = measure_on(
        pigeons_over(7, 1_000_000_000_000),
        Some(Box::new(DomainCounter(0))),
    );
    assert_eq!(key(&domain), key(&plain));
    assert_eq!(domain_allocs, plain_allocs);
}

/// `n` pairwise-different variables over `n` values: `n!` solutions.
fn permutations(n: usize) -> (Solver<TrailingStateManager>, Vec<VarId>) {
    let mut s = Solver::<TrailingStateManager>::new();
    let vars: Vec<VarId> = (0..n)
        .map(|_| s.add_int_var(Domain::from_range(0, n as i64 - 1)))
        .collect();
    let mut id = 0;
    for i in 0..n {
        for j in i + 1..n {
            s.add_constraint(NotEq {
                id: PropId(id),
                vars: [vars[i], vars[j]],
            });
            id += 1;
        }
    }
    (s, vars)
}

/// `solve_all_with` builds no `Assignment` per solution: the allocation
/// count of an enumeration does not grow with the number of solutions.
#[test]
fn test_solve_all_with_does_not_allocate_per_solution() {
    let (mut s, vars) = permutations(6);
    let mut checksum = 0i64;
    let mut run = |s: &mut Solver<TrailingStateManager>| {
        s.solve_all_with(|store| {
            checksum += store.get_int_var(vars[0]).min();
            yanju_core::SearchControl::Continue
        })
    };
    let _ = run(&mut s);
    let before = allocs();
    let res = run(&mut s);
    let n = allocs() - before;
    assert_eq!(res.stats.solutions_found, 720);
    assert!(n <= 3, "{n} allocations for 720 solutions");
    assert_eq!(checksum, 2 * 720 * 15 / 6);
}

/// A manual-node driver (push / apply / propagate / pop) allocates nothing
/// once the trail has grown.
#[test]
fn test_manual_nodes_do_not_allocate() {
    let (mut s, vars) = permutations(6);
    let walk = |s: &mut Solver<TrailingStateManager>| {
        for v in 0..6 {
            s.push_node();
            let d = Decision {
                var_id: vars[0],
                value: v,
                kind: yanju_core::DecisionKind::Assign,
            };
            assert_ne!(s.apply(&d), PropagResult::Failure);
            assert_ne!(s.propagate(), PropagResult::Failure);
            s.push_node();
            let d = Decision {
                var_id: vars[1],
                value: (v + 1) % 6,
                kind: yanju_core::DecisionKind::Assign,
            };
            assert_ne!(s.apply(&d), PropagResult::Failure);
            assert_ne!(s.propagate(), PropagResult::Failure);
            s.pop_node();
            s.pop_node();
        }
    };
    walk(&mut s);
    let before = allocs();
    walk(&mut s);
    assert_eq!(allocs() - before, 0);
}
