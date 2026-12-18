// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Circuit`: Hamiltonian circuit on successor variables.

use super::AllDiffLevel;
use crate::regin::Regin;
use crate::util::{next, op, prop_common};
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, Variable, VariableStore},
    Propagator,
};

/// Sentinel "no node" in the [`Circuit`] scratch buffers.
const NO_NODE: usize = usize::MAX;

/// Hamiltonian circuit on successor variables. Used for VRP/routing.
///
/// Strength, iterated to its own fix-point (idempotent):
/// * successor range `0..n`, no self-loop (n > 1);
/// * the implied AllDifferent on the successors: at
///   [`AllDiffLevel::ValueElim`] ([`Circuit::new`]) value elimination plus
///   "single predecessor" (a node that only one successor domain still
///   contains becomes that successor's value; a node no domain contains
///   fails); at [`AllDiffLevel::Domain`] Régin's domain consistency;
/// * subtour elimination on fixed chains, found in O(n): each chain
///   `s → … → e` of fewer than n nodes forbids `e → s`; a closed fixed cycle
///   shorter than n fails;
/// * reachability: the graph with an arc `i → v` for every `v ∈ D(succ[i])`
///   must be strongly connected (one iterative Tarjan pass), else `Failure`.
///   (Once it is, no arc joins two SCCs, so there is nothing to prune.)
///
/// Cost per inner pass: O(n + E), with `E` the bitset words scanned over the
/// successor domains (≈ `Σ|D|` for dense domains, more for sparse universes),
/// plus Régin's matching at `Domain`. A call repeats the pass per
/// single-predecessor assignment, so it is up to O(n·(n + E)) at `ValueElim`
/// (quadratic on ladder-like graphs); `Domain` avoids that. Scratch buffers are sized in `new`, so
/// `propagate` does not allocate (`Domain` allocates Régin's buffers on the
/// first call). They carry no information between calls: stateless.
///
/// The subtour elimination on fixed chains is the rule of Y. Caseau,
/// F. Laburthe, "Solving small TSPs with constraints", ICLP 1997,
/// pp. 316–330, <https://doi.org/10.7551/mitpress/4299.003.0028>.
pub struct Circuit<S: StateManager> {
    id: PropId,
    successors: Vec<VarId>,
    level: AllDiffLevel,
    regin: Option<Regin>,
    /// `owner[v]`: the node whose successor is fixed to `v`, or `NO_NODE`.
    owner: Vec<usize>,
    /// Number of successor domains containing each node, and the last one.
    pred_count: Vec<u32>,
    last_pred: Vec<usize>,
    /// Tarjan: discovery index (0 = unvisited) and low-link per node, and the
    /// DFS frames `(node, last successor value explored)`.
    index: Vec<usize>,
    low: Vec<usize>,
    frames: Vec<(usize, i64)>,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> Circuit<S> {
    pub fn new(id: PropId, successors: Vec<VarId>) -> Self {
        Self::with_level(id, successors, AllDiffLevel::ValueElim)
    }

    /// `Circuit` with an explicit strength for its implied AllDifferent.
    pub fn with_level(id: PropId, successors: Vec<VarId>, level: AllDiffLevel) -> Self {
        let n = successors.len();
        let regin = (level == AllDiffLevel::Domain).then(|| Regin::new(&successors));
        Circuit {
            id,
            successors,
            level,
            regin,
            owner: vec![NO_NODE; n],
            pred_count: vec![0; n],
            last_pred: vec![NO_NODE; n],
            index: vec![0; n],
            low: vec![0; n],
            frames: Vec::with_capacity(n),
            _marker: std::marker::PhantomData,
        }
    }

    /// The AllDifferent strength chosen at construction.
    pub fn level(&self) -> AllDiffLevel {
        self.level
    }

    /// Rebuild `owner` from the fixed successors; `false` if two of them
    /// share a value. Values are in `0..n` (range pass done).
    fn build_owner(&mut self, store: &VariableStore<S>) -> bool {
        self.owner.fill(NO_NODE);
        for (i, &x) in self.successors.iter().enumerate() {
            let xv = store.get_int_var(x);
            if xv.is_fixed() {
                let v = xv.min() as usize;
                if self.owner[v] != NO_NODE {
                    return false;
                }
                self.owner[v] = i;
            }
        }
        true
    }

    /// Value elimination + single predecessor, to their own fix-point.
    fn value_elim(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut res = PropagResult::NoChange;
        loop {
            if !self.build_owner(store) {
                return PropagResult::Failure;
            }
            let mut changed = false;
            for &x in &self.successors {
                if store.get_int_var(x).is_fixed() {
                    continue;
                }
                let mut cur = next(store, x, None);
                while let Some(v) = cur {
                    if self.owner[v as usize] != NO_NODE {
                        op!(res, store.get_int_var_mut(x).remove(v, sm));
                        changed = true;
                    }
                    cur = next(store, x, Some(v));
                }
            }
            if changed {
                continue;
            }
            self.pred_count.fill(0);
            for (i, &x) in self.successors.iter().enumerate() {
                for v in store.get_int_var(x).domain().iter() {
                    self.pred_count[v as usize] += 1;
                    self.last_pred[v as usize] = i;
                }
            }
            for v in 0..self.successors.len() {
                match self.pred_count[v] {
                    0 => return PropagResult::Failure,
                    1 => {
                        let x = self.successors[self.last_pred[v]];
                        // v < n ≤ i64::MAX, lossless.
                        op!(res, changed, store.get_int_var_mut(x).assign(v as i64, sm));
                    }
                    _ => {}
                }
            }
            if !changed {
                return res;
            }
        }
    }

    /// Subtour elimination along the fixed chains (`owner` must be current).
    fn chains(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let n = self.successors.len();
        let mut res = PropagResult::NoChange;
        let mut covered = 0usize;
        for s in 0..n {
            if self.owner[s] != NO_NODE {
                continue; // not a chain start
            }
            // Fixed values are distinct and s has no fixed predecessor, so
            // the walk is a simple path.
            let (mut cur, mut len) = (s, 1usize);
            loop {
                let xv = store.get_int_var(self.successors[cur]);
                if !xv.is_fixed() {
                    break;
                }
                cur = xv.min() as usize;
                len += 1;
                if len > n {
                    return PropagResult::Failure; // defensive
                }
            }
            covered += len;
            if len < n {
                // s ≤ n - 1, lossless.
                op!(
                    res,
                    store
                        .get_int_var_mut(self.successors[cur])
                        .remove(s as i64, sm)
                );
            }
        }
        if covered < n {
            // The nodes outside every chain lie on closed fixed cycles.
            if covered > 0 {
                return PropagResult::Failure;
            }
            // Every node has a fixed predecessor: all successors are fixed.
            let (mut cur, mut len) = (0usize, 0usize);
            loop {
                cur = store.get_int_var(self.successors[cur]).min() as usize;
                len += 1;
                if cur == 0 || len > n {
                    break;
                }
            }
            if len != n {
                return PropagResult::Failure;
            }
        }
        res
    }

    /// Whether the successor graph is strongly connected (`n ≥ 1`). Tarjan
    /// from node 0, stopped at the first SCC that closes on a node other
    /// than 0; until then every visited node is still on Tarjan's stack, so
    /// the stack itself is not needed.
    fn strongly_connected(&mut self, store: &VariableStore<S>) -> bool {
        let n = self.successors.len();
        self.index.fill(0);
        self.frames.clear();
        let mut counter = 1usize;
        self.index[0] = 1;
        self.low[0] = 1;
        self.frames.push((0, -1));
        while let Some(&(v, cursor)) = self.frames.last() {
            let next = cursor
                .checked_add(1)
                .and_then(|c| store.get_int_var(self.successors[v]).domain().next_value(c));
            if let Some(w) = next {
                if let Some(top) = self.frames.last_mut() {
                    top.1 = w;
                }
                let w = w as usize;
                if self.index[w] == 0 {
                    counter += 1;
                    self.index[w] = counter;
                    self.low[w] = counter;
                    self.frames.push((w, -1));
                } else {
                    self.low[v] = self.low[v].min(self.index[w]);
                }
            } else {
                self.frames.pop();
                if v != 0 && self.low[v] == self.index[v] {
                    return false;
                }
                if let Some(&(p, _)) = self.frames.last() {
                    self.low[p] = self.low[p].min(self.low[v]);
                }
            }
        }
        counter == n
    }
}

impl<S: StateManager> Propagator<S> for Circuit<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let n = self.successors.len();
        if n == 0 {
            return PropagResult::NoChange;
        }
        let Ok(last) = i64::try_from(n - 1) else {
            return PropagResult::Failure;
        };
        let mut res = PropagResult::NoChange;
        for (i, &x) in self.successors.iter().enumerate() {
            let xv = store.get_int_var_mut(x);
            if xv.domain().is_empty() {
                return PropagResult::Failure;
            }
            op!(res, xv.update_min(0, sm));
            op!(res, xv.update_max(last, sm));
            // i ≤ last, so the cast is lossless.
            if n > 1 {
                op!(res, xv.remove(i as i64, sm));
            }
        }
        loop {
            let r = match &mut self.regin {
                Some(regin) => regin.propagate(sm, store, &self.successors),
                None => self.value_elim(sm, store),
            };
            op!(res, r);
            if !self.build_owner(store) {
                return PropagResult::Failure;
            }
            let r = self.chains(sm, store);
            op!(res, r);
            if r == PropagResult::NoChange {
                break;
            }
        }
        if n > 1 && !self.strongly_connected(store) {
            return PropagResult::Failure;
        }
        res
    }
    prop_common!("Circuit", scope: successors, idempotent: true, stateless: true);
}
