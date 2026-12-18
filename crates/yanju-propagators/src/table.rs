// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Extensional constraints: the positive table (Compact-Table, MaxiCP's
//! `TableCT`, OscaR's `TableCT`), the negative table (MaxiCP's
//! `NegTableCT`), and `element_2d` (`z = m[i][j]`, MaxiCP's `Element2D`)
//! as a table. MaxiCP: <https://github.com/aia-uclouvain/maxicp>, OscaR:
//! <https://bitbucket.org/oscarlib/oscar>.
//!
//! A variable may occur several times in the scope: the tuples that give
//! its occurrences different values are dropped, and the repeated columns
//! are merged, so both propagators stay domain consistent. MaxiCP 1.0.0 and
//! OscaR 4.0.0 accept wrong solutions in that case
//! (`docs/dev/upstream/maxicp-issues.md`, issue 2).

use crate::bitset::{BitSet, ReversibleSparseBitSet};
use crate::util::{next, op, prop_common};
use yanju_core::{
    domain::PropagResult,
    state::{ReversiblePrimitive, StateManager},
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// The distinct variables of `vars`, and the tuples that agree on repeated
/// variables, projected on them (duplicates removed, order kept).
fn project(vars: &[VarId], tuples: &[Vec<i64>]) -> (Vec<VarId>, Vec<Vec<i64>>) {
    let mut uvars: Vec<VarId> = Vec::new();
    let mut col = Vec::with_capacity(vars.len());
    for &x in vars {
        let k = match uvars.iter().position(|&u| u == x) {
            Some(k) => k,
            None => {
                uvars.push(x);
                uvars.len() - 1
            }
        };
        col.push(k);
    }
    let mut out: Vec<Vec<i64>> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    'tuples: for t in tuples {
        assert_eq!(t.len(), vars.len(), "tuple arity differs from the scope");
        let mut p: Vec<Option<i64>> = vec![None; uvars.len()];
        for (i, &v) in t.iter().enumerate() {
            match p[col[i]] {
                Some(w) if w != v => continue 'tuples,
                _ => p[col[i]] = Some(v),
            }
        }
        let p: Vec<i64> = p
            .into_iter()
            .map(|v| v.expect("every column set"))
            .collect();
        if seen.insert(p.clone()) {
            out.push(p);
        }
    }
    (uvars, out)
}

// ---- positive table --------------------------------------------------------

/// `vars` takes one of `tuples`.
///
/// Strength: domain consistency (generalized arc consistency). Compact-Table
/// of J. Demeulenaere, R. Hartert, C. Lecoutre, G. Perez, L. Perron,
/// J.-C. Régin, P. Schaus, "Compact-Table: Efficiently filtering table
/// constraints with reversible sparse bit-sets", CP 2016, LNCS 9892,
/// pp. 207–223, <https://doi.org/10.1007/978-3-319-44953-1_14>: a
/// reversible bitset of the tuples still valid, intersected with the
/// supports of each variable whose domain changed since the last call on
/// this branch, then every value without a valid tuple is removed.
/// Idempotent. No delta (removed values) is used: an update collects the
/// supports of the values that remain.
pub struct Table<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    scope: Vec<VarId>,
    n_tuples: usize,
    /// Per variable: sorted values occurring in the tuples.
    vals: Vec<Vec<i64>>,
    /// Per variable and value: the tuples with that value.
    masks: Vec<Vec<BitSet>>,
    curr: ReversibleSparseBitSet<S>,
    /// Per variable: its domain size after the last call on this branch.
    last: Vec<S::ReversibleUsize>,
}

impl<S: StateManager> Table<S> {
    /// Panics if a tuple's length differs from `vars.len()`.
    pub fn new(id: PropId, vars: Vec<VarId>, tuples: &[Vec<i64>], sm: &mut S) -> Self {
        let scope = vars.clone();
        let (vars, tuples) = project(&vars, tuples);
        let n = tuples.len();
        let mut vals = Vec::with_capacity(vars.len());
        let mut masks = Vec::with_capacity(vars.len());
        for i in 0..vars.len() {
            let mut vs: Vec<i64> = tuples.iter().map(|t| t[i]).collect();
            vs.sort_unstable();
            vs.dedup();
            let mut ms = vec![BitSet::new(n); vs.len()];
            for (k, t) in tuples.iter().enumerate() {
                let j = vs.binary_search(&t[i]).expect("value present");
                ms[j].insert(k);
            }
            vals.push(vs);
            masks.push(ms);
        }
        let last = (0..vars.len())
            .map(|_| sm.make_reversible_usize(usize::MAX))
            .collect();
        Table {
            id,
            scope,
            n_tuples: n,
            vals,
            masks,
            curr: ReversibleSparseBitSet::full(n, sm),
            last,
            vars,
        }
    }

    fn mask(&self, i: usize, v: i64) -> Option<&BitSet> {
        self.vals[i]
            .binary_search(&v)
            .ok()
            .map(|k| &self.masks[i][k])
    }
}

impl<S: StateManager> Propagator<S> for Table<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        if self.vars.is_empty() {
            // Arity 0: satisfied iff the empty tuple is listed.
            return if self.n_tuples > 0 {
                PropagResult::NoChange
            } else {
                PropagResult::Failure
            };
        }
        if self.n_tuples == 0 {
            return PropagResult::Failure;
        }
        // Update the valid tuples from the variables that changed.
        for i in 0..self.vars.len() {
            let x = self.vars[i];
            let size = store.get_int_var(x).domain().size();
            if size == self.last[i].get() {
                continue;
            }
            self.curr.clear_collected();
            let mut cur = next(store, x, None);
            while let Some(v) = cur {
                if let Ok(k) = self.vals[i].binary_search(&v) {
                    self.curr.collect(&self.masks[i][k]);
                }
                cur = next(store, x, Some(v));
            }
            self.curr.intersect_collected(sm);
            if self.curr.is_empty() {
                return PropagResult::Failure;
            }
        }
        // Remove the values without a valid tuple.
        let (mut res, mut ch) = (PropagResult::NoChange, false);
        for i in 0..self.vars.len() {
            let x = self.vars[i];
            let mut cur = next(store, x, None);
            while let Some(v) = cur {
                if !self.mask(i, v).is_some_and(|m| self.curr.intersects(m)) {
                    op!(res, ch, store.get_int_var_mut(x).remove(v, sm));
                }
                cur = next(store, x, Some(v));
            }
            let size = store.get_int_var(x).domain().size();
            self.last[i].set(size, sm);
        }
        let _ = ch;
        res
    }
    prop_common!("Table", idempotent: true, stateless: false);
}

/// `z = m[i][j]` as a table over `(i, j, z)` (`i`, `j` 0-based).
pub fn element_2d<S: StateManager>(
    id: PropId,
    m: &[Vec<i64>],
    i: VarId,
    j: VarId,
    z: VarId,
    sm: &mut S,
) -> Table<S> {
    let tuples: Vec<Vec<i64>> = m
        .iter()
        .enumerate()
        .flat_map(|(r, row)| {
            row.iter()
                .enumerate()
                .map(move |(c, &v)| vec![r as i64, c as i64, v])
        })
        .collect();
    Table::new(id, vec![i, j, z], &tuples, sm)
}

// ---- negative table --------------------------------------------------------

/// `vars` takes none of `tuples`.
///
/// Strength: domain consistency. A value `v` of `x_i` loses its support
/// when the forbidden tuples still valid in the current domains that give
/// `x_i = v` cover every combination of the other domains (the count equals
/// the product of their sizes). Iterated to its own fix-point, idempotent;
/// `O(|tuples| · arity)` per pass, stateless.
pub struct NegativeTable<S: StateManager> {
    id: PropId,
    vars: Vec<VarId>,
    scope: Vec<VarId>,
    tuples: Vec<Vec<i64>>,
    /// Per variable: sorted values occurring in the tuples, and a count per
    /// value (scratch).
    vals: Vec<Vec<i64>>,
    count: Vec<Vec<u64>>,
    _m: std::marker::PhantomData<S>,
}

impl<S: StateManager> NegativeTable<S> {
    /// Panics if a tuple's length differs from `vars.len()`.
    pub fn new(id: PropId, vars: Vec<VarId>, tuples: &[Vec<i64>]) -> Self {
        let scope = vars.clone();
        let (vars, tuples) = project(&vars, tuples);
        let vals: Vec<Vec<i64>> = (0..vars.len())
            .map(|i| {
                let mut vs: Vec<i64> = tuples.iter().map(|t| t[i]).collect();
                vs.sort_unstable();
                vs.dedup();
                vs
            })
            .collect();
        let count = vals.iter().map(|v| vec![0; v.len()]).collect();
        NegativeTable {
            id,
            vars,
            scope,
            tuples,
            vals,
            count,
            _m: std::marker::PhantomData,
        }
    }
}

impl<S: StateManager> Propagator<S> for NegativeTable<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let n = self.vars.len();
        if n == 0 {
            // Arity 0: violated iff the empty tuple is forbidden.
            return if self.tuples.is_empty() {
                PropagResult::NoChange
            } else {
                PropagResult::Failure
            };
        }
        let mut res = PropagResult::NoChange;
        loop {
            let mut ch = false;
            for c in &mut self.count {
                c.fill(0);
            }
            for t in &self.tuples {
                if self
                    .vars
                    .iter()
                    .zip(t)
                    .all(|(&x, &v)| store.get_int_var(x).contains(v))
                {
                    for (i, &v) in t.iter().enumerate() {
                        let k = self.vals[i].binary_search(&v).expect("value present");
                        self.count[i][k] += 1;
                    }
                }
            }
            for i in 0..n {
                // Number of combinations of the other domains, saturated
                // past the number of tuples (which can never reach it).
                let mut others: u128 = 1;
                for (j, &y) in self.vars.iter().enumerate() {
                    if j != i {
                        others =
                            others.saturating_mul(store.get_int_var(y).domain().size() as u128);
                    }
                }
                for k in 0..self.vals[i].len() {
                    if u128::from(self.count[i][k]) == others {
                        op!(
                            res,
                            ch,
                            store
                                .get_int_var_mut(self.vars[i])
                                .remove(self.vals[i][k], sm)
                        );
                    }
                }
                if ch {
                    // The counts of the other variables are stale now
                    // (they include tuples using the removed values).
                    break;
                }
            }
            if !ch {
                return res;
            }
        }
    }
    prop_common!("NegativeTable", idempotent: true, stateless: true);
}
