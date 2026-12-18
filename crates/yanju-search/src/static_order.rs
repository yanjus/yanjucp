// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `StaticOrder`: the `binaryStatic(vars)` branching of OscaR
//! (<https://bitbucket.org/oscarlib/oscar>). See specs.md § Feature 3.

use yanju_core::{
    state::StateManager,
    variables::{VarId, Variable, VariableStore},
    BranchingHeuristic, Decision,
};

/// Which value `StaticOrder` tries first on the chosen variable.
#[derive(Debug, Clone, Copy)]
pub enum ValueOrder {
    /// Smallest value of the domain.
    Min,
    /// Largest value of the domain.
    Max,
    /// `f(var, min, max)` must return a value of the domain (otherwise the
    /// assignment fails and the refutation `x != v` is explored instead).
    /// A plain `fn` pointer: `Send + Sync`, no boxing in the hot loop.
    Custom(fn(VarId, i64, i64) -> i64),
}

/// Branches on the first unfixed variable of a user-given order, assigning
/// the value chosen by [`ValueOrder`] (the refutation is `Remove`, as done by
/// the solver).
///
/// Like OscaR's `BinaryStaticOrderBranching` (a reversible index of the
/// first unbound variable), the scan resumes where an ancestor's scan
/// stopped rather than at index 0, so it costs amortised O(1) per node on a
/// DFS path rather than O(n). The trait gives no mutable state manager, so
/// the index is not a reversible cell: each scan records `(level, frame
/// token, index)` and a record is trusted only while that trail frame is
/// still open ([`StateManager::frame_token`]); domains only shrink inside an
/// open frame, so the variables before the index are still fixed. Any
/// backtracking pattern (DFS, manual nodes, AND/OR, restarts) at worst
/// discards records and rescans. Nothing is recorded at level 0 (the root
/// is rescanned once per search call). The record stack never grows beyond the
/// trail depth, and `next_decision` allocates only when it reaches a depth
/// it never reached before.
///
/// `vars` must cover every integer variable that needs a value: when all
/// listed variables are fixed it returns `None` (the solver treats that as
/// "solution", panicking in debug builds if other variables are unfixed).
#[derive(Debug, Clone)]
pub struct StaticOrder {
    vars: Vec<VarId>,
    value: ValueOrder,
    /// `(level, frame token, index)`: at that open frame, `vars[..index]`
    /// were fixed. Levels strictly increase from bottom to top.
    starts: Vec<(usize, u64, usize)>,
}

impl StaticOrder {
    pub fn new(vars: Vec<VarId>, value: ValueOrder) -> Self {
        StaticOrder {
            vars,
            value,
            starts: Vec::new(),
        }
    }

    /// First index from which the scan may start at the current node: the
    /// record of the deepest still-open frame at or above the current level
    /// (records of closed frames are dropped).
    fn resume<S: StateManager>(&mut self, sm: &S) -> usize {
        let level = sm.level();
        while let Some(&(l, tok, i)) = self.starts.last() {
            if l <= level && sm.frame_token(l) == Some(tok) {
                return i;
            }
            self.starts.pop();
        }
        0
    }

    fn record<S: StateManager>(&mut self, sm: &S, index: usize) {
        let level = sm.level();
        if level == 0 {
            // The root frame lives as long as the manager, and a caller may
            // rebuild domains there between solves: never trust it.
            return;
        }
        let Some(tok) = sm.frame_token(level) else {
            return;
        };
        if self.starts.last().is_some_and(|&(l, _, _)| l == level) {
            self.starts.pop();
        }
        self.starts.push((level, tok, index));
    }
}

impl<S: StateManager> BranchingHeuristic<S> for StaticOrder {
    fn next_decision(&mut self, vars: &VariableStore<S>, sm: &S) -> Option<Decision> {
        let from = self.resume(sm).min(self.vars.len());
        let k = self.vars[from..]
            .iter()
            .position(|&id| {
                let v = vars.get_int_var(id);
                !v.is_fixed() && !v.domain().is_empty()
            })
            .map(|k| from + k);
        self.record(sm, k.unwrap_or(self.vars.len()));
        let v = vars.get_int_var(self.vars[k?]);
        let value = match self.value {
            ValueOrder::Min => v.min(),
            ValueOrder::Max => v.max(),
            ValueOrder::Custom(f) => f(v.id(), v.min(), v.max()),
        };
        Some(Decision::assign(v.id(), value))
    }
}
