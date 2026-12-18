// YAnJu CP Solver (Yet ANother JUstified) - yanju-search
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Branching for insertion-based sequence variables ([`SeqVar`]).
//!
//! Sequence variables and their insertion-based branching are from
//! A. Delecluse, P. Schaus, P. Van Hentenryck, "Sequence variables for
//! routing problems", CP 2022, <https://doi.org/10.4230/LIPIcs.CP.2022.19>.
//! The heuristics below mirror the searches of MaxiCP
//! (<https://github.com/aia-uclouvain/maxicp>).

use yanju_core::seqvar::{OP_INSERT, OP_REQUIRE};
use yanju_core::variables::{VarId, Variable, VariableStore};
use yanju_core::{BranchingHeuristic, Decision, DecisionKind, SeqStatus, SeqVar, StateManager};

/// MaxiCP `Searches.firstFailBinary(SeqVar...)` in binary form.
///
/// Picks the unfixed sequence variable with the fewest members, then its
/// insertable node with the fewest insertion points (ties: the first one;
/// a node with none is only picked when it is not required). Decision:
/// insert the node after its first insertion point; refutation: forbid that
/// insertion (`not_between`). When the node has no insertion point left
/// (an optional node), the decision is to exclude it (refutation: require
/// it, which then fails). MaxiCP branches n-ary over the insertion points
/// and a final exclusion; this binary tree enumerates the same sequences,
/// each once.
///
/// Once every sequence variable is fixed, the first unfixed integer
/// variable ([`VariableStore::first_unfixed_int`]) is assigned its minimum.
pub struct SeqFirstFail {
    vars: Vec<VarId>,
    buf: Vec<u32>,
}

impl SeqFirstFail {
    /// Branch over the sequence variables `vars`.
    pub fn new(vars: Vec<VarId>) -> Self {
        SeqFirstFail {
            vars,
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> BranchingHeuristic<S> for SeqFirstFail {
    fn next_decision(&mut self, store: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let mut best: Option<(VarId, usize)> = None;
        for &id in &self.vars {
            let v = store
                .struct_var::<SeqVar<S>>(id)
                .expect("SeqFirstFail: not a SeqVar");
            if yanju_core::StructVar::is_fixed(v) {
                continue;
            }
            let m = v.n_node_with(SeqStatus::Member);
            if best.is_none_or(|(_, b)| m < b) {
                best = Some((id, m));
            }
        }
        let Some((id, _)) = best else {
            return store
                .first_unfixed_int()
                .map(|x| Decision::assign(x.id(), x.min()));
        };
        let v = store.struct_var::<SeqVar<S>>(id).expect("checked above");
        self.buf.resize(v.n_node(), 0);
        let k = v.fill_node(&mut self.buf, SeqStatus::Insertable);
        let mut node = self.buf[0];
        let mut min = v.n_insert(node);
        for &x in &self.buf[1..k] {
            let c = v.n_insert(x);
            if c < min && (c > 0 || !v.is_node(x, SeqStatus::Required)) {
                min = c;
                node = x;
            }
        }
        if v.n_insert(node) == 0 {
            return Some(Decision {
                var_id: id,
                value: i64::from(node),
                kind: DecisionKind::Refute(OP_REQUIRE),
            });
        }
        let n = v.fill_insert(node, &mut self.buf);
        debug_assert!(n > 0);
        Some(Decision {
            var_id: id,
            value: SeqVar::<S>::insert_arg(self.buf[0], node),
            kind: DecisionKind::Refine(OP_INSERT),
        })
    }
}

/// Detour `dist[p][node] + dist[node][q] - dist[p][q]` of inserting `node`
/// between `p` and `q`, computed in `i128` so that no distance matrix can
/// overflow it.
#[inline]
fn detour(dist: &[Vec<i64>], p: u32, node: u32, q: u32) -> i128 {
    let d = |a: u32, b: u32| i128::from(dist[a as usize][b as usize]);
    d(p, node) + d(node, q) - d(p, q)
}

/// Cheapest-insertion branching for routing (MaxiCP `TSPTWSeqVar` search):
/// the insertable node with the fewest insertion points, inserted after the
/// predecessor `p` minimising the detour `dist[p][node] + dist[node][q] -
/// dist[p][q]` (`q` the member after `p`); refutation: `not_between(p,
/// node, q)`. A node without insertion point is excluded first (it is not
/// required, see [`SeqFirstFail`]).
///
/// MaxiCP's example computes the detour with `memberAfter(node)` of the
/// (non-member) node, which is the node itself, so every detour is 0 and
/// the first insertion point is taken; this uses the intended successor.
/// Integer variables are assigned min-first once the sequence is fixed.
pub struct SeqCheapestInsertion {
    var: VarId,
    dist: Vec<Vec<i64>>,
    buf: Vec<u32>,
    pts: Vec<u32>,
}

impl SeqCheapestInsertion {
    /// Branch over the sequence variable `var` with the `n x n` matrix
    /// `dist`.
    pub fn new(var: VarId, dist: Vec<Vec<i64>>) -> Self {
        SeqCheapestInsertion {
            var,
            dist,
            buf: Vec::new(),
            pts: Vec::new(),
        }
    }
}

impl<S: StateManager> BranchingHeuristic<S> for SeqCheapestInsertion {
    fn next_decision(&mut self, store: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let v = store
            .struct_var::<SeqVar<S>>(self.var)
            .expect("SeqCheapestInsertion: not a SeqVar");
        if yanju_core::StructVar::is_fixed(v) {
            return store
                .first_unfixed_int()
                .map(|x| Decision::assign(x.id(), x.min()));
        }
        self.buf.resize(v.n_node(), 0);
        self.pts.resize(v.n_node(), 0);
        let k = v.fill_node(&mut self.buf, SeqStatus::Insertable);
        let node = *self.buf[..k]
            .iter()
            .min_by_key(|&&x| v.n_insert(x))
            .expect("unfixed SeqVar without insertable node");
        let np = v.fill_insert(node, &mut self.pts);
        if np == 0 {
            return Some(Decision {
                var_id: self.var,
                value: i64::from(node),
                kind: DecisionKind::Refute(OP_REQUIRE),
            });
        }
        let pred = *self.pts[..np]
            .iter()
            .min_by_key(|&&p| detour(&self.dist, p, node, v.member_after(p)))
            .expect("np > 0");
        Some(Decision {
            var_id: self.var,
            value: SeqVar::<S>::insert_arg(pred, node),
            kind: DecisionKind::Refine(OP_INSERT),
        })
    }
}

/// Cheapest insertion over several routes (vehicle routing; MaxiCP's DARP
/// search, binary): among `nodes`, the one with the fewest insertion points
/// over all routes, nodes already required in some route first; inserted
/// at the `(route, pred)` of least detour `dist[p][node] + dist[node][q] -
/// dist[p][q]`, refuted by `not_between` there. Once every node of `nodes`
/// is a member, the rest of the routes is settled (insertable nodes
/// excluded), then the integer variables of `times` (per node) in route
/// order, then any integer variable, smallest value first.
pub struct SeqRoutingInsertion {
    routes: Vec<VarId>,
    dist: Vec<Vec<i64>>,
    nodes: Vec<u32>,
    times: Vec<VarId>,
    buf: Vec<u32>,
}

impl SeqRoutingInsertion {
    /// Routes over the same nodes, `dist` over them, the `nodes` to place
    /// and the optional time variable of each node (empty: none).
    pub fn new(
        routes: Vec<VarId>,
        dist: Vec<Vec<i64>>,
        nodes: Vec<u32>,
        times: Vec<VarId>,
    ) -> Self {
        SeqRoutingInsertion {
            routes,
            dist,
            nodes,
            times,
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> BranchingHeuristic<S> for SeqRoutingInsertion {
    fn next_decision(&mut self, store: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let route = |x: VarId| {
            store
                .struct_var::<SeqVar<S>>(x)
                .expect("SeqRoutingInsertion: not a SeqVar")
        };
        let mut best: Option<(bool, usize, u32)> = None;
        for &node in &self.nodes {
            let (mut k, mut required) = (0, false);
            for &x in &self.routes {
                let v = route(x);
                k += v.n_insert(node);
                required |= v.is_node(node, SeqStatus::Required);
            }
            let key = (!required, k, node);
            if k > 0 && best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        if let Some((_, _, node)) = best {
            let mut choice: Option<(i128, VarId, u32)> = None;
            for &x in &self.routes {
                let v = route(x);
                self.buf.resize(v.n_node(), 0);
                let k = v.fill_insert(node, &mut self.buf);
                for &p in &self.buf[..k] {
                    let cost = detour(&self.dist, p, node, v.member_after(p));
                    if choice.is_none_or(|(c, _, _)| cost < c) {
                        choice = Some((cost, x, p));
                    }
                }
            }
            let (_, x, p) = choice.expect("k > 0");
            return Some(Decision {
                var_id: x,
                value: SeqVar::<S>::insert_arg(p, node),
                kind: DecisionKind::Refine(OP_INSERT),
            });
        }
        for &x in &self.routes {
            if let Some(&node) = route(x).nodes(SeqStatus::Insertable).first() {
                return Some(Decision {
                    var_id: x,
                    value: i64::from(node),
                    kind: DecisionKind::Refute(OP_REQUIRE),
                });
            }
        }
        if !self.times.is_empty() {
            for &x in &self.routes {
                for node in route(x).members_ordered() {
                    let t = store.get_int_var(self.times[node as usize]);
                    if !t.is_fixed() {
                        return Some(Decision::assign(t.id(), t.min()));
                    }
                }
            }
        }
        store
            .first_unfixed_int()
            .map(|x| Decision::assign(x.id(), x.min()))
    }
}
