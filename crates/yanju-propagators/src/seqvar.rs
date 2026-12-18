// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Constraints over insertion-based sequence variables ([`SeqVar`]), ported
//! from MaxiCP (MIT, UCLouvain, <https://github.com/aia-uclouvain/maxicp>):
//! [`Distance`], [`TransitionTimes`], [`Precedence`], [`SubSequence`],
//! [`relaxed_sequence`], [`Cumulative`], [`Duration`], [`VisitOnce`] and
//! [`Load`].
//!
//! Sequence variables and their constraints come from A. Delecluse,
//! P. Schaus, P. Van Hentenryck, "Sequence variables for routing problems",
//! CP 2022, LIPIcs 235, pp. 19:1–19:17,
//! <https://doi.org/10.4230/LIPIcs.CP.2022.19>.
//!
//! The propagators recompute their filtering from the current domains at
//! every call (MaxiCP's incremental per-node sub-constraint of
//! `TransitionTimes` is not ported; see `docs/dev/design/seqvar.md`). They are
//! not idempotent: an insertion forced by a removal can enable more
//! filtering, so the fix-point re-runs them until nothing changes.

use crate::util::{from_changed, op, prop_common};
use yanju_core::variables::{PropId, VarId, VariableStore};
use yanju_core::{
    Flip, PropagResult, Propagator, SeqStatus, SeqVar, SeqView, Solver, StateManager,
};

/// Create a [`SeqVar`] over `n` nodes from `start` to `end` in `solver`
/// (at depth 0) and return its id.
pub fn add_seq_var<S: StateManager>(
    solver: &mut Solver<S>,
    n: usize,
    start: u32,
    end: u32,
) -> VarId {
    let v = SeqVar::new(n, start, end, solver.state_manager_mut());
    solver.store_mut().add_struct_var(Box::new(v))
}

/// The first pair `(i, j)` and detour node `k` with
/// `dist[i][k] + extra[k] + dist[k][j] < dist[i][j]`, if any. Both
/// constraints assume the triangle inequality (with the service times for
/// [`TransitionTimes`]); MaxiCP prints a warning when it does not hold,
/// since solutions may then be lost.
pub fn triangle_violation(
    dist: &[Vec<i64>],
    extra: Option<&[i64]>,
) -> Option<(usize, usize, usize)> {
    let n = dist.len();
    for i in 0..n {
        for j in 0..dist[i].len().min(n) {
            for k in 0..n {
                let e = extra.map_or(0, |x| x[k]);
                if dist[i][k].saturating_add(e).saturating_add(dist[k][j]) < dist[i][j] {
                    return Some((i, j, k));
                }
            }
        }
    }
    None
}

/// MaxiCP `Distance`: `total` is the sum of `dist` over the consecutive
/// members of the sequence `seq` once it is fixed.
///
/// Filtering: `total >= ` the length of the current partial sequence; an
/// insertion `p -> node -> q` whose detour
/// `dist[p][node] + dist[node][q] - dist[p][q]` exceeds `max(total) -`
/// the current length is removed (`not_between`). Assumes the triangle
/// inequality ([`triangle_violation`]): with it, inserting more nodes never
/// shortens a sequence.
pub struct Distance {
    id: PropId,
    seq: VarId,
    total: VarId,
    dist: Vec<Vec<i64>>,
    scope: [VarId; 2],
    nodes: Vec<u32>,
    preds: Vec<u32>,
}

impl Distance {
    /// `dist` is an `n x n` matrix over the nodes of `seq`.
    pub fn new(id: PropId, seq: VarId, dist: Vec<Vec<i64>>, total: VarId) -> Self {
        let n = dist.len();
        Distance {
            id,
            seq,
            total,
            dist,
            scope: [seq, total],
            nodes: vec![0; n],
            preds: vec![0; n],
        }
    }
}

impl<S: StateManager> Propagator<S> for Distance {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (v, mut ints) = store
            .struct_and_ints_mut::<SeqVar<S>>(self.seq)
            .expect("Distance: not a SeqVar");
        let mut changed = false;
        let m = v.fill_node(&mut self.nodes, SeqStatus::MemberOrdered);
        let d: i64 = self.nodes[..m]
            .windows(2)
            .map(|w| self.dist[w[0] as usize][w[1] as usize])
            .sum();
        let total = ints.get_mut(self.total);
        if yanju_core::StructVar::is_fixed(v) {
            op!(@changed changed, total.assign(d, sm));
            return from_changed(changed);
        }
        op!(@changed changed, total.update_min(d, sm));
        let max_detour = total.max().saturating_sub(d);
        let k = v.fill_node(&mut self.nodes, SeqStatus::Insertable);
        for i in 0..k {
            let node = self.nodes[i];
            let np = v.fill_insert(node, &mut self.preds);
            for &p in &self.preds[..np] {
                if !v.is_node(p, SeqStatus::Member) {
                    continue;
                }
                let q = v.member_after(p);
                let (p_, n_, q_) = (p as usize, node as usize, q as usize);
                let detour = self.dist[p_][n_] + self.dist[n_][q_] - self.dist[p_][q_];
                if detour > max_detour {
                    op!(@changed changed, v.not_between(p, node, q, sm));
                }
            }
        }
        from_changed(changed)
    }

    prop_common!("SeqDistance", idempotent: false, stateless: false);
}

/// MaxiCP `TransitionTimes`: `time[i]` is the visit (start of service) time
/// of node `i`; along the sequence, `time[next] >= time[i] + service[i] +
/// dist[i][next]` (waiting is allowed). Excluded nodes leave their time
/// free.
///
/// Filtering, as MaxiCP:
/// * forward / backward bound updates of the member times along the partial
///   sequence;
/// * an insertion `p -> node -> q` is removed when `node` cannot be reached
///   in time from `p`, or `q` cannot be reached in time after serving
///   `node`;
/// * for a required node not yet inserted, its time window shrinks to the
///   earliest arrival / latest departure over its remaining insertions.
///
/// Assumes the triangle inequality with the service times
/// ([`triangle_violation`]).
pub struct TransitionTimes {
    id: PropId,
    seq: VarId,
    time: Vec<VarId>,
    dist: Vec<Vec<i64>>,
    service: Option<Vec<i64>>,
    scope: Vec<VarId>,
    nodes: Vec<u32>,
    preds: Vec<u32>,
}

impl TransitionTimes {
    /// `time` has one variable per node of `seq`, `dist` is `n x n`,
    /// `service` (optional) has one duration per node.
    pub fn new(
        id: PropId,
        seq: VarId,
        time: Vec<VarId>,
        dist: Vec<Vec<i64>>,
        service: Option<Vec<i64>>,
    ) -> Self {
        let n = time.len();
        assert_eq!(dist.len(), n, "TransitionTimes: one distance row per node");
        assert!(service.as_ref().is_none_or(|s| s.len() == n));
        let mut scope = vec![seq];
        scope.extend_from_slice(&time);
        TransitionTimes {
            id,
            seq,
            time,
            dist,
            service,
            scope,
            nodes: vec![0; n],
            preds: vec![0; n],
        }
    }

    #[inline]
    fn svc(&self, node: u32) -> i64 {
        self.service.as_ref().map_or(0, |s| s[node as usize])
    }

    #[inline]
    fn d(&self, a: u32, b: u32) -> i64 {
        self.dist[a as usize][b as usize]
    }
}

impl<S: StateManager> Propagator<S> for TransitionTimes {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let (v, mut ints) = store
            .struct_and_ints_mut::<SeqVar<S>>(self.seq)
            .expect("TransitionTimes: not a SeqVar");
        let mut changed = false;
        let tv = |n: u32| self.time[n as usize];
        // Forward: earliest times.
        let m = v.fill_node(&mut self.nodes, SeqStatus::MemberOrdered);
        let mut pred = self.nodes[0];
        let mut t = ints.get(tv(pred)).min().saturating_add(self.svc(pred));
        for i in 1..m {
            let cur = self.nodes[i];
            t = t.saturating_add(self.d(pred, cur));
            op!(@changed changed, ints.get_mut(tv(cur)).update_min(t, sm));
            t = t.max(ints.get(tv(cur)).min()).saturating_add(self.svc(cur));
            pred = cur;
        }
        // Backward: latest times.
        let mut succ = self.nodes[m - 1];
        let mut t = ints.get(tv(succ)).max();
        for i in (0..m - 1).rev() {
            let cur = self.nodes[i];
            t = t.saturating_sub(self.d(cur, succ).saturating_add(self.svc(cur)));
            op!(@changed changed, ints.get_mut(tv(cur)).update_max(t, sm));
            t = ints.get(tv(cur)).max();
            succ = cur;
        }
        // Insertions (and time windows of the required insertable nodes).
        let k = v.fill_node(&mut self.nodes, SeqStatus::Insertable);
        for i in 0..k {
            let node = self.nodes[i];
            if !v.is_node(node, SeqStatus::Insertable) {
                continue; // inserted or excluded by an earlier removal
            }
            let required = v.is_node(node, SeqStatus::Required);
            let np = v.fill_insert(node, &mut self.preds);
            let mut earliest = i64::MAX;
            let mut latest = i64::MIN;
            for j in 0..np {
                let p = self.preds[j];
                if !v.is_node(p, SeqStatus::Member) || !v.has_insert(p, node) {
                    continue;
                }
                let q = v.member_after(p);
                let reach = ints
                    .get(tv(p))
                    .min()
                    .saturating_add(self.svc(p))
                    .saturating_add(self.d(p, node));
                let (tn, tq) = (ints.get(tv(node)), ints.get(tv(q)));
                let depart = reach.max(tn.min()).saturating_add(self.svc(node));
                if reach > tn.max() || depart.saturating_add(self.d(node, q)) > tq.max() {
                    op!(@changed changed, v.not_between(p, node, q, sm));
                } else if required {
                    earliest = earliest.min(reach);
                    let leave = tq
                        .max()
                        .saturating_sub(self.svc(node))
                        .saturating_sub(self.d(node, q));
                    latest = latest.max(leave);
                }
            }
            // `earliest > latest` only when no insertion is left, which has
            // inserted or excluded the node (or failed) above.
            if required && v.is_node(node, SeqStatus::Insertable) && earliest <= latest {
                let x = ints.get_mut(tv(node));
                op!(@changed changed, x.update_min(earliest, sm));
                op!(@changed changed, x.update_max(latest, sm));
            }
        }
        from_changed(changed)
    }

    prop_common!("SeqTransitionTimes", idempotent: false, stateless: false);
}

/// Keep every node of `order` that is insertable in `v` between the
/// members of `order` around it: walking `order` (then `v`'s end), the
/// insertable nodes met since the last member `pred` must go after `pred`
/// and before the next member. Nodes neither insertable nor member
/// (excluded) are skipped. Shared by [`Precedence`] and [`SubSequence`]
/// (MaxiCP `filterBasedOnOrderInserted` / `enforcePrecedence`).
fn keep_between<S: StateManager>(
    v: &mut SeqVar<S>,
    order: &[u32],
    pending: &mut Vec<u32>,
    sm: &mut S,
) -> PropagResult {
    let mut changed = false;
    let (start, end) = (v.start(), v.end());
    pending.clear();
    let mut pred = start;
    for i in 0..=order.len() {
        let node = order.get(i).copied().unwrap_or(end);
        if v.is_node(node, SeqStatus::Insertable) {
            pending.push(node);
        } else if v.is_node(node, SeqStatus::Member) {
            for &x in pending.iter() {
                op!(@changed changed, v.not_between(start, x, pred, sm));
                op!(@changed changed, v.not_between(node, x, end, sm));
            }
            pred = node;
            pending.clear();
        }
    }
    from_changed(changed)
}

/// MaxiCP `Precedence`: the nodes of `order` that are in the sequence
/// appear in that relative order (other nodes may come between them).
/// With `together`, the nodes of `order` are all in the sequence or all
/// out of it.
///
/// Filtering, as MaxiCP:
/// * the members of `order` must follow each other in the sequence;
/// * an insertable node of `order` goes between the members of `order`
///   around it;
/// * a required (or, with `together`, any) insertable node `order[i]`
///   bounds the others: `order[j > i]` comes after the first member it can
///   follow, and `order[j < i]` before the last member it can precede.
///
/// Unlike MaxiCP (which posts reified `Equal` constraints), `together` is
/// enforced inside the propagator: once one node of `order` is required
/// (excluded), all are required (excluded). An insertable node of `order`
/// without insertion point is excluded when not required, and is a
/// failure when required.
pub struct Precedence {
    id: PropId,
    seq: VarId,
    scope: [VarId; 1],
    order: Vec<u32>,
    together: bool,
    members: Vec<u32>,
    pending: Vec<u32>,
}

impl Precedence {
    /// `order` lists distinct nodes of `seq`.
    pub fn new(id: PropId, seq: VarId, order: Vec<u32>, together: bool) -> Self {
        Precedence {
            id,
            seq,
            scope: [seq],
            order,
            together,
            members: Vec::new(),
            pending: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for Precedence {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        use SeqStatus::*;
        let v = store
            .struct_var_mut::<SeqVar<S>>(self.seq)
            .expect("Precedence: not a SeqVar");
        let mut changed = false;
        let order = &self.order;
        if self.together {
            let req = order.iter().any(|&x| v.is_node(x, Required));
            let exc = order.iter().any(|&x| v.is_node(x, Excluded));
            if req && exc {
                return PropagResult::Failure;
            }
            for &x in order {
                if req {
                    op!(@changed changed, v.require(x, sm));
                } else if exc {
                    op!(@changed changed, v.exclude(x, sm));
                }
            }
        }
        if order.iter().filter(|&&x| v.is_node(x, NotExcluded)).count() <= 1 {
            return from_changed(changed);
        }
        if order.iter().any(|&x| v.is_node(x, Member)) {
            self.members.resize(v.n_node(), 0);
            let m = v.fill_node(&mut self.members, MemberOrdered);
            let (mut idx, mut common) = (0, 0);
            for &x in order {
                if v.is_node(x, Member) {
                    while idx < m && self.members[idx] != x {
                        idx += 1;
                    }
                    if idx == m {
                        return PropagResult::Failure;
                    }
                    common += 1;
                }
            }
            if common == order.len() {
                return from_changed(changed);
            }
            op!(@changed changed, keep_between(v, order, &mut self.pending, sm));
        }
        let (start, end) = (v.start(), v.end());
        for i in 0..order.len() {
            let node = order[i];
            let bounding = |v: &SeqVar<S>| {
                v.is_node(node, InsertableRequired)
                    || (self.together && v.is_node(node, Insertable))
            };
            if !bounding(v) {
                continue;
            }
            if v.n_insert(node) == 0 {
                if v.is_node(node, Required) {
                    return PropagResult::Failure;
                }
                op!(@changed changed, v.exclude(node, sm));
                continue;
            }
            if i + 1 < order.len() {
                let mut cur = start;
                while !v.has_insert(cur, node) {
                    cur = v.member_after(cur);
                    if cur == end {
                        return PropagResult::Failure;
                    }
                }
                for &later in &order[i + 1..] {
                    op!(@changed changed, v.not_between(start, later, cur, sm));
                }
            }
            if i > 0 && bounding(v) {
                let mut cur = end;
                while !v.has_edge(node, cur) {
                    cur = v.member_before(cur);
                    if cur == start {
                        return PropagResult::Failure;
                    }
                }
                for &earlier in order[..i].iter().rev() {
                    op!(@changed changed, v.not_between(cur, earlier, end, sm));
                }
            }
        }
        from_changed(changed)
    }

    prop_common!("SeqPrecedence", idempotent: false, stateless: false);
}

/// MaxiCP `SubSequence`: every node of `sub` is in `main`, and the order
/// of `sub` appears in `main` (other nodes of `main` may come between).
/// Both sequence variables range over the same `n` nodes.
///
/// Filtering, as MaxiCP: a node required in `sub` is required in `main`;
/// a node excluded from `main` is excluded from `sub` (MaxiCP posts these
/// as reified implications); the common members must be in the same
/// order; the members of each sequence keep the insertable nodes of the
/// other between the members around them.
pub struct SubSequence {
    id: PropId,
    main: VarId,
    sub: VarId,
    scope: [VarId; 2],
    a: Vec<u32>,
    b: Vec<u32>,
    pending: Vec<u32>,
}

impl SubSequence {
    /// `sub` must appear within `main`.
    pub fn new(id: PropId, main: VarId, sub: VarId) -> Self {
        SubSequence {
            id,
            main,
            sub,
            scope: [main, sub],
            a: Vec::new(),
            b: Vec::new(),
            pending: Vec::new(),
        }
    }
}

fn get<S: StateManager>(store: &mut VariableStore<S>, id: VarId) -> &mut SeqVar<S> {
    store.struct_var_mut::<SeqVar<S>>(id).expect("not a SeqVar")
}

impl<S: StateManager> Propagator<S> for SubSequence {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        use SeqStatus::*;
        let mut changed = false;
        let n = get(store, self.main).n_node();
        assert_eq!(
            n,
            get(store, self.sub).n_node(),
            "SubSequence: node counts differ"
        );
        self.a.resize(n, 0);
        self.b.resize(n, 0);
        // Presence: required in sub => required in main; excluded from
        // main => excluded from sub.
        let k = get(store, self.sub).fill_node(&mut self.a, Required);
        let main = get(store, self.main);
        for &x in &self.a[..k] {
            op!(@changed changed, main.require(x, sm));
        }
        let k = main.fill_node(&mut self.b, Excluded);
        let sub = get(store, self.sub);
        for &x in &self.b[..k] {
            op!(@changed changed, sub.exclude(x, sm));
        }
        // The common members are in the same order.
        let ks = sub.fill_node(&mut self.b, MemberOrdered);
        let main = get(store, self.main);
        let km = main.fill_node(&mut self.a, MemberOrdered);
        let mut idx = 0;
        for &x in &self.b[..ks] {
            if main.is_node(x, Member) {
                while idx < km && self.a[idx] != x {
                    idx += 1;
                }
                if idx == km {
                    return PropagResult::Failure;
                }
            }
        }
        // The order of main onto sub, then of sub onto main.
        let sub = get(store, self.sub);
        op!(@changed changed, keep_between(sub, &self.a[..km], &mut self.pending, sm));
        let ks = sub.fill_node(&mut self.b, MemberOrdered);
        let main = get(store, self.main);
        op!(@changed changed, keep_between(main, &self.b[..ks], &mut self.pending, sm));
        from_changed(changed)
    }

    prop_common!("SeqSubSequence", idempotent: false, stateless: false);
}

/// MaxiCP `RelaxedSequence` (a one-shot posting, typically for LNS):
/// insert, in order, the nodes of `ordered` that are not `relaxed`, each
/// right after the previous kept one. `ordered` starts with `v`'s start,
/// ends with its end and lists distinct nodes (panics otherwise, as
/// MaxiCP's `IllegalArgumentException`).
///
/// A kept node that is already a member must follow the previous kept one
/// (`Failure` otherwise); MaxiCP skips such a node without checking.
pub fn relaxed_sequence<S: StateManager>(
    v: &mut SeqVar<S>,
    ordered: &[u32],
    relaxed: impl Fn(u32) -> bool,
    sm: &mut S,
) -> PropagResult {
    assert_eq!(
        ordered.first(),
        Some(&v.start()),
        "ordered must start at the start node"
    );
    assert_eq!(
        ordered.last(),
        Some(&v.end()),
        "ordered must end at the end node"
    );
    let mut seen = vec![false; v.n_node()];
    for &x in ordered {
        assert!(
            !std::mem::replace(&mut seen[x as usize], true),
            "node {x} repeated in ordered"
        );
    }
    let mut changed = false;
    let mut cur = v.start();
    for &x in &ordered[1..ordered.len() - 1] {
        if !relaxed(x) {
            op!(@changed changed, v.insert(cur, x, sm));
            cur = x;
        }
    }
    from_changed(changed)
}

/// Add a [`Cumulative`] over `seq` with, as MaxiCP, a
/// `Precedence(together)` per activity (`starts[i]` before `ends[i]`, both
/// in or both out). Returns nothing: the propagators are registered in
/// `solver`.
pub fn add_cumulative<S: StateManager>(
    solver: &mut Solver<S>,
    seq: VarId,
    starts: &[u32],
    ends: &[u32],
    load: &[i64],
    capacity: i64,
) {
    for (&s, &e) in starts.iter().zip(ends) {
        let id = PropId(solver.constraint_scopes().count() as u32);
        solver.add_constraint(Precedence::new(id, seq, vec![s, e], true));
    }
    let id = PropId(solver.constraint_scopes().count() as u32);
    solver.add_constraint(Cumulative::new(
        id,
        seq,
        starts.to_vec(),
        ends.to_vec(),
        load.to_vec(),
        capacity,
    ));
}

/// MaxiCP `Cumulative`: activity `i` takes `load[i]` of a resource of
/// `capacity` from the visit of `starts[i]` until (excluded) the visit of
/// `ends[i]` (a pickup and its delivery). At every visit and on every arc
/// the load is at most `capacity`. Post with [`add_cumulative`], which
/// also posts the `Precedence(together)` of each activity, as MaxiCP does.
///
/// Filtering, as MaxiCP:
/// * a load profile over the members, from the activities that are fully
///   in the sequence and from the inserted half of the partial ones, up to
///   the first place where the missing half could go; an overload fails;
/// * the missing half of a partial activity cannot go past a member where
///   adding its load overloads the profile;
/// * for an activity not yet in the sequence whose load can overload the
///   profile, a pickup (delivery) insertion is removed unless some delivery
///   (pickup) insertion closes it without crossing an overloaded arc.
///
/// MaxiCP keeps the fully excluded activities out of a reversible sparse
/// set; this skips them at each call instead.
pub struct Cumulative {
    id: PropId,
    seq: VarId,
    scope: [VarId; 1],
    starts: Vec<u32>,
    ends: Vec<u32>,
    load: Vec<i64>,
    capacity: i64,
    order: Vec<u32>,
    at: Vec<i64>,
    after: Vec<i64>,
    before: Vec<i64>,
    max_load: i64,
    partial: Vec<usize>,
    closest: Vec<u32>,
    start_pos: Vec<bool>,
    end_pos: Vec<bool>,
    active: Vec<usize>,
}

impl Cumulative {
    /// Activities `(starts[i], ends[i], load[i])` (distinct start and end,
    /// non-negative loads). Panics on malformed input, as MaxiCP's
    /// `IllegalArgumentException`.
    pub fn new(
        id: PropId,
        seq: VarId,
        starts: Vec<u32>,
        ends: Vec<u32>,
        load: Vec<i64>,
        capacity: i64,
    ) -> Self {
        assert_eq!(
            starts.len(),
            ends.len(),
            "every activity needs a start and an end"
        );
        assert!(load.len() >= starts.len(), "every activity needs a load");
        for i in 0..starts.len() {
            assert!(load[i] >= 0, "negative load");
            assert_ne!(
                starts[i], ends[i],
                "an activity starts and ends at the same node"
            );
        }
        let k = starts.len();
        Cumulative {
            id,
            seq,
            scope: [seq],
            starts,
            ends,
            load,
            capacity,
            order: Vec::new(),
            at: Vec::new(),
            after: Vec::new(),
            before: Vec::new(),
            max_load: 0,
            partial: Vec::new(),
            closest: vec![0; k],
            start_pos: Vec::new(),
            end_pos: Vec::new(),
            active: Vec::new(),
        }
    }

    /// Add `l` to `arr[node]`; false on overload.
    fn add(&mut self, which: u8, node: u32, l: i64) -> bool {
        let arr = match which {
            0 => &mut self.at,
            1 => &mut self.after,
            _ => &mut self.before,
        };
        let v = arr[node as usize] + l;
        if v > self.capacity {
            return false;
        }
        arr[node as usize] = v;
        self.max_load = self.max_load.max(v);
        true
    }

    /// Build the profile; false on overload or on an activity that cannot
    /// be closed.
    fn build<S: StateManager>(&mut self, v: &SeqVar<S>) -> bool {
        use SeqStatus::*;
        const AT: u8 = 0;
        const AFTER: u8 = 1;
        const BEFORE: u8 = 2;
        self.partial.clear();
        self.max_load = 0;
        for &node in &self.order {
            let i = node as usize;
            (self.at[i], self.after[i], self.before[i]) = (0, 0, 0);
        }
        let (first, last) = (v.start(), v.end());
        for a in 0..self.starts.len() {
            let (s, e, l) = (self.starts[a], self.ends[a], self.load[a]);
            let (sm, em) = (v.is_node(s, Member), v.is_node(e, Member));
            if sm && em {
                let mut node = s;
                while node != e {
                    if !self.add(AT, node, l) || !self.add(AFTER, node, l) {
                        return false;
                    }
                    node = v.member_after(node);
                    if node == first || !self.add(BEFORE, node, l) {
                        return false;
                    }
                }
            } else if sm {
                self.partial.push(a);
                let mut node = s;
                if !self.add(AT, node, l) {
                    return false;
                }
                while !v.has_insert(node, e) {
                    if !self.add(AFTER, node, l) {
                        return false;
                    }
                    node = v.member_after(node);
                    if node == first || !self.add(BEFORE, node, l) || !self.add(AT, node, l) {
                        return false;
                    }
                }
                self.closest[a] = v.member_after(node);
            } else if em {
                self.partial.push(a);
                if !self.add(BEFORE, e, l) {
                    return false;
                }
                let mut node = v.member_before(e);
                while !v.has_insert(node, s) {
                    if !self.add(AFTER, node, l)
                        || !self.add(AT, node, l)
                        || !self.add(BEFORE, node, l)
                    {
                        return false;
                    }
                    node = v.member_before(node);
                    if node == last {
                        return false;
                    }
                }
                self.closest[a] = node;
            }
        }
        true
    }

    /// The peak load of a member visit and its incoming arc.
    fn peak(&self, node: u32) -> i64 {
        self.at[node as usize].max(self.before[node as usize])
    }
}

impl<S: StateManager> Propagator<S> for Cumulative {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        use SeqStatus::*;
        let v = store
            .struct_var_mut::<SeqVar<S>>(self.seq)
            .expect("Cumulative: not a SeqVar");
        let n = v.n_node();
        if self.at.len() != n {
            self.at = vec![0; n];
            self.after = vec![0; n];
            self.before = vec![0; n];
        }
        let (first, last) = (v.start(), v.end());
        let mut changed = false;
        'rebuild: loop {
            self.order.resize(n, 0);
            let m = v.fill_node(&mut self.order, MemberOrdered);
            self.order.truncate(m);
            if !self.build(v) {
                return PropagResult::Failure;
            }
            // Partially inserted activities.
            for k in 0..self.partial.len() {
                let a = self.partial[k];
                let (s, e, l) = (self.starts[a], self.ends[a], self.load[a]);
                if v.is_node(s, Member) {
                    let mut node = self.closest[a];
                    while node != first {
                        if self.peak(node) + l > self.capacity {
                            op!(@changed changed, v.not_between(node, e, last, sm));
                            if v.is_node(e, Member) {
                                continue 'rebuild;
                            }
                        }
                        node = v.member_after(node);
                    }
                } else {
                    let mut node = self.closest[a];
                    while node != last {
                        if self.peak(node) + l > self.capacity {
                            op!(@changed changed, v.not_between(first, s, node, sm));
                            if v.is_node(s, Member) {
                                continue 'rebuild;
                            }
                        }
                        node = v.member_before(node);
                    }
                }
            }
            // Activities not inserted at all.
            for a in 0..self.starts.len() {
                let (s, e, l) = (self.starts[a], self.ends[a], self.load[a]);
                if v.is_node(s, Member)
                    || v.is_node(e, Member)
                    || (v.is_node(s, Excluded) && v.is_node(e, Excluded))
                    || l + self.max_load <= self.capacity
                {
                    continue;
                }
                let cap = self.capacity - l;
                let m = self.order.len();
                self.start_pos.clear();
                self.start_pos.resize(m, true);
                self.end_pos.clear();
                self.end_pos.resize(m, true);
                self.active.clear();
                let mut can_close = false;
                for pos in 0..m {
                    let node = self.order[pos];
                    if v.has_insert(node, s) {
                        self.active.push(pos);
                        can_close = true;
                    }
                    if self.after[node as usize] > cap {
                        self.active.clear();
                        can_close = false;
                    }
                    if can_close && v.has_insert(node, e) {
                        self.end_pos[pos] = false;
                        for &p in &self.active {
                            self.start_pos[p] = false;
                        }
                        self.active.clear();
                    }
                }
                for pos in 0..m.saturating_sub(1) {
                    let (p, q) = (self.order[pos], self.order[pos + 1]);
                    if self.end_pos[pos] {
                        op!(@changed changed, v.not_between(p, e, q, sm));
                    }
                    if self.start_pos[pos] {
                        op!(@changed changed, v.not_between(p, s, q, sm));
                    }
                }
                if v.n_node_with(Member) != m {
                    continue 'rebuild;
                }
            }
            return from_changed(changed);
        }
    }

    prop_common!("SeqCumulative", idempotent: false, stateless: false);
}

/// Theta-tree over tasks ranked by earliest start: the earliest
/// completion time of the inserted set, `max` over subsets of
/// `min est + sum of durations`. From P. Vilím, "O(n log n) filtering
/// algorithms for unary resource constraint", CPAIOR 2004, LNCS 3011,
/// pp. 335–347, <https://doi.org/10.1007/978-3-540-24664-0_23>.
#[derive(Default)]
struct ThetaTree {
    size: usize,
    sum: Vec<i64>,
    ect: Vec<i64>,
}

impl ThetaTree {
    /// Empty the tree, with room for `n` leaves.
    fn reset(&mut self, n: usize) {
        self.size = n.max(1).next_power_of_two();
        self.sum.clear();
        self.sum.resize(2 * self.size, 0);
        self.ect.clear();
        self.ect.resize(2 * self.size, i64::MIN);
    }

    fn insert(&mut self, rank: usize, est: i64, dur: i64) {
        let mut i = self.size + rank;
        self.sum[i] = dur;
        self.ect[i] = est.saturating_add(dur);
        while i > 1 {
            i /= 2;
            let (l, r) = (2 * i, 2 * i + 1);
            self.sum[i] = self.sum[l] + self.sum[r];
            self.ect[i] = self.ect[r].max(self.ect[l].saturating_add(self.sum[r]));
        }
    }

    fn ect(&self) -> i64 {
        self.ect[1]
    }
}

/// MaxiCP `Duration` over start-time integer variables: node `i` is a task
/// starting at `start[i]` that lasts `duration[i]`; along the sequence the
/// tasks do not overlap (`start[next] >= start[i] + duration[i]`).
/// Excluded nodes leave their start free.
///
/// Filtering, as MaxiCP:
/// * forward / backward bounds along the members;
/// * removal of an insertion `p -> node -> q` where `node` cannot start
///   before `p` ends, or cannot end before `q` must start; the window of a
///   required insertable node shrinks to its insertions;
/// * edge finding along the sequence with a Theta-tree: a node starts
///   after the earliest completion of everything that must precede it
///   (the members before it and the required nodes that must be inserted
///   before it), and the mirror bound on the latest end.
///
/// MaxiCP's tasks are optional intervals tied to the node status; here an
/// insertable node that is not required keeps its window, and is excluded
/// when a bound shows it cannot be in the sequence. The backward pass is
/// the forward one on the [`Flip`] view with mirrored times, as MaxiCP.
pub struct Duration {
    id: PropId,
    seq: VarId,
    start: Vec<VarId>,
    duration: Vec<i64>,
    scope: Vec<VarId>,
    lr: Buffers,
}

/// Work buffers of [`Duration`].
#[derive(Default)]
struct Buffers {
    fwd: Vec<u32>,
    order: Vec<u32>,
    pos: Vec<usize>,
    buf: Vec<u32>,
    preds: Vec<u32>,
    est: Vec<i64>,
    new_est: Vec<i64>,
    sorted: Vec<u32>,
    rank: Vec<usize>,
    theta: ThetaTree,
    /// Bucket of each insertable node by earliest insertion position
    /// (`NONE` if it has no insertion), and of each required one by latest.
    e_of: Vec<u32>,
    l_of: Vec<u32>,
    earliest: Buckets,
    mandatory: Buckets,
}

/// Nodes grouped by bucket in compressed form (counting sort): bucket `b`
/// is `items[start[b]..start[b + 1]]`, in insertion order. Reused across
/// calls, so filling it does not allocate once the sizes are reached.
#[derive(Default)]
struct Buckets {
    start: Vec<u32>,
    fill: Vec<u32>,
    items: Vec<u32>,
}

impl Buckets {
    /// No bucket for this node.
    const NONE: u32 = u32::MAX;

    /// Fill `nb` buckets with the nodes `xs` (bucket `of[x]`, skipped if
    /// `NONE`), keeping the order of `xs` inside each bucket.
    fn build(&mut self, nb: usize, xs: &[u32], of: &[u32]) {
        self.start.clear();
        self.start.resize(nb + 1, 0);
        for &x in xs {
            let b = of[x as usize];
            if b != Self::NONE {
                self.start[b as usize + 1] += 1;
            }
        }
        for b in 0..nb {
            self.start[b + 1] += self.start[b];
        }
        self.fill.clear();
        self.fill.extend_from_slice(&self.start[..nb]);
        self.items.resize(self.start[nb] as usize, 0);
        for &x in xs {
            let b = of[x as usize];
            if b != Self::NONE {
                let at = &mut self.fill[b as usize];
                self.items[*at as usize] = x;
                *at += 1;
            }
        }
    }

    /// The nodes of bucket `b`.
    #[inline]
    fn get(&self, b: usize) -> &[u32] {
        &self.items[self.start[b] as usize..self.start[b + 1] as usize]
    }
}

impl Duration {
    /// `start[i]` and `duration[i] >= 0` for every node of `seq`.
    pub fn new(id: PropId, seq: VarId, start: Vec<VarId>, duration: Vec<i64>) -> Self {
        assert_eq!(start.len(), duration.len());
        assert!(duration.iter().all(|&d| d >= 0), "negative duration");
        let mut scope = vec![seq];
        scope.extend(&start);
        Duration {
            id,
            seq,
            start,
            duration,
            scope,
            lr: Buffers::default(),
        }
    }
}

impl Buffers {
    /// MaxiCP `LeftToRightFiltering.filter` on `est` along the view `v`
    /// (the sequence for earliest starts, its [`Flip`] for mirrored latest
    /// ends): `new_est[x]` for the members and the insertable nodes, from
    /// the members before them and the required nodes that must be
    /// inserted before them.
    fn left_to_right<V: SeqView>(&mut self, v: &V, dur: &[i64]) {
        use SeqStatus::*;
        let n = v.n_node();
        // Member positions along the view.
        self.order.resize(n, 0);
        let m = v.fill_node(&mut self.order, MemberOrdered);
        self.order.truncate(m);
        self.pos.resize(n, 0);
        for (p, &x) in self.order.iter().enumerate() {
            self.pos[x as usize] = p;
        }
        // Insertable nodes by earliest insertion position; the required
        // ones also by latest (inserted before the member there).
        self.buf.resize(n, 0);
        self.preds.resize(n, 0);
        self.e_of.resize(n, Buckets::NONE);
        self.l_of.resize(n, Buckets::NONE);
        let k = v.fill_node(&mut self.buf, Insertable);
        for &x in &self.buf[..k] {
            let (i, np) = (x as usize, v.fill_insert(x, &mut self.preds));
            if np == 0 {
                self.e_of[i] = Buckets::NONE;
                self.l_of[i] = Buckets::NONE;
                continue;
            }
            let ps = self.preds[..np].iter().map(|&p| self.pos[p as usize]);
            let (e, l) = ps.fold((usize::MAX, 0), |(e, l), q| (e.min(q), l.max(q + 1)));
            // e, l ≤ m < n ≤ u32::MAX (node ids are u32).
            self.e_of[i] = e.min(m) as u32;
            self.l_of[i] = if v.is_node(x, Required) {
                l.min(m) as u32
            } else {
                Buckets::NONE
            };
        }
        self.earliest.build(m + 1, &self.buf[..k], &self.e_of);
        self.mandatory.build(m + 1, &self.buf[..k], &self.l_of);
        let (earliest, mandatory) = (&self.earliest, &self.mandatory);
        let order = &self.order;
        self.new_est.clear();
        self.new_est.extend_from_slice(&self.est);
        // Ranks of the required nodes by earliest start.
        self.buf.resize(n, 0);
        let k = v.fill_node(&mut self.buf, Required);
        self.sorted.clear();
        self.sorted.extend_from_slice(&self.buf[..k]);
        let est = &self.est;
        self.sorted.sort_by_key(|&x| est[x as usize]);
        self.rank.resize(n, 0);
        for (r, &x) in self.sorted.iter().enumerate() {
            self.rank[x as usize] = r;
        }
        self.theta.reset(self.sorted.len());
        let first = order[0];
        self.theta.insert(
            self.rank[first as usize],
            est[first as usize],
            dur[first as usize],
        );
        for &x in earliest.get(0) {
            let i = x as usize;
            self.new_est[i] = est[i].max(self.theta.ect());
        }
        // `order` holds the `m` members.
        for (pos, &node) in order.iter().enumerate().skip(1) {
            for &x in mandatory.get(pos) {
                let i = x as usize;
                self.theta.insert(self.rank[i], est[i], dur[i]);
            }
            let node = node as usize;
            self.new_est[node] = est[node].max(self.theta.ect());
            self.theta.insert(self.rank[node], est[node], dur[node]);
            for &x in earliest.get(pos) {
                let i = x as usize;
                self.new_est[i] = est[i].max(self.theta.ect());
            }
        }
    }
}

impl<S: StateManager> Propagator<S> for Duration {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        use SeqStatus::*;
        let (v, mut ints) = store
            .struct_and_ints_mut::<SeqVar<S>>(self.seq)
            .expect("Duration: not a SeqVar");
        let n = v.n_node();
        let mut changed = false;
        let tv = |i: u32| self.start[i as usize];
        let dur = |i: u32| self.duration[i as usize];
        self.lr.fwd.resize(n, 0);
        let m = v.fill_node(&mut self.lr.fwd, MemberOrdered);
        self.lr.fwd.truncate(m);
        // Bounds along the members.
        for w in 1..m {
            let (a, b) = (self.lr.fwd[w - 1], self.lr.fwd[w]);
            let end_min = ints.get(tv(a)).min().saturating_add(dur(a));
            op!(@changed changed, ints.get_mut(tv(b)).update_min(end_min, sm));
        }
        for w in (0..m.saturating_sub(1)).rev() {
            let (a, b) = (self.lr.fwd[w], self.lr.fwd[w + 1]);
            let start_max = ints.get(tv(b)).max().saturating_sub(dur(a));
            op!(@changed changed, ints.get_mut(tv(a)).update_max(start_max, sm));
        }
        // Insertions and windows of the insertable nodes.
        self.lr.buf.resize(n, 0);
        self.lr.preds.resize(n, 0);
        let k = v.fill_node(&mut self.lr.buf, Insertable);
        for i in 0..k {
            let node = self.lr.buf[i];
            let np = v.fill_insert(node, &mut self.lr.preds);
            let (mut lo, mut hi) = (i64::MAX, i64::MIN);
            for &p in &self.lr.preds[..np] {
                if !v.has_insert(p, node) {
                    continue;
                }
                let q = v.member_after(p);
                let (tp, tn, tq) = (ints.get(tv(p)), ints.get(tv(node)), ints.get(tv(q)));
                let p_end = tp.min().saturating_add(dur(p));
                let n_end = p_end.max(tn.min()).saturating_add(dur(node));
                if p_end > tn.max() || n_end > tq.max() {
                    op!(@changed changed, v.not_between(p, node, q, sm));
                    continue;
                }
                lo = lo.min(p_end);
                hi = hi.max(tq.max());
            }
            if v.is_node(node, InsertableRequired) {
                if lo == i64::MAX {
                    return PropagResult::Failure;
                }
                let t = ints.get_mut(tv(node));
                op!(@changed changed, t.update_min(lo, sm));
                op!(@changed changed, t.update_max(hi.saturating_sub(dur(node)), sm));
            }
        }
        if v.n_node_with(Member) != m {
            // An insertion was forced: positions are stale, run again.
            return PropagResult::Changed;
        }
        // Edge finding, forward on earliest starts.
        self.lr.est.resize(n, 0);
        for x in 0..n as u32 {
            self.lr.est[x as usize] = ints.get(tv(x)).min();
        }
        self.lr.left_to_right(&*v, &self.duration);
        for x in 0..n as u32 {
            if v.is_node(x, Excluded) || self.lr.new_est[x as usize] == self.lr.est[x as usize] {
                continue;
            }
            let lb = self.lr.new_est[x as usize];
            if v.is_node(x, Required) {
                op!(@changed changed, ints.get_mut(tv(x)).update_min(lb, sm));
            } else if lb > ints.get(tv(x)).max() {
                op!(@changed changed, v.exclude(x, sm));
            }
        }
        if v.n_node_with(Member) != m {
            return PropagResult::Changed;
        }
        // Backward: the same on the flipped sequence, with mirrored latest
        // ends.
        for x in 0..n as u32 {
            self.lr.est[x as usize] = -ints.get(tv(x)).max().saturating_add(dur(x));
        }
        self.lr.left_to_right(&Flip(&*v), &self.duration);
        for x in 0..n as u32 {
            if v.is_node(x, Excluded) || self.lr.new_est[x as usize] == self.lr.est[x as usize] {
                continue;
            }
            let ub = (-self.lr.new_est[x as usize]).saturating_sub(dur(x));
            if v.is_node(x, Required) {
                op!(@changed changed, ints.get_mut(tv(x)).update_max(ub, sm));
            } else if ub < ints.get(tv(x)).min() {
                op!(@changed changed, v.exclude(x, sm));
            }
        }
        from_changed(changed)
    }

    prop_common!("SeqDuration", idempotent: false, stateless: false);
}

/// Each node of `nodes` is in exactly one of the sequence variables
/// `routes` (vehicle routing: every request served by one vehicle). MaxiCP
/// models it as a sum of the presence booleans equal to 1.
///
/// Filtering: a node required in one route is excluded from the others
/// (two required: failure); a node excluded from all routes but one is
/// required there (from all: failure).
pub struct VisitOnce {
    id: PropId,
    routes: Vec<VarId>,
    nodes: Vec<u32>,
}

impl VisitOnce {
    /// `routes` range over the same nodes.
    pub fn new(id: PropId, routes: Vec<VarId>, nodes: Vec<u32>) -> Self {
        VisitOnce { id, routes, nodes }
    }
}

impl<S: StateManager> Propagator<S> for VisitOnce {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        use SeqStatus::*;
        let mut changed = false;
        for &node in &self.nodes {
            let (mut req, mut open, mut n_req, mut n_open) = (0, 0, 0, 0);
            for (r, &x) in self.routes.iter().enumerate() {
                let v = get(store, x);
                if v.is_node(node, Required) {
                    req = r;
                    n_req += 1;
                }
                if v.is_node(node, NotExcluded) {
                    open = r;
                    n_open += 1;
                }
            }
            if n_req > 1 || n_open == 0 {
                return PropagResult::Failure;
            }
            if n_req == 1 {
                for (r, &x) in self.routes.iter().enumerate() {
                    if r != req {
                        op!(@changed changed, get(store, x).exclude(node, sm));
                    }
                }
            } else if n_open == 1 {
                op!(@changed changed, get(store, self.routes[open]).require(node, sm));
            }
        }
        from_changed(changed)
    }

    prop_common!("SeqVisitOnce", scope: routes, idempotent: false, stateless: false);
}

/// The weights of the nodes in the sequence sum to at most `capacity`
/// (delivery-only vehicle capacity; not in MaxiCP, which models loads with
/// [`Cumulative`]). Weights are non-negative.
///
/// Filtering: the required nodes fit; a node that is not required and
/// whose weight exceeds the remaining capacity is excluded.
pub struct Load {
    id: PropId,
    seq: VarId,
    scope: [VarId; 1],
    weight: Vec<i64>,
    capacity: i64,
}

impl Load {
    /// `weight[i] >= 0` for every node of `seq`.
    pub fn new(id: PropId, seq: VarId, weight: Vec<i64>, capacity: i64) -> Self {
        assert!(weight.iter().all(|&w| w >= 0), "negative weight");
        Load {
            id,
            seq,
            scope: [seq],
            weight,
            capacity,
        }
    }
}

impl<S: StateManager> Propagator<S> for Load {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        use SeqStatus::*;
        let v = get(store, self.seq);
        let n = v.n_node() as u32;
        let used: i64 = (0..n)
            .filter(|&x| v.is_node(x, Required))
            .map(|x| self.weight[x as usize])
            .sum();
        let left = self.capacity - used;
        if left < 0 {
            return PropagResult::Failure;
        }
        let mut changed = false;
        for x in 0..n {
            if v.is_node(x, Possible) && self.weight[x as usize] > left {
                op!(@changed changed, v.exclude(x, sm));
            }
        }
        from_changed(changed)
    }

    prop_common!("SeqLoad", idempotent: true, stateless: false);
}
