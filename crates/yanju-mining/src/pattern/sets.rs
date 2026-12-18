// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Pattern-set constraints on arrays of itemset variables (the report's
//! Appendix A.1-A.2: an array of pattern variables with composition
//! constraints; pattern-set mining as in L. De Raedt, A. Zimmermann,
//! "Constraint-based pattern set mining", SDM 2007): coverage, maximum
//! pairwise overlap, and a symmetry-breaking order. `C_i` is the cover of
//! the required items of `P_i` (an upper bound of the cover of every
//! completion) and `L_i` the cover of its required and possible items (a
//! lower bound).

use super::ItemsetPatternVar;
use crate::util::try_prop;
use yanju_core::variables::VariableStore;
use yanju_core::{PropId, PropagResult, Propagator, StateManager, StructVar, VarId};
use yanju_propagators::bitset::BitSet;
use yanju_propagators::lex::{lex_filter, CAN0, CAN1};

type Iv<S> = ItemsetPatternVar<S>;

fn var<S: StateManager>(store: &VariableStore<S>, v: VarId) -> Option<&Iv<S>> {
    store.struct_var::<Iv<S>>(v)
}

fn var_mut<S: StateManager>(store: &mut VariableStore<S>, v: VarId) -> Option<&mut Iv<S>> {
    store.struct_var_mut::<Iv<S>>(v)
}

fn res(changed: bool) -> PropagResult {
    if changed {
        PropagResult::Changed
    } else {
        PropagResult::NoChange
    }
}

/// `|∪_i cover(P_i)| >= θ`, anti-monotone under component refinement:
/// fail when `|∪_i C_i| < θ`; refute an item `e` of `P_j` when
/// `|(C_j ∩ T_e) ∪ ⋃_{i≠j} C_i| < θ` (extension consistency for this
/// constraint). Idempotent (refutations change no cover).
pub struct Coverage {
    id: PropId,
    scope: Vec<VarId>,
    theta: usize,
    others: BitSet,
    tmp: BitSet,
    buf: Vec<u32>,
}

impl Coverage {
    pub fn new(id: PropId, vars: Vec<VarId>, theta: usize, n_trans: usize) -> Self {
        Coverage {
            id,
            scope: vars,
            theta,
            others: BitSet::new(n_trans),
            tmp: BitSet::new(n_trans),
            buf: Vec::new(),
        }
    }
}

impl<S: StateManager> Propagator<S> for Coverage {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut changed = false;
        for j in 0..self.scope.len() {
            // union of the other covers
            self.others.map_words(|_| 0);
            for (i, &v) in self.scope.iter().enumerate() {
                if i != j {
                    or_fail!(var(store, v)).cover().copy_into(&mut self.tmp);
                    self.others.or_assign(&self.tmp);
                }
            }
            let vj = or_fail!(var_mut(store, self.scope[j]));
            vj.cover().copy_into(&mut self.tmp);
            self.tmp.or_assign(&self.others);
            if self.tmp.count() < self.theta {
                return PropagResult::Failure;
            }
            let base = self.others.count();
            if base >= self.theta {
                continue; // the others already cover enough
            }
            self.buf.clear();
            self.buf.extend_from_slice(vj.possible());
            for &e in &self.buf {
                // |(C_j ∩ T_e) \ others| + |others|
                let gain = vj
                    .cover()
                    .intersect_count2(vj.column(e), complement_of(&self.others, &mut self.tmp));
                if base + gain < self.theta {
                    try_prop!(vj.exclude(e, sm), changed);
                }
            }
        }
        res(changed)
    }
    crate::util::prop_common!("Coverage", scope: scope, idempotent: true);
    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL
    }
}

/// `out = complement of a` (same universe); returns `out`.
fn complement_of<'a>(a: &BitSet, out: &'a mut BitSet) -> &'a BitSet {
    out.map_words(|_| 0);
    out.or_assign(a);
    out.complement();
    out
}

/// `|cover(P_a) ∩ cover(P_b)| <= k`, monotone under refinement (covers only
/// shrink): fail when `|L_a ∩ L_b| > k` (every pair of completions overlaps
/// at least that much); exact once both are fixed (`L = C`). Re-run when a
/// kernel grows or a possible item is removed (`L` grows).
pub struct MaxOverlap {
    id: PropId,
    scope: [VarId; 2],
    k: usize,
    la: BitSet,
    lb: BitSet,
}

impl MaxOverlap {
    pub fn new(id: PropId, a: VarId, b: VarId, k: usize, n_trans: usize) -> Self {
        MaxOverlap {
            id,
            scope: [a, b],
            k,
            la: BitSet::new(n_trans),
            lb: BitSet::new(n_trans),
        }
    }
}

fn lower_cover<S: StateManager>(v: &Iv<S>, out: &mut BitSet) {
    v.cover().copy_into(out);
    for &i in v.possible() {
        out.and_assign(v.column(i));
    }
}

impl<S: StateManager> Propagator<S> for MaxOverlap {
    fn propagate(&mut self, _sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        lower_cover(or_fail!(var(store, self.scope[0])), &mut self.la);
        lower_cover(or_fail!(var(store, self.scope[1])), &mut self.lb);
        self.la.and_assign(&self.lb);
        if self.la.count() > self.k {
            PropagResult::Failure
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("MaxOverlap", scope: scope, idempotent: true);
    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

/// Symmetry breaking `min(P_a) < min(P_b)` (smallest item ids).
/// Incomplete: it also removes the sets whose patterns share their smallest
/// item (e.g. `{a, b}`, `{a, c}`); [`LexLess`] is the complete symmetry
/// breaking. Fails when both minima are known and out of order (a minimum
/// is known once the variable is fixed, or when a required item is smaller
/// than every possible one).
pub struct MinItemOrder {
    id: PropId,
    scope: [VarId; 2],
}

impl MinItemOrder {
    pub fn new(id: PropId, a: VarId, b: VarId) -> Self {
        MinItemOrder { id, scope: [a, b] }
    }
}

/// `(lowest possible value of min(P), highest possible value)`.
fn min_range<S: StateManager>(v: &Iv<S>) -> (u32, u32) {
    let mr = v.required().iter().copied().min().unwrap_or(u32::MAX);
    let mo = v.possible().iter().copied().min().unwrap_or(u32::MAX);
    let lo = mr.min(mo);
    let hi = if v.is_fixed() || mr < mo {
        mr.min(mo)
    } else {
        mr
    };
    (lo, hi)
}

impl<S: StateManager> Propagator<S> for MinItemOrder {
    fn propagate(&mut self, _sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        // min(P_a) >= la and min(P_b) <= hb: infeasible when la >= hb.
        let (la, _) = min_range(or_fail!(var(store, self.scope[0])));
        let (_, hb) = min_range(or_fail!(var(store, self.scope[1])));
        if la >= hb {
            PropagResult::Failure
        } else {
            PropagResult::NoChange
        }
    }
    crate::util::prop_common!("MinItemOrder", scope: scope, idempotent: true);
    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

/// Symmetry breaking for a pattern set: `P_a <lex P_b` (strict: distinct
/// patterns) or `P_a <=lex P_b` on the 0/1
/// characteristic vectors over the item ids `1..n_items` (item 1 most
/// significant), as the lexicographic constraints of T. Guns, S. Nijssen,
/// L. De Raedt, "k-Pattern set mining under constraints", IEEE TKDE 25(2),
/// 2013. Domain consistent ([`lex_filter`], the filtering of A. M. Frisch,
/// B. Hnich, Z. Kiziltan, I. Miguel, T. Walsh, "Global constraints for
/// lexicographic orderings", CP 2002,
/// <https://doi.org/10.1007/3-540-46135-3_7>): items are required or
/// excluded at the first position where the two patterns are not known to
/// agree. Each set of patterns is found once.
pub struct LexLess {
    id: PropId,
    scope: [VarId; 2],
    strict: bool,
    bx: Vec<u8>,
    by: Vec<u8>,
    /// The masks before `lex_filter` (buffers reused across calls).
    ox: Vec<u8>,
    oy: Vec<u8>,
}

impl LexLess {
    pub fn new(id: PropId, a: VarId, b: VarId, strict: bool) -> Self {
        LexLess {
            id,
            scope: [a, b],
            strict,
            bx: Vec::new(),
            by: Vec::new(),
            ox: Vec::new(),
            oy: Vec::new(),
        }
    }
}

fn item_masks<S: StateManager>(v: &Iv<S>, out: &mut Vec<u8>) {
    out.clear();
    out.extend((1..v.n_items() as u32).map(|i| {
        if v.is_required(i) {
            CAN1
        } else if v.is_possible(i) {
            CAN0 | CAN1
        } else {
            CAN0
        }
    }));
}

impl<S: StateManager> Propagator<S> for LexLess {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        item_masks(or_fail!(var(store, self.scope[0])), &mut self.bx);
        item_masks(or_fail!(var(store, self.scope[1])), &mut self.by);
        self.ox.clone_from(&self.bx);
        self.oy.clone_from(&self.by);
        if !lex_filter(&mut self.bx, &mut self.by, self.strict) {
            return PropagResult::Failure;
        }
        // `lex_filter` only narrows masks: the items to decide are those
        // whose mask changed (the others match the variable already). With
        // the same variable on both sides, an item the x pass excludes and
        // the y pass must require has a changed mask on both sides, so the
        // require fails. Comparing with the saved masks is a sequential scan;
        // deciding every single-value mask cost an out-of-line call per
        // decided item.
        let mut changed = false;
        for (k, (new, old)) in [(&self.bx, &self.ox), (&self.by, &self.oy)]
            .into_iter()
            .enumerate()
        {
            let v = or_fail!(var_mut(store, self.scope[k]));
            for (i, (&m, &o)) in (1u32..).zip(new.iter().zip(old)) {
                if m != o {
                    if m == CAN1 {
                        try_prop!(v.require(i, sm), changed);
                    } else if m == CAN0 {
                        try_prop!(v.exclude(i, sm), changed);
                    }
                }
            }
        }
        res(changed)
    }
    crate::util::prop_common!("LexLess", scope: scope, idempotent: true);
    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}

/// Concept learning with a pattern set (T. Guns, S. Nijssen, L. De Raedt,
/// "k-Pattern set mining under constraints", IEEE TKDE 2013; the
/// disjunctive circuit of the author's paper: J. O. R. Aoga, S. Nijssen,
/// P. Schaus, "Modeling pattern set mining using Boolean circuits", CP
/// 2019, <https://doi.org/10.1007/978-3-030-30048-7_36>; report Appendix
/// A.4): a transaction is predicted positive
/// when some `P_i` covers it; `err = |Pos \ U| + |Neg ∩ U|` with
/// `U = ∪_i cover(P_i)`.
///
/// Bounded: completions cover between `L_i` and `C_i`, so
/// `err >= |Pos \ ∪ C_i| + |Neg ∩ ∪ L_i|` (`min(err)`); exact once every
/// `P_i` is fixed. A possible item `e` of `P_j` is refuted when the bound
/// with `C_j ∩ T_e` in place of `C_j` exceeds `max(err)` (`L_j` already
/// lies in `T_e`).
pub struct ConceptError {
    id: PropId,
    /// The pattern variables, then `err`.
    scope: Vec<VarId>,
    k: usize,
    pos: BitSet,
    neg: BitSet,
    uc: BitSet,
    ul: BitSet,
    others: BitSet,
    tmp: BitSet,
    buf: Vec<u32>,
}

impl ConceptError {
    /// `pos`: the positive transactions (the others are negative).
    pub fn new(id: PropId, vars: Vec<VarId>, err: VarId, pos: BitSet) -> Self {
        let n = pos.universe();
        let mut neg = BitSet::new(n);
        neg.or_assign(&pos);
        neg.complement();
        let k = vars.len();
        let mut scope = vars;
        scope.push(err);
        ConceptError {
            id,
            scope,
            k,
            pos,
            neg,
            uc: BitSet::new(n),
            ul: BitSet::new(n),
            others: BitSet::new(n),
            tmp: BitSet::new(n),
            buf: Vec::new(),
        }
    }
}

/// `|pos \ u| + |neg ∩ l|` (`pos`, `neg` partition the transactions).
fn bound(pos: &BitSet, neg: &BitSet, u: &BitSet, l: &BitSet) -> usize {
    let missed: usize = pos
        .words()
        .iter()
        .zip(u.words())
        .map(|(&p, &x)| (p & !x).count_ones() as usize)
        .sum();
    let wrong: usize = neg
        .words()
        .iter()
        .zip(l.words())
        .map(|(&q, &x)| (q & x).count_ones() as usize)
        .sum();
    missed + wrong
}

impl<S: StateManager> Propagator<S> for ConceptError {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let err = self.scope[self.k];
        let vars = &self.scope[..self.k];
        self.uc.map_words(|_| 0);
        self.ul.map_words(|_| 0);
        let mut all_fixed = true;
        for &v in vars {
            let x = or_fail!(var(store, v));
            all_fixed &= x.is_fixed();
            x.cover().copy_into(&mut self.tmp);
            self.uc.or_assign(&self.tmp);
            lower_cover(x, &mut self.tmp);
            self.ul.or_assign(&self.tmp);
        }
        let lb = bound(&self.pos, &self.neg, &self.uc, &self.ul);
        let mut changed = false;
        let e = store.get_int_var_mut(err);
        try_prop!(e.update_min(lb as i64, sm), changed);
        if all_fixed {
            try_prop!(e.update_max(lb as i64, sm), changed);
            return res(changed);
        }
        let max_err = store.get_int_var(err).max();
        for j in 0..self.k {
            // ∪_{i≠j} C_i
            self.others.map_words(|_| 0);
            for (i, &v) in vars.iter().enumerate() {
                if i != j {
                    or_fail!(var(store, v)).cover().copy_into(&mut self.tmp);
                    self.others.or_assign(&self.tmp);
                }
            }
            let vj = or_fail!(var_mut(store, vars[j]));
            self.buf.clear();
            self.buf.extend_from_slice(vj.possible());
            for &it in &self.buf {
                vj.cover().copy_into(&mut self.tmp);
                self.tmp.and_assign(vj.column(it));
                self.tmp.or_assign(&self.others);
                if bound(&self.pos, &self.neg, &self.tmp, &self.ul) as i64 > max_err {
                    try_prop!(vj.exclude(it, sm), changed);
                }
            }
        }
        res(changed)
    }
    crate::util::prop_common!("ConceptError", scope: scope, idempotent: false);
    fn subscriptions(&self) -> u32 {
        yanju_core::events::KERNEL | yanju_core::events::REMOVAL
    }
}
