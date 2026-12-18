// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Régin's domain-consistent (GAC) filtering for `AllDifferent`
//! (J.-C. Régin, "A filtering algorithm for constraints of difference in
//! CSPs", AAAI-94, pp. 362–367, 1994,
//! <https://cdn.aaai.org/AAAI/1994/AAAI94-055.pdf>). Used by
//! [`AllDifferent`](crate::AllDifferent) at
//! [`AllDiffLevel::Domain`](crate::AllDiffLevel::Domain).
//!
//! Value graph: variables on one side, values of the current domains on the
//! other, an edge `(x, v)` per `v ∈ D(x)`.
//!
//! 1. Maximum matching covering every variable (Kuhn augmenting paths,
//!    iterative DFS, greedy pre-pass), recomputed from scratch on every call.
//!    No covering matching ⇒ `Failure`.
//! 2. Residual graph: unmatched edges `x → v`, matched edges `v → x`. An
//!    unmatched edge belongs to some maximum matching iff `x` and `v` are in
//!    the same strongly connected component, or `v` reaches a free value
//!    (even alternating path). SCCs and "reaches a free value" are computed in
//!    one iterative Tarjan pass (no recursion).
//! 3. Every other unmatched edge is removed.
//!
//! Complexity per call: matching O(n·E) worst case (greedy first, then an
//! O(E) augmenting-path search per variable left free), SCC + pruning
//! O(n + V + E), where
//! `E = Σ|D(x)|` and `V` = number of distinct values. Value lookup is O(1)
//! through a dense table when the value union is compact, binary search
//! otherwise.
//!
//! Memory: the value graph is implicit (edges are read from the domains), so
//! the buffers are O(n + V). The value union is built without materialising
//! the `Σ|D|` multiset: overlapping domain hulls are OR-ed into a bitmap
//! when it is no larger than the edge count, and merged value by value
//! otherwise (wide or sparse clusters, e.g. Discrete domains spanning the
//! whole `i64` range; see `domain_union`). Time stays
//! Ω(E) per call (the SCC pass walks every edge; the pruning pass only probes
//! the values that reach no free value when `V > 4n`), so this level is meant
//! for moderate domains: 32 variables over `[0, 4·10^6)` cost ~0.8 s and
//! ~130 MB per first call in release, where `ValueElim` is O(n).
//!
//! Allocation: buffers are (re)built on the first call and whenever a domain
//! holds a value outside the indexed union (only possible after `pop()`
//! restored values that were already gone at the first call; the union only
//! grows, so this happens a bounded number of times). Every other call is
//! allocation-free.
//!
//! No state influences the pruning: the value index only maps values to
//! slots and the matching is rebuilt each call, so the owning propagator is
//! `is_stateless()`. (A warm start from the previous matching was measured
//! on n-queens(12): no gain over the scratch rebuild, and it would forbid the
//! stateless skip, which is worth ~30% there.)

use std::{cmp::Reverse, collections::BinaryHeap};

use yanju_core::{
    domain::{PropagResult, MAX_DOMAIN_WIDTH},
    state::StateManager,
    variables::{VarId, VariableStore},
};

const NONE: u32 = u32::MAX;

/// Result of an internal step that may hit a value outside the index.
enum Step<T> {
    Ok(T),
    /// A domain holds a value not in `vals`: rebuild the index and retry.
    Missing,
}

/// Preallocated scratch buffers of Régin GAC for one `AllDifferent`.
pub(crate) struct Regin {
    /// `vars` repeats a `VarId`: `x != x` can never hold.
    dup: bool,
    /// Sorted distinct values of the indexed union.
    vals: Vec<i64>,
    /// Dense lookup `dense[v - lo]` (empty when the union is too sparse).
    dense: Vec<u32>,
    lo: i64,
    /// Matching: variable → value index, value index → variable.
    var_match: Vec<u32>,
    val_match: Vec<u32>,
    /// Augmenting-path DFS: value visit stamps and frames `(var, last value)`.
    seen: Vec<u32>,
    epoch: u32,
    frames: Vec<(u32, Option<i64>)>,
    /// Tarjan over `n + V` nodes (variables first, then values).
    index: Vec<u32>,
    low: Vec<u32>,
    comp: Vec<u32>,
    reach: Vec<bool>,
    on_stack: Vec<bool>,
    stack: Vec<u32>,
    /// Largest number of bytes of scratch held at once by a `rebuild`.
    #[cfg(test)]
    scratch_peak_bytes: usize,
}

impl Regin {
    /// Cold: records whether `vars` has duplicates; buffers are built lazily.
    pub(crate) fn new(vars: &[VarId]) -> Self {
        let mut sorted: Vec<u32> = vars.iter().map(|v| v.0).collect();
        sorted.sort_unstable();
        let dup = sorted.windows(2).any(|w| w[0] == w[1]);
        Regin {
            dup,
            vals: Vec::new(),
            dense: Vec::new(),
            lo: 0,
            var_match: Vec::new(),
            val_match: Vec::new(),
            seen: Vec::new(),
            epoch: 0,
            frames: Vec::new(),
            index: Vec::new(),
            low: Vec::new(),
            comp: Vec::new(),
            reach: Vec::new(),
            on_stack: Vec::new(),
            stack: Vec::new(),
            #[cfg(test)]
            scratch_peak_bytes: 0,
        }
    }

    /// Index of value `v`, or `NONE` if `v` is not in the indexed union.
    #[inline]
    fn lookup(&self, v: i64) -> u32 {
        if self.dense.is_empty() {
            match self.vals.binary_search(&v) {
                Ok(j) => j as u32,
                Err(_) => NONE,
            }
        } else {
            match v.checked_sub(self.lo).and_then(|d| usize::try_from(d).ok()) {
                Some(d) if d < self.dense.len() => self.dense[d],
                _ => NONE,
            }
        }
    }

    /// Cold path: index the union of the indexed values and the current
    /// domains, size every buffer, and drop the (now meaningless) matching.
    fn rebuild<S: StateManager>(&mut self, store: &VariableStore<S>, vars: &[VarId]) {
        let old = std::mem::take(&mut self.vals);
        let (fresh, _union_peak) = domain_union(store, vars);
        let _fresh_bytes = std::mem::size_of_val(fresh.as_slice());
        self.vals = if old.is_empty() {
            fresh
        } else {
            merge_dedup(&old, &fresh)
        };
        #[cfg(test)]
        {
            let held = 8 * (old.capacity() + self.vals.capacity()) + _fresh_bytes;
            self.scratch_peak_bytes = self.scratch_peak_bytes.max(_union_peak).max(held);
        }
        drop(old);
        let nv = self.vals.len();
        let n = vars.len();
        self.dense.clear();
        if let (Some(&lo), Some(&hi)) = (self.vals.first(), self.vals.last()) {
            let width = i128::from(hi) - i128::from(lo) + 1;
            if width <= 4 * nv as i128 + 64 {
                self.lo = lo;
                self.dense.resize(width as usize, NONE);
                for (j, &v) in self.vals.iter().enumerate() {
                    self.dense[(i128::from(v) - i128::from(lo)) as usize] = j as u32;
                }
            }
        }
        let total = n + nv;
        self.var_match.clear();
        self.var_match.resize(n, NONE);
        self.val_match.clear();
        self.val_match.resize(nv, NONE);
        self.seen.clear();
        self.seen.resize(nv, 0);
        self.epoch = 0;
        for buf in [&mut self.index, &mut self.low, &mut self.comp] {
            buf.clear();
            buf.resize(total, NONE);
        }
        self.reach.clear();
        self.reach.resize(total, false);
        self.on_stack.clear();
        self.on_stack.resize(total, false);
        self.frames.clear();
        self.frames.reserve(total);
        self.stack.clear();
        self.stack.reserve(total);
    }

    /// Enforce domain consistency on `vars`.
    pub(crate) fn propagate<S: StateManager>(
        &mut self,
        sm: &mut S,
        store: &mut VariableStore<S>,
        vars: &[VarId],
    ) -> PropagResult {
        if vars.is_empty() {
            return PropagResult::NoChange;
        }
        for &x in vars {
            if store.get_int_var(x).domain().is_empty() {
                return PropagResult::Failure;
            }
        }
        if self.dup {
            return PropagResult::Failure;
        }
        if self.var_match.len() != vars.len() {
            self.rebuild(store, vars);
        }
        loop {
            match self.try_propagate(sm, store, vars) {
                Step::Ok(r) => return r,
                Step::Missing => self.rebuild(store, vars),
            }
        }
    }

    fn try_propagate<S: StateManager>(
        &mut self,
        sm: &mut S,
        store: &mut VariableStore<S>,
        vars: &[VarId],
    ) -> Step<PropagResult> {
        let n = vars.len();
        // 1. Matching, from scratch. Greedy: a free value in the domain.
        self.var_match.fill(NONE);
        self.val_match.fill(NONE);
        for (i, &x) in vars.iter().enumerate() {
            let d = store.get_int_var(x).domain();
            let mut next = d.next_value(i64::MIN);
            while let Some(v) = next {
                let j = self.lookup(v);
                if j == NONE {
                    return Step::Missing;
                }
                if self.val_match[j as usize] == NONE {
                    self.var_match[i] = j;
                    self.val_match[j as usize] = i as u32;
                    break;
                }
                next = v.checked_add(1).and_then(|w| d.next_value(w));
            }
        }
        for i in 0..n {
            if self.var_match[i] == NONE {
                match self.augment(store, vars, i as u32) {
                    Step::Ok(true) => {}
                    Step::Ok(false) => return Step::Ok(PropagResult::Failure),
                    Step::Missing => return Step::Missing,
                }
            }
        }
        // 2. SCCs + reachability of a free value.
        if let Step::Missing = self.tarjan(store, vars) {
            return Step::Missing;
        }
        // 3. Remove the edges in no maximum matching. Every lookup below
        // succeeded during `tarjan` (same domains), and a variable keeps its
        // matched value, so no removal can fail.
        // Only values that reach no free value can lose edges. With many
        // more values than variables (wide domains), list them (in `stack`,
        // empty after `tarjan`) and probe them instead of a larger domain;
        // usually there are none at all and the pass is skipped.
        let mut res = PropagResult::NoChange;
        let probe = self.vals.len() > 4 * n;
        self.stack.clear();
        if probe {
            for j in 0..self.vals.len() {
                if !self.reach[n + j] {
                    self.stack.push(j as u32);
                }
            }
            if self.stack.is_empty() {
                return Step::Ok(res);
            }
        }
        for (i, &x) in vars.iter().enumerate() {
            let mi = self.var_match[i];
            let ci = self.comp[i];
            if probe && self.stack.len() < store.get_int_var(x).domain().size() {
                for k in 0..self.stack.len() {
                    let j = self.stack[k];
                    let v = self.vals[j as usize];
                    if j != mi
                        && self.comp[n + j as usize] != ci
                        && store.get_int_var(x).domain().contains(v)
                    {
                        res = res.combine(store.get_int_var_mut(x).remove(v, sm));
                    }
                }
                continue;
            }
            let mut next = store.get_int_var(x).domain().next_value(i64::MIN);
            while let Some(v) = next {
                let j = self.lookup(v);
                let node = n + j as usize;
                if j != mi && self.comp[node] != ci && !self.reach[node] {
                    res = res.combine(store.get_int_var_mut(x).remove(v, sm));
                }
                next = v
                    .checked_add(1)
                    .and_then(|w| store.get_int_var(x).domain().next_value(w));
            }
        }
        Step::Ok(res)
    }

    /// Kuhn augmenting path from the free variable `root` (iterative DFS).
    /// On success the matching is flipped along the path.
    fn augment<S: StateManager>(
        &mut self,
        store: &VariableStore<S>,
        vars: &[VarId],
        root: u32,
    ) -> Step<bool> {
        if self.epoch == u32::MAX {
            self.seen.fill(0);
            self.epoch = 0;
        }
        self.epoch += 1;
        self.frames.clear();
        self.frames.push((root, None));
        while let Some(&(x, cur)) = self.frames.last() {
            let d = store.get_int_var(vars[x as usize]).domain();
            let nv = match cur {
                None => d.next_value(i64::MIN),
                Some(c) => c.checked_add(1).and_then(|w| d.next_value(w)),
            };
            let Some(v) = nv else {
                self.frames.pop();
                continue;
            };
            if let Some(top) = self.frames.last_mut() {
                top.1 = Some(v);
            }
            let j = self.lookup(v);
            if j == NONE {
                return Step::Missing;
            }
            if self.seen[j as usize] == self.epoch {
                continue;
            }
            self.seen[j as usize] = self.epoch;
            let m = self.val_match[j as usize];
            if m == NONE {
                // Each frame's variable takes the value it is exploring.
                for &(y, c) in &self.frames {
                    if let Some(c) = c {
                        let k = self.lookup(c);
                        self.var_match[y as usize] = k;
                        self.val_match[k as usize] = y;
                    }
                }
                return Step::Ok(true);
            }
            self.frames.push((m, None));
        }
        Step::Ok(false)
    }

    /// Iterative Tarjan on the residual graph from every variable node.
    /// Sets `comp` (SCC id) and `reach` (the node reaches a free value) for
    /// every node reachable from a variable.
    fn tarjan<S: StateManager>(&mut self, store: &VariableStore<S>, vars: &[VarId]) -> Step<()> {
        let n = vars.len();
        let total = n + self.vals.len();
        self.index[..total].fill(NONE);
        self.on_stack[..total].fill(false);
        self.stack.clear();
        self.frames.clear();
        let mut counter = 0u32;
        let mut ncomp = 0u32;
        for root in 0..n {
            if self.index[root] != NONE {
                continue;
            }
            self.visit(root, n, &mut counter);
            while let Some(&(u, cur)) = self.frames.last() {
                let u = u as usize;
                // Next successor of `u`, advancing its cursor.
                let succ = if u < n {
                    let d = store.get_int_var(vars[u]).domain();
                    let mut nv = match cur {
                        None => d.next_value(i64::MIN),
                        Some(c) => c.checked_add(1).and_then(|w| d.next_value(w)),
                    };
                    let mut found = None;
                    while let Some(v) = nv {
                        let j = self.lookup(v);
                        if j == NONE {
                            return Step::Missing;
                        }
                        if j != self.var_match[u] {
                            found = Some((v, n + j as usize));
                            break;
                        }
                        nv = v.checked_add(1).and_then(|w| d.next_value(w));
                    }
                    match found {
                        Some((v, w)) => {
                            if let Some(top) = self.frames.last_mut() {
                                top.1 = Some(v);
                            }
                            Some(w)
                        }
                        None => None,
                    }
                } else if cur.is_none() {
                    if let Some(top) = self.frames.last_mut() {
                        top.1 = Some(0);
                    }
                    let m = self.val_match[u - n];
                    (m != NONE).then_some(m as usize)
                } else {
                    None
                };
                match succ {
                    Some(w) => {
                        if self.index[w] == NONE {
                            self.visit(w, n, &mut counter);
                        } else if self.on_stack[w] {
                            self.low[u] = self.low[u].min(self.index[w]);
                        } else {
                            // `w` is in a completed SCC: its `reach` is final.
                            self.reach[u] |= self.reach[w];
                        }
                    }
                    None => {
                        self.frames.pop();
                        if self.low[u] == self.index[u] {
                            // Pop the SCC rooted at `u`; unify `reach`.
                            let start = self
                                .stack
                                .iter()
                                .rposition(|&s| s as usize == u)
                                .unwrap_or(0);
                            let mut r = false;
                            for &s in &self.stack[start..] {
                                r |= self.reach[s as usize];
                            }
                            for k in start..self.stack.len() {
                                let s = self.stack[k] as usize;
                                self.reach[s] = r;
                                self.comp[s] = ncomp;
                                self.on_stack[s] = false;
                            }
                            self.stack.truncate(start);
                            ncomp += 1;
                        }
                        if let Some(&(p, _)) = self.frames.last() {
                            let p = p as usize;
                            self.low[p] = self.low[p].min(self.low[u]);
                            self.reach[p] |= self.reach[u];
                        }
                    }
                }
            }
        }
        Step::Ok(())
    }

    #[inline]
    fn visit(&mut self, w: usize, n: usize, counter: &mut u32) {
        self.index[w] = *counter;
        self.low[w] = *counter;
        *counter += 1;
        self.reach[w] = w >= n && self.val_match[w - n] == NONE;
        self.on_stack[w] = true;
        self.stack.push(w as u32);
        self.frames.push((w as u32, None));
    }
}

#[cfg(test)]
impl Regin {
    /// Largest `capacity()` (in elements) among the buffers kept between calls.
    pub(crate) fn max_buffer_capacity(&self) -> usize {
        [
            self.vals.capacity(),
            self.dense.capacity(),
            self.var_match.capacity(),
            self.val_match.capacity(),
            self.seen.capacity(),
            self.frames.capacity(),
            self.index.capacity(),
            self.low.capacity(),
            self.comp.capacity(),
            self.reach.capacity(),
            self.on_stack.capacity(),
            self.stack.capacity(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// Number of distinct values currently indexed.
    pub(crate) fn indexed_values(&self) -> usize {
        self.vals.len()
    }

    /// Largest number of bytes of scratch held at once by a `rebuild`.
    pub(crate) fn scratch_peak_bytes(&self) -> usize {
        self.scratch_peak_bytes
    }
}

/// Sorted distinct values of the union of the (non-empty) domains of `vars`,
/// plus the peak number of bytes of scratch held while computing it.
///
/// Never materialises the `Σ|D|` multiset. The domain hulls `[min, max]` are
/// sorted and grouped into clusters of overlapping hulls, and far-apart
/// domains never share a cluster. A cluster whose span is at most
/// `MAX_DOMAIN_WIDTH` and needs no more bitmap words than it has edges
/// (`Σ|D|`, which the matching walks anyway) is OR-ed into a bitmap over its
/// span (whole words for a domain that is an interval, value by value
/// otherwise) and read out in order. Any other cluster — wide or sparse,
/// e.g. Discrete domains whose hulls cover the whole `i64` range — is merged
/// by value with a heap of one cursor per domain (`next_value`), so no
/// memory proportional to the span is ever allocated.
/// Time O(n log n + Σ min(width/64, |D|·log n)); scratch O(n + V) besides
/// bitmaps no larger than the edge count.
fn domain_union<S: StateManager>(store: &VariableStore<S>, vars: &[VarId]) -> (Vec<i64>, usize) {
    let mut hulls: Vec<(i64, i64, u32)> = vars
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let d = store.get_int_var(x).domain();
            (d.min(), d.max(), i as u32)
        })
        .collect();
    hulls.sort_unstable();
    let mut out: Vec<i64> = Vec::new();
    let mut bits: Vec<u64> = Vec::new();
    let mut peak = 0usize;
    // Offset of `v >= lo` from `lo`; both lie in one bitmap cluster, whose
    // span is at most `MAX_DOMAIN_WIDTH` (see above).
    let off = |v: i64, lo: i64| (i128::from(v) - i128::from(lo)) as usize;
    let mut k = 0;
    while k < hulls.len() {
        let lo = hulls[k].0;
        let mut hi = hulls[k].1;
        let mut e = k + 1;
        while e < hulls.len() && hulls[e].0 <= hi {
            hi = hi.max(hulls[e].1);
            e += 1;
        }
        let width = (i128::from(hi) - i128::from(lo) + 1) as u128;
        let edges: u128 = hulls[k..e]
            .iter()
            .map(|&(_, _, i)| store.get_int_var(vars[i as usize]).domain().size() as u128)
            .sum();
        if width > u128::from(MAX_DOMAIN_WIDTH) || width.div_ceil(64) > edges {
            // Wide or sparse cluster: k-way merge of the live values.
            let mut heap = BinaryHeap::with_capacity(e - k);
            heap.extend(hulls[k..e].iter().map(|&(a, _, i)| Reverse((a, i))));
            while let Some(Reverse((v, i))) = heap.pop() {
                if out.last() != Some(&v) {
                    out.push(v);
                }
                let d = store.get_int_var(vars[i as usize]).domain();
                if let Some(next) = v.checked_add(1).and_then(|w| d.next_value(w)) {
                    heap.push(Reverse((next, i)));
                }
            }
            let held = std::mem::size_of_val(hulls.as_slice())
                + 8 * (bits.capacity() + out.capacity())
                + std::mem::size_of::<Reverse<(i64, u32)>>() * heap.capacity();
            peak = peak.max(held);
            k = e;
            continue;
        }
        bits.clear();
        bits.resize((off(hi, lo) + 1).div_ceil(64), 0);
        for &(a, b, i) in &hulls[k..e] {
            let d = store.get_int_var(vars[i as usize]).domain();
            if d.size() == off(b, a) + 1 {
                set_range(&mut bits, off(a, lo), off(b, lo));
            } else {
                for v in d.iter() {
                    let r = off(v, lo);
                    bits[r / 64] |= 1u64 << (r % 64);
                }
            }
        }
        out.reserve(bits.iter().map(|w| w.count_ones() as usize).sum());
        for (wi, &w) in bits.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let r = wi * 64 + w.trailing_zeros() as usize;
                w &= w - 1;
                out.push((i128::from(lo) + r as i128) as i64);
            }
        }
        let held = std::mem::size_of_val(hulls.as_slice()) + 8 * (bits.capacity() + out.capacity());
        peak = peak.max(held);
        k = e;
    }
    (out, peak)
}

/// Sets bits `a..=b` of `bits`, a word at a time.
fn set_range(bits: &mut [u64], a: usize, b: usize) {
    let (wa, wb) = (a / 64, b / 64);
    let ma = !0u64 << (a % 64);
    let mb = !0u64 >> (63 - b % 64);
    if wa == wb {
        bits[wa] |= ma & mb;
        return;
    }
    bits[wa] |= ma;
    bits[wa + 1..wb].fill(!0);
    bits[wb] |= mb;
}

/// Sorted union without duplicates of two sorted, duplicate-free slices.
fn merge_dedup(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        out.push(x.min(y));
        i += usize::from(x <= y);
        j += usize::from(y <= x);
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}
