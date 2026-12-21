// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! The four algorithms of [`super::BinaryAc`] over a [`Ctx`]. Side `0` is
//! `x`, side `1` is `y`; values are indexed over the hulls. Reversible
//! entries (bit-packed, `Ctx::ent` / `Ctx::set_ent`) hold `index + 1`, `0`
//! meaning "none".
//!
//! Entry arrays (`Data::arr[k][s]`, length in brackets):
//!
//! * `Ac2001`: `arr[0][s]` = `Last[s, i]` [`n[s]`].
//! * `Ac4`: `arr[0][s]` = `counter[s, i]` [`n[s]`].
//! * `Ac6`: `arr[0][s]` = current support of `(s, i)` [`n[s]`];
//!   `arr[1][s]` = head of the list of the values of side `s` whose current
//!   support is value `j` of the other side [`n[1 - s]`]; `arr[2][s]` =
//!   next value in that list [`n[s]`].

use super::propagator::{Ctx, PEND};
use super::BinaryRelation;
use crate::util::from_changed;
use yanju_core::{domain::PropagResult, state::StateManager};

// ---- AC-3 / AC-2001 --------------------------------------------------------

/// Repeat `revise(x)`, `revise(y)` until a round removes nothing.
fn rounds<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
    revise: fn(&mut Ctx<'_, S, R>, usize) -> PropagResult,
) -> PropagResult {
    let mut changed = false;
    loop {
        let mut removed = false;
        for s in 0..2 {
            match revise(c, s) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => removed = true,
                PropagResult::NoChange => {}
            }
        }
        if !removed {
            return from_changed(changed);
        }
        changed = true;
    }
}

/// AC-3: every value of side `s` scans the other domain for a support.
pub(super) fn revise3<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
    s: usize,
) -> PropagResult {
    let mut res = PropagResult::NoChange;
    let mut cur = c.first(s);
    while let Some(a) = cur {
        if c.scan(s, a, None).is_none() {
            match c.remove(s, a) {
                PropagResult::Failure => return PropagResult::Failure,
                r => res = res.combine(r),
            }
        }
        cur = c.after(s, a);
    }
    res
}

pub(super) fn ac3<S: StateManager, R: BinaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    rounds(c, revise3)
}

/// AC-2001: a value whose `Last` is still in the other domain is supported;
/// otherwise the search resumes after `Last` (from the start if none).
pub(super) fn revise2001<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
    s: usize,
) -> PropagResult {
    let o = 1 - s;
    let base = c.d.arr[0][s];
    let mut res = PropagResult::NoChange;
    let mut cur = c.first(s);
    while let Some(a) = cur {
        let i = c.idx(s, a);
        let last = c.ent(base + i);
        let start = if last == 0 {
            None
        } else {
            let b = c.val(o, last as usize - 1);
            if c.dom(o).contains(b) {
                cur = c.after(s, a);
                continue;
            }
            Some(b)
        };
        match c.scan(s, a, start) {
            Some(b) => {
                let j = c.idx(o, b);
                c.set_ent(base + i, j as u32 + 1);
            }
            None => match c.remove(s, a) {
                PropagResult::Failure => return PropagResult::Failure,
                r => res = res.combine(r),
            },
        }
        cur = c.after(s, a);
    }
    res
}

/// AC-2001. The `Last` entries start at "none" (fresh storage) at the first
/// call, so the first call is AC-3's.
pub(super) fn ac2001<S: StateManager, R: BinaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    rounds(c, revise2001)
}

// ---- AC-4 ------------------------------------------------------------------

/// First call: check every pair of the domains once, build the support lists
/// and the counters, remove the values without support (`x` side, then `y`
/// side) and propagate those removals through the counters.
pub(super) fn ac4_init<S: StateManager, R: BinaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    ac4_build(c);
    // Values without support: `x` side, then `y` side.
    let mut changed = false;
    for s in 0..2 {
        let base = c.d.arr[0][s];
        let mut cur = c.first(s);
        while let Some(v) = cur {
            let i = c.idx(s, v);
            if c.ent(base + i) == 0 {
                if !c.kill(s, i, v) {
                    return PropagResult::Failure;
                }
                changed = true;
            }
            cur = c.after(s, v);
        }
    }
    let r = ac4_process(c);
    if r == PropagResult::Failure {
        return r;
    }
    c.seen_sizes_commit();
    from_changed(changed || r == PropagResult::Changed)
}

/// Check every pair of the domains once; build the support lists, the
/// last-seen copies and the counters (no removal).
fn ac4_build<S: StateManager, R: BinaryRelation>(c: &mut Ctx<'_, S, R>) {
    let n = c.d.n;
    // Pass 1: check every pair of the domains once; record the compatible
    // ones in a bit matrix over the hulls (at most `MAX_PAIRS` bits) and
    // count the degrees.
    let mut ok = vec![0u64; (n[0] * n[1]).div_ceil(64)];
    let mut deg = [vec![0u32; n[0]], vec![0u32; n[1]]];
    let mut total = 0usize;
    let mut ca = c.first(0);
    while let Some(a) = ca {
        let i = c.idx(0, a);
        let mut cb = c.first(1);
        while let Some(b) = cb {
            if c.check(0, a, b) {
                let j = c.idx(1, b);
                let k = i * n[1] + j;
                ok[k / 64] |= 1 << (k % 64);
                deg[0][i] += 1;
                deg[1][j] += 1;
                total += 1;
            }
            cb = c.after(1, b);
        }
        ca = c.after(0, a);
    }
    // Pass 2: CSR lists sized from the degrees, filled from the matrix, both
    // sides in ascending order of the other side.
    for s in 0..2 {
        let off = &mut c.d.off[s];
        off.clear();
        off.reserve_exact(n[s] + 1);
        off.push(0);
        let mut acc = 0u32;
        for &k in &deg[s] {
            acc += k;
            off.push(acc);
        }
        let adj = &mut c.d.adj[s];
        *adj = Vec::new();
        adj.reserve_exact(total);
        adj.resize(total, 0);
    }
    // `slot[j]`: next free slot of the list of `y` index `j`.
    let mut slot: Vec<u32> = c.d.off[1][..n[1]].to_vec();
    let mut fill0 = 0usize;
    for (wi, &word) in ok.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let k = wi * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (i, j) = (k / n[1], k % n[1]);
            c.d.adj[0][fill0] = j as u32;
            fill0 += 1;
            c.d.adj[1][slot[j] as usize] = i as u32;
            slot[j] += 1;
        }
    }
    drop(ok);
    c.list_ops += 2 * total as u64;
    for s in 0..2 {
        c.seen_reset(s);
        let base = c.d.arr[0][s];
        let mut cur = c.first(s);
        while let Some(v) = cur {
            let i = c.idx(s, v);
            c.set_ent(base + i, deg[s][i]);
            cur = c.after(s, v);
        }
    }
}

/// Later calls: the values removed since the last call decrement the
/// counters of the values in their lists; no check.
pub(super) fn ac4_update<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
) -> PropagResult {
    c.delta(0);
    c.delta(1);
    let mut r = ac4_process(c);
    if r == PropagResult::Failure {
        return r;
    }
    // Sides left with counters of 0 by arc revisions ([`ac4_arc`]).
    let mut pending = false;
    for (s, pend) in PEND.into_iter().enumerate() {
        if c.ent(pend) == 0 {
            continue;
        }
        pending = true;
        c.set_ent(pend, 0);
        let base = c.d.arr[0][s];
        let mut cur = c.first(s);
        while let Some(v) = cur {
            let i = c.idx(s, v);
            if c.ent(base + i) == 0 {
                if !c.kill(s, i, v) {
                    return PropagResult::Failure;
                }
                r = PropagResult::Changed;
            }
            cur = c.after(s, v);
        }
    }
    if pending {
        match ac4_process(c) {
            PropagResult::Failure => return PropagResult::Failure,
            r2 => r = r.combine(r2),
        }
    }
    c.seen_sizes_commit();
    r
}

/// Arc revision of side `s` (`ArcRevise`): the first call builds the
/// structures (both sides then pending); later calls read the removals of
/// the other side since its last look and decrement the counters of `s`'s
/// values. A value of `s` whose counter is 0 is taken off the domain only:
/// the revision of the other side reads it as a removal. A pending side is
/// scanned once for counters of 0.
pub(super) fn ac4_arc<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
    s: usize,
    fresh: bool,
) -> PropagResult {
    let o = 1 - s;
    let mut changed = false;
    let base = c.d.arr[0][s];
    if fresh {
        ac4_build(c);
        c.set_ent(PEND[0], 1);
        c.set_ent(PEND[1], 1);
    } else {
        c.delta(o);
        while let Some((so, j)) = c.d.stack.pop() {
            debug_assert_eq!(so as usize, o);
            let j = j as usize;
            let (from, to) = (c.d.off[o][j] as usize, c.d.off[o][j + 1] as usize);
            for k in from..to {
                let i = c.d.adj[o][k] as usize;
                if !c.seen(s, i) {
                    continue;
                }
                let left = c.ent(base + i) - 1;
                c.set_ent(base + i, left);
                c.list_ops += 1;
                if left == 0 {
                    let v = c.val(s, i);
                    match c.remove(s, v) {
                        PropagResult::Failure => return PropagResult::Failure,
                        PropagResult::Changed => changed = true,
                        PropagResult::NoChange => {}
                    }
                }
            }
        }
        c.seen_size_commit(o);
    }
    if c.ent(PEND[s]) != 0 {
        c.set_ent(PEND[s], 0);
        let mut cur = c.first(s);
        while let Some(v) = cur {
            let i = c.idx(s, v);
            if c.ent(base + i) == 0 {
                match c.remove(s, v) {
                    PropagResult::Failure => return PropagResult::Failure,
                    PropagResult::Changed => changed = true,
                    PropagResult::NoChange => {}
                }
            }
            cur = c.after(s, v);
        }
    }
    from_changed(changed)
}

/// Pop the removed values: each one decrements the counter of every value
/// of its list still in the domain; a counter reaching 0 removes its value.
fn ac4_process<S: StateManager, R: BinaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    let mut changed = false;
    while let Some((s, i)) = c.d.stack.pop() {
        let (s, i) = (s as usize, i as usize);
        let o = 1 - s;
        let base = c.d.arr[0][o];
        let (from, to) = (c.d.off[s][i] as usize, c.d.off[s][i + 1] as usize);
        for k in from..to {
            let j = c.d.adj[s][k] as usize;
            if !c.seen(o, j) {
                continue;
            }
            let left = c.ent(base + j) - 1;
            c.set_ent(base + j, left);
            c.list_ops += 1;
            if left == 0 {
                let v = c.val(o, j);
                if !c.kill(o, j, v) {
                    return PropagResult::Failure;
                }
                changed = true;
            }
        }
    }
    from_changed(changed)
}

// ---- AC-6 ------------------------------------------------------------------

/// Make value `j` (other side) the current support of `(s, i)`: record it
/// and push `i` on the list of `j`.
fn ac6_attach<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
    s: usize,
    i: usize,
    j: usize,
) {
    let (cur, head, next) = (c.d.arr[0][s], c.d.arr[1][s], c.d.arr[2][s]);
    c.set_ent(cur + i, j as u32 + 1);
    let h = c.ent(head + j);
    c.set_ent(next + i, h);
    c.set_ent(head + j, i as u32 + 1);
    c.list_ops += 1;
}

/// First call: the first support of each value of `x` in ascending order
/// (unsupported values removed at once), then of each value of `y` over the
/// reduced `x`; then the removals hand their dependents new supports.
pub(super) fn ac6_init<S: StateManager, R: BinaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    let mut changed = false;
    for s in 0..2 {
        c.seen_reset(s);
    }
    for s in 0..2 {
        let o = 1 - s;
        let mut cur = c.first(s);
        while let Some(a) = cur {
            let i = c.idx(s, a);
            match c.scan(s, a, None) {
                Some(b) => {
                    let j = c.idx(o, b);
                    ac6_attach(c, s, i, j);
                }
                None => {
                    if !c.kill(s, i, a) {
                        return PropagResult::Failure;
                    }
                    changed = true;
                }
            }
            cur = c.after(s, a);
        }
    }
    let r = ac6_process(c);
    if r == PropagResult::Failure {
        return r;
    }
    c.seen_sizes_commit();
    from_changed(changed || r == PropagResult::Changed)
}

/// Later calls: every value removed since the last call hands the values it
/// supports a new support.
pub(super) fn ac6_update<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
) -> PropagResult {
    c.delta(0);
    c.delta(1);
    let mut r = ac6_process(c);
    if r == PropagResult::Failure {
        return r;
    }
    // Sides whose supports were never searched (arc revisions, [`ac6_arc`]).
    let mut pending = false;
    for (s, pend) in PEND.into_iter().enumerate() {
        if c.ent(pend) == 0 {
            continue;
        }
        pending = true;
        c.set_ent(pend, 0);
        let o = 1 - s;
        let mut cur = c.first(s);
        while let Some(a) = cur {
            let i = c.idx(s, a);
            match c.scan(s, a, None) {
                Some(b) => {
                    let j = c.idx(o, b);
                    ac6_attach(c, s, i, j);
                }
                None => {
                    if !c.kill(s, i, a) {
                        return PropagResult::Failure;
                    }
                    r = PropagResult::Changed;
                }
            }
            cur = c.after(s, a);
        }
    }
    if pending {
        match ac6_process(c) {
            PropagResult::Failure => return PropagResult::Failure,
            r2 => r = r.combine(r2),
        }
    }
    c.seen_sizes_commit();
    r
}

/// Arc revision of side `s` (`ArcRevise`): the first call builds the
/// last-seen copies (both sides then pending: no current support yet);
/// later calls read the removals of the other side since its last look and
/// hand the values of `s` they supported a new support, after the removed
/// one. A value of `s` without support is taken off the domain only: the
/// revision of the other side reads it as a removal. A pending side looks
/// for the first support of each of its values.
pub(super) fn ac6_arc<S: StateManager, R: BinaryRelation>(
    c: &mut Ctx<'_, S, R>,
    s: usize,
    fresh: bool,
) -> PropagResult {
    let o = 1 - s;
    let mut changed = false;
    if fresh {
        c.seen_reset(0);
        c.seen_reset(1);
        c.set_ent(PEND[0], 1);
        c.set_ent(PEND[1], 1);
    } else {
        c.delta(o);
        let (head, next) = (c.d.arr[1][s], c.d.arr[2][s]);
        while let Some((so, w)) = c.d.stack.pop() {
            debug_assert_eq!(so as usize, o);
            let w = w as usize;
            let wv = c.val(o, w);
            let mut e = c.ent(head + w);
            while e != 0 {
                let i = e as usize - 1;
                e = c.ent(next + i);
                let a = c.val(s, i);
                // Values of `s` removed since its last look are still in
                // its last-seen copy: skip them by the domain test.
                if !c.seen(s, i) || !c.dom(s).contains(a) {
                    continue;
                }
                match c.scan(s, a, Some(wv)) {
                    Some(b) => {
                        let j = c.idx(o, b);
                        ac6_attach(c, s, i, j);
                    }
                    None => match c.remove(s, a) {
                        PropagResult::Failure => return PropagResult::Failure,
                        PropagResult::Changed => changed = true,
                        PropagResult::NoChange => {}
                    },
                }
            }
        }
        c.seen_size_commit(o);
    }
    if c.ent(PEND[s]) != 0 {
        c.set_ent(PEND[s], 0);
        let mut cur = c.first(s);
        while let Some(a) = cur {
            let i = c.idx(s, a);
            match c.scan(s, a, None) {
                Some(b) => {
                    let j = c.idx(o, b);
                    ac6_attach(c, s, i, j);
                }
                None => match c.remove(s, a) {
                    PropagResult::Failure => return PropagResult::Failure,
                    PropagResult::Changed => changed = true,
                    PropagResult::NoChange => {}
                },
            }
            cur = c.after(s, a);
        }
    }
    from_changed(changed)
}

/// Pop the removed values `(o, w)`: each value `(s, i)` still in the domain
/// on the list of `w` looks for a new support after `w` only (every value
/// below `w` is known incompatible: supports are found in ascending order);
/// none: `(s, i)` is removed (and pushed in turn). The list of `w` is left
/// as is: `w` is out of the domain on this branch.
fn ac6_process<S: StateManager, R: BinaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    let mut changed = false;
    while let Some((o, w)) = c.d.stack.pop() {
        let (o, w) = (o as usize, w as usize);
        let s = 1 - o;
        let (head, next) = (c.d.arr[1][s], c.d.arr[2][s]);
        let wv = c.val(o, w);
        let mut e = c.ent(head + w);
        while e != 0 {
            let i = e as usize - 1;
            e = c.ent(next + i);
            if !c.seen(s, i) {
                continue;
            }
            let a = c.val(s, i);
            match c.scan(s, a, Some(wv)) {
                Some(b) => {
                    let j = c.idx(o, b);
                    ac6_attach(c, s, i, j);
                }
                None => {
                    if !c.kill(s, i, a) {
                        return PropagResult::Failure;
                    }
                    changed = true;
                }
            }
        }
    }
    from_changed(changed)
}
