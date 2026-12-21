// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! The algorithms of [`super::NaryAc`] over a [`Ctx`]. Values are indexed
//! by their rank in the domain at the first call (`Data::vals`); the
//! reversible words are laid out in `propagator.rs`.

use super::propagator::Ctx;
use super::NaryRelation;
use crate::util::from_changed;
use yanju_core::{domain::PropagResult, state::StateManager};

// ---- GAC-3 / GAC-2001 ------------------------------------------------------

/// Repeated passes over every variable (scope order) and value (ascending)
/// until a pass removes nothing. `use_last`: GAC-2001, else GAC-3.
pub(super) fn gac<S: StateManager, R: NaryRelation>(
    c: &mut Ctx<'_, S, R>,
    use_last: bool,
) -> PropagResult {
    let r = c.d.r;
    let mut changed = false;
    loop {
        let mut removed = false;
        for i in 0..r {
            for k in 0..c.d.vals[i].len() {
                let a = c.d.vals[i][k];
                if !c.dom(i).contains(a) {
                    continue;
                }
                let ok = if use_last {
                    seek2001(c, i, k, a)
                } else {
                    seek3(c, i, a)
                };
                if !ok {
                    if c.remove(i, a) == PropagResult::Failure {
                        return PropagResult::Failure;
                    }
                    removed = true;
                }
            }
        }
        if !removed {
            return from_changed(changed);
        }
        changed = true;
    }
}

/// The smallest valid tuple with `t[i] = a`, in the scratch tuple.
fn first_tuple<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, i: usize, a: i64) {
    for j in 0..c.d.r {
        c.d.t[j] = if j == i { a } else { c.dom(j).min() };
    }
}

/// The next valid tuple after the scratch tuple (lexicographic, `t[i]`
/// fixed). `false` when it was the last one.
fn next_tuple<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, i: usize) -> bool {
    for j in (0..c.d.r).rev() {
        if j == i {
            continue;
        }
        let nv = c.d.t[j].checked_add(1).and_then(|w| c.dom(j).next_value(w));
        if let Some(nv) = nv {
            c.d.t[j] = nv;
            for m in j + 1..c.d.r {
                if m != i {
                    c.d.t[m] = c.dom(m).min();
                }
            }
            return true;
        }
    }
    false
}

/// The smallest valid tuple lexicographically after `last` (which is not
/// valid; `last[i]` is the value of `i`), in the scratch tuple.
fn after_last<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, i: usize) -> bool {
    let r = c.d.r;
    // First position whose value left its domain.
    let p = (0..r)
        .find(|&j| j != i && !c.dom(j).contains(c.d.last[j]))
        .unwrap_or(r);
    if p == r {
        // Valid after all: its successor.
        c.d.t.copy_from_slice(&c.d.last);
        return next_tuple(c, i);
    }
    for k in (0..=p).rev() {
        if k == i {
            continue;
        }
        let lk = c.d.last[k];
        let nv = if k == p {
            // `lk` is not in the domain: the next value is above it.
            c.dom(k).next_value(lk)
        } else {
            lk.checked_add(1).and_then(|w| c.dom(k).next_value(w))
        };
        if let Some(nv) = nv {
            for j in 0..k {
                c.d.t[j] = c.d.last[j];
            }
            c.d.t[k] = nv;
            for m in k + 1..r {
                c.d.t[m] = if m == i { c.d.last[i] } else { c.dom(m).min() };
            }
            return true;
        }
    }
    false
}

/// GAC-3: is there a valid tuple with `t[i] = a` satisfying the relation?
fn seek3<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, i: usize, a: i64) -> bool {
    first_tuple(c, i, a);
    loop {
        if c.check() {
            return true;
        }
        if !next_tuple(c, i) {
            return false;
        }
    }
}

/// GAC-2001: as `seek3`, from `Last[i, k]` (`a` = value of rank `k`).
fn seek2001<S: StateManager, R: NaryRelation>(
    c: &mut Ctx<'_, S, R>,
    i: usize,
    k: usize,
    a: i64,
) -> bool {
    let r = c.d.r;
    let base = c.d.ent_base[i] + k * r;
    if c.word(base + i) == 0 {
        first_tuple(c, i, a);
    } else {
        let mut valid = true;
        for j in 0..r {
            let v = if j == i { a } else { c.word(base + j) as i64 };
            c.d.last[j] = v;
            if valid && j != i && !c.dom(j).contains(v) {
                valid = false;
            }
        }
        if valid {
            return true;
        }
        if !after_last(c, i) {
            return false;
        }
    }
    loop {
        if c.check() {
            for j in 0..r {
                let w = if j == i { 1 } else { c.d.t[j] as u64 };
                c.set_word(base + j, w);
            }
            return true;
        }
        if !next_tuple(c, i) {
            return false;
        }
    }
}

// ---- GAC-schema --------------------------------------------------------------

/// Is rank `k` of `j` in the last-seen bitset?
#[inline]
fn seen<S: StateManager, R: NaryRelation>(c: &Ctx<'_, S, R>, j: usize, k: usize) -> bool {
    c.word(c.d.seen_base[j] + k / 64) >> (k % 64) & 1 == 1
}

#[inline]
fn unsee<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, j: usize, k: usize) {
    let w = c.d.seen_base[j] + k / 64;
    let word = c.word(w) & !(1u64 << (k % 64));
    c.set_word(w, word);
}

/// Remove rank `k` of `j` from the domain and the last-seen bitset, and
/// push it. `false` on a wipe-out.
fn kill<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, j: usize, k: usize) -> bool {
    let v = c.d.vals[j][k];
    if c.remove(j, v) == PropagResult::Failure {
        return false;
    }
    unsee(c, j, k);
    c.d.stack.push((j as u32, k as u32));
    true
}

/// Push the values of `j` removed since the last call and clear them from
/// the last-seen bitset. O(1) when the size did not change.
fn delta<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, j: usize) {
    if c.dom(j).size() as u64 == c.word(c.d.size_base + j) {
        return;
    }
    let base = c.d.seen_base[j];
    for wi in 0..c.d.vals[j].len().div_ceil(64) {
        let old = c.word(base + wi);
        let mut bits = old;
        let mut keep = old;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let k = wi * 64 + b;
            if !c.has(j, k) {
                keep &= !(1u64 << b);
                c.d.stack.push((j as u32, k as u32));
            }
        }
        if keep != old {
            c.set_word(base + wi, keep);
        }
    }
}

fn commit_sizes<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>) {
    for j in 0..c.d.r {
        let size = c.dom(j).size() as u64;
        c.set_word(c.d.size_base + j, size);
    }
}

/// First valid tuple of the list of rank `k` of `i`, from position `from`.
/// Each tuple examined is counted as a check.
fn seek_list<S: StateManager, R: NaryRelation>(
    c: &mut Ctx<'_, S, R>,
    i: usize,
    k: usize,
    from: usize,
) -> Option<usize> {
    let r = c.d.r;
    let (lo, hi) = (c.d.loff[i][k] as usize, c.d.loff[i][k + 1] as usize);
    for p in lo + from..hi {
        let tau = c.d.ladj[i][p] as usize;
        c.checks += 1;
        let valid = (0..r).all(|j| j == i || seen(c, j, c.d.tup[tau * r + j] as usize));
        if valid {
            return Some(p - lo);
        }
    }
    None
}

/// First call: the first support of every value (scope order, ascending),
/// unsupported values removed at once; then their removals are processed.
pub(super) fn schema_init<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    let mut changed = false;
    for i in 0..c.d.r {
        for k in 0..c.d.vals[i].len() {
            if !seen(c, i, k) {
                continue;
            }
            match seek_list(c, i, k, 0) {
                Some(p) => {
                    let e = c.d.ent_base[i] + k;
                    c.set_word(e, p as u64 + 1);
                    c.list_ops += 1;
                }
                None => {
                    if !kill(c, i, k) {
                        return PropagResult::Failure;
                    }
                    changed = true;
                }
            }
        }
    }
    let r = schema_process(c);
    if r == PropagResult::Failure {
        return r;
    }
    commit_sizes(c);
    from_changed(changed || r == PropagResult::Changed)
}

/// Later calls: the values removed since the last call hand the values
/// they supported new supports.
pub(super) fn schema_update<S: StateManager, R: NaryRelation>(
    c: &mut Ctx<'_, S, R>,
) -> PropagResult {
    for j in 0..c.d.r {
        delta(c, j);
    }
    let r = schema_process(c);
    if r != PropagResult::Failure {
        commit_sizes(c);
    }
    r
}

/// Pop the removed values `(j, b)`: every tuple containing it that is the
/// current support of a value `(i, a)` still in the domain is replaced by
/// the next valid tuple of `(i, a)`'s list; none: `(i, a)` is removed (and
/// pushed in turn).
fn schema_process<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>) -> PropagResult {
    let r = c.d.r;
    let mut changed = false;
    while let Some((j, b)) = c.d.stack.pop() {
        let (j, b) = (j as usize, b as usize);
        let (lo, hi) = (c.d.loff[j][b] as usize, c.d.loff[j][b + 1] as usize);
        for q in lo..hi {
            let tau = c.d.ladj[j][q];
            for i in 0..r {
                if i == j {
                    continue;
                }
                let k = c.d.tup[tau as usize * r + i] as usize;
                if !seen(c, i, k) {
                    continue;
                }
                let e = c.d.ent_base[i] + k;
                let p = c.word(e) as usize;
                if p == 0 || c.d.ladj[i][c.d.loff[i][k] as usize + p - 1] != tau {
                    continue;
                }
                match seek_list(c, i, k, p) {
                    Some(np) => {
                        c.set_word(e, np as u64 + 1);
                        c.list_ops += 1;
                    }
                    None => {
                        if !kill(c, i, k) {
                            return PropagResult::Failure;
                        }
                        changed = true;
                    }
                }
            }
        }
    }
    from_changed(changed)
}

// ---- STR2 / STR-N ------------------------------------------------------------

/// Simple tabular reduction: drop the tuples made invalid by the variables
/// whose domain changed since the last call (`S^val`), then remove the
/// values without support (STR2) or covered by forbidden tuples (STR-N).
pub(super) fn str_filter<S: StateManager, R: NaryRelation>(
    c: &mut Ctx<'_, S, R>,
    fresh: bool,
) -> PropagResult {
    let r = c.d.r;
    c.d.sval.clear();
    for j in 0..r {
        let size = c.dom(j).size();
        c.d.dsize[j] = size;
        if size as u64 != c.word(c.d.size_base + j) {
            c.d.sval.push(j);
        }
    }
    if !fresh && c.d.sval.is_empty() {
        return PropagResult::NoChange;
    }
    let mut size = c.word(c.d.tsize) as usize;
    let mut p = 0;
    while p < size {
        let tau = c.d.perm[p] as usize;
        let mut valid = true;
        for q in 0..c.d.sval.len() {
            let j = c.d.sval[q];
            c.checks += 1;
            if !c.has(j, c.d.tup[tau * r + j] as usize) {
                valid = false;
                break;
            }
        }
        if valid {
            p += 1;
        } else {
            size -= 1;
            c.d.perm.swap(p, size);
        }
    }
    c.set_word(c.d.tsize, size as u64);
    if c.d.gen == u32::MAX {
        for m in &mut c.d.mark {
            m.iter_mut().for_each(|x| *x = 0);
        }
        c.d.gen = 0;
    }
    c.d.gen += 1;
    if c.d.negative {
        str_n(c, size)
    } else {
        str2(c, size)
    }
}

/// STR2: collect the values of the valid tuples for the variables not yet
/// fully supported (`S^sup`), remove the others.
fn str2<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, size: usize) -> PropagResult {
    if size == 0 {
        return PropagResult::Failure;
    }
    let (r, gen) = (c.d.r, c.d.gen);
    c.d.ssup.clear();
    for j in 0..r {
        c.d.nsup[j] = 0;
        if c.d.dsize[j] > 1 {
            c.d.ssup.push(j);
        }
    }
    for p in 0..size {
        if c.d.ssup.is_empty() {
            break;
        }
        let tau = c.d.perm[p] as usize;
        let mut q = 0;
        while q < c.d.ssup.len() {
            let j = c.d.ssup[q];
            let k = c.d.tup[tau * r + j] as usize;
            if c.d.mark[j][k] != gen {
                c.d.mark[j][k] = gen;
                c.d.nsup[j] += 1;
                if c.d.nsup[j] == c.d.dsize[j] {
                    c.d.ssup.swap_remove(q);
                    continue;
                }
            }
            q += 1;
        }
    }
    let mut changed = false;
    for q in 0..c.d.ssup.len() {
        let j = c.d.ssup[q];
        for k in 0..c.d.vals[j].len() {
            if c.d.mark[j][k] == gen {
                continue;
            }
            let v = c.d.vals[j][k];
            match c.remove(j, v) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => changed = true,
                PropagResult::NoChange => {}
            }
        }
    }
    // The removed values are in no valid tuple: the table stays exactly
    // the valid tuples of the new domains.
    commit_sizes(c);
    from_changed(changed)
}

/// STR-N: count the valid forbidden tuples of each value; a value covered
/// by as many as there are valid tuples containing it (the product of the
/// other domain sizes) has no support.
fn str_n<S: StateManager, R: NaryRelation>(c: &mut Ctx<'_, S, R>, size: usize) -> PropagResult {
    let (r, gen) = (c.d.r, c.d.gen);
    for p in 0..size {
        let tau = c.d.perm[p] as usize;
        for j in 0..r {
            let k = c.d.tup[tau * r + j] as usize;
            if c.d.mark[j][k] != gen {
                c.d.mark[j][k] = gen;
                c.d.cnt[j][k] = 1;
            } else {
                c.d.cnt[j][k] += 1;
            }
        }
    }
    let mut changed = false;
    for j in 0..r {
        // Valid tuples containing a value of `j`: the product of the other
        // sizes (`None` on overflow: more than any count).
        let prod = c.d.dsize.iter().enumerate().try_fold(1u64, |x, (l, &s)| {
            if l == j {
                Some(x)
            } else {
                x.checked_mul(s as u64)
            }
        });
        let Some(prod) = prod else { continue };
        if prod > size as u64 {
            continue;
        }
        for k in 0..c.d.vals[j].len() {
            if c.d.mark[j][k] != gen || u64::from(c.d.cnt[j][k]) != prod {
                continue;
            }
            let v = c.d.vals[j][k];
            match c.remove(j, v) {
                PropagResult::Failure => return PropagResult::Failure,
                PropagResult::Changed => changed = true,
                PropagResult::NoChange => {}
            }
        }
    }
    // The tuples of the removed values stay in the table: the sizes seen
    // are those before the removals, so the next call tests them.
    for j in 0..r {
        let s = c.d.dsize[j] as u64;
        c.set_word(c.d.size_base + j, s);
    }
    from_changed(changed)
}
