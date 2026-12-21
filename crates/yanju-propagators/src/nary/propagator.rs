// YAnJu CP Solver (Yet ANother JUstified) - yanju-propagators
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

//! [`NaryAc`]: the propagator, its storage (laid out at the first call)
//! and the helpers shared by the algorithms (`algos.rs`).

use super::{algos, GacAlgo, NaryAcError, NaryRelation, NaryTable};
use crate::binary::AcCounters;
use yanju_core::{
    domain::{Domain, PropagResult},
    state::{RevWords, ReversiblePrimitive, StateManager},
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// An n-ary constraint `relation(vars)` filtered to generalised arc
/// consistency by the textbook algorithm `algo` (specs.md Feature 2).
/// Scope: the relation's variables.
///
/// The values of each variable are indexed by their rank in its domain at
/// the first call (the storage is sized then; a value outside it can only
/// come back after a `pop` above the level of that call, which rebuilds
/// the storage). What each algorithm keeps:
///
/// * `Gac3`: nothing. For each variable in scope order and each value in
///   ascending order, the valid tuples with that value (the Cartesian
///   product of the current domains) are searched in lexicographic order
///   until one satisfies `check`; a value without one is removed at once.
///   Passes are repeated until one removes nothing. The search is lazy:
///   nothing of the size of the product is allocated, but it cannot be
///   interrupted, so the hull product is at most [`Self::MAX_SEARCH`]
///   (for `Gac2001` too, over an extension or an intension).
/// * `Gac2001`: the same, with a reversible `Last[x_i, a]` (the smallest
///   supporting tuple found so far, `arity` words per value): a still valid
///   `Last` costs no check, and an invalid one resumes the search at its
///   lexicographic successor among the valid tuples. At most
///   [`Self::MAX_LAST_WORDS`] words.
/// * `GacSchema` (extension): static lists of the allowed tuples containing
///   each value (lexicographic order) and a reversible current support per
///   value (a position in its list). The lists of the tuples a support
///   supports are implicit: tuple `τ` supports `(x_i, τ[i])` exactly when
///   that value's current support is `τ`, which is tested while walking
///   the tuples of a removed value. A lost support is searched after the
///   old one in the list. A forbidden table is first turned into its
///   allowed complement over the domains at the first call (at most
///   [`Self::MAX_TUPLES`] tuples). Removals are read from a reversible
///   last-seen copy of the domains.
/// * `Str2` (extension): a sparse set of the tuples still valid (a
///   permutation, never trailed, and its reversible size); a call tests
///   only the variables whose domain changed since the last call (`S^val`)
///   and collects the supported values of the variables not yet fully
///   supported (`S^sup`). Over a forbidden table it is STR-N: a value is
///   supported when fewer valid forbidden tuples contain it than there are
///   valid tuples containing it (the product of the other domain sizes).
///
/// `checks` (in [`AcCounters`]) counts the calls to `check` for `Gac3` and
/// `Gac2001`, the list tuples examined while seeking a support for
/// `GacSchema` (each one is the allowed-tuple counterpart of a check) and
/// the validity tests of `Str2` (one per tuple and changed variable
/// tested; a tuple stops at its first invalid value). A domain-membership
/// test of a `Last` or of a current support is not counted. Idempotent,
/// not stateless. No allocation after the first call.
pub struct NaryAc<S: StateManager, R: NaryRelation> {
    id: PropId,
    scope: Vec<VarId>,
    rel: R,
    algo: GacAlgo,
    counters: Option<AcCounters>,
    /// The storage is built for this branch.
    ready: S::ReversibleBool,
    data: Data,
}

/// Storage of one constraint, sized at the first call.
pub(super) struct Data {
    /// Arity.
    pub r: usize,
    /// Values of each variable at the first call, ascending (index = rank).
    pub vals: Vec<Vec<i64>>,
    /// Every reversible word (offsets below).
    pub rw: RevWords,
    /// `GacSchema`, `Str2`: word `size_base + j` = size of the domain of
    /// `j` when last seen.
    pub size_base: usize,
    /// `GacSchema`: first word of the last-seen bitset (over ranks) of `j`.
    pub seen_base: Vec<usize>,
    /// `Gac2001`: first word of `Last` of `j` (`r` words per rank, word `j`
    /// of the block is 1 when set). `GacSchema`: first word of the current
    /// supports of `j` (one per rank: position in its list + 1, 0 = none).
    pub ent_base: Vec<usize>,
    /// `Str2`: word of the size of the table.
    pub tsize: usize,
    /// `GacSchema`, `Str2`: tuples as ranks, `r` per tuple.
    pub tup: Vec<u32>,
    /// `GacSchema`: the tuples containing rank `k` of `j` are
    /// `ladj[j][loff[j][k]..loff[j][k + 1]]` (ascending).
    pub loff: Vec<Vec<u32>>,
    pub ladj: Vec<Vec<u32>>,
    /// `Str2`: the permutation of the sparse set of tuples.
    pub perm: Vec<u32>,
    /// STR-N (forbidden table) instead of STR2.
    pub negative: bool,
    /// Scratch tuples (values).
    pub t: Vec<i64>,
    pub last: Vec<i64>,
    /// `GacSchema`: removed `(variable, rank)` pairs to process.
    pub stack: Vec<(u32, u32)>,
    /// `Str2`: per-call marks (`gen`-stamped) and counts per rank.
    pub mark: Vec<Vec<u32>>,
    pub cnt: Vec<Vec<u32>>,
    pub gen: u32,
    /// `Str2`: `S^val`, `S^sup`, supported-value counts and domain sizes.
    pub sval: Vec<usize>,
    pub ssup: Vec<usize>,
    pub nsup: Vec<usize>,
    pub dsize: Vec<usize>,
}

impl Data {
    fn empty() -> Self {
        Data {
            r: 0,
            vals: Vec::new(),
            rw: RevWords::new(0, 0),
            size_base: 0,
            seen_base: Vec::new(),
            ent_base: Vec::new(),
            tsize: 0,
            tup: Vec::new(),
            loff: Vec::new(),
            ladj: Vec::new(),
            perm: Vec::new(),
            negative: false,
            t: Vec::new(),
            last: Vec::new(),
            stack: Vec::new(),
            mark: Vec::new(),
            cnt: Vec::new(),
            gen: 0,
            sval: Vec::new(),
            ssup: Vec::new(),
            nsup: Vec::new(),
            dsize: Vec::new(),
        }
    }
}

/// `Π f(d)` over the domains of `vars` in `u128`; `None` on overflow.
fn product<S: StateManager>(
    vars: &[VarId],
    store: &VariableStore<S>,
    f: impl Fn(&Domain) -> u128,
) -> Option<u128> {
    vars.iter().try_fold(1u128, |acc, &v| {
        acc.checked_mul(f(store.get_int_var(v).domain()))
    })
}

fn hull_width(d: &Domain) -> u128 {
    u128::from(d.max().abs_diff(d.min())) + 1
}

impl<S: StateManager, R: NaryRelation> NaryAc<S, R> {
    /// Largest number of tuples of an extension (and of the allowed
    /// complement `GacSchema` builds from a forbidden table): 2^24.
    pub const MAX_TUPLES: u64 = 1 << 24;

    /// Largest hull product (`Π |hull(x_i)|`) for `Gac3` / `Gac2001`, over
    /// an extension or an intension: 2^20. Their search over the valid
    /// tuples cannot be interrupted inside one `propagate`; it is lazy, so
    /// nothing of that size is allocated.
    pub const MAX_SEARCH: u64 = 1 << 20;

    /// Largest `Last` storage of `Gac2001`, `arity · Σ |hull(x_i)|` words:
    /// 2^24.
    pub const MAX_LAST_WORDS: u64 = 1 << 24;

    /// The constraint `relation` filtered by `algo`. Panics if the arity is
    /// below 2, a variable is repeated, `algo` needs a table the relation
    /// is not, or the table has more than [`Self::MAX_TUPLES`] tuples. The
    /// size limits that depend on the domains are checked at the first
    /// `propagate`, which panics (checked users call [`Self::try_new`]).
    pub fn new(id: PropId, relation: R, algo: GacAlgo, sm: &mut S) -> Self {
        if let Err(e) = Self::static_check(&relation, algo) {
            panic!("NaryAc: {e}");
        }
        NaryAc {
            id,
            scope: relation.vars().to_vec(),
            rel: relation,
            algo,
            counters: None,
            ready: sm.make_reversible_bool(false),
            data: Data::empty(),
        }
    }

    /// As [`Self::new`], but every refusal is an error, the domain-dependent
    /// limits included (checked on the current domains).
    pub fn try_new(
        id: PropId,
        relation: R,
        algo: GacAlgo,
        store: &VariableStore<S>,
        sm: &mut S,
    ) -> Result<Self, NaryAcError> {
        Self::static_check(&relation, algo)?;
        for &v in relation.vars() {
            if store.get_int_var(v).domain().is_empty() {
                return Err(NaryAcError::EmptyDomain(v));
            }
        }
        Self::domain_check(&relation, algo, store)?;
        Ok(Self::new(id, relation, algo, sm))
    }

    /// Count the work of this constraint in `counters` (shared handle).
    pub fn with_counters(mut self, counters: AcCounters) -> Self {
        self.counters = Some(counters);
        self
    }

    /// The algorithm.
    pub fn algo(&self) -> GacAlgo {
        self.algo
    }

    /// The relation.
    pub fn relation(&self) -> &R {
        &self.rel
    }

    fn static_check(rel: &R, algo: GacAlgo) -> Result<(), NaryAcError> {
        let vars = rel.vars();
        if vars.len() < 2 {
            return Err(NaryAcError::BadArity(vars.len()));
        }
        let mut sorted = vars.to_vec();
        sorted.sort_unstable_by_key(|v| v.0);
        if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
            return Err(NaryAcError::RepeatedVariable(w[0]));
        }
        match rel.table() {
            None if algo.needs_extension() => Err(NaryAcError::NeedsExtension { algo }),
            Some(NaryTable::Allowed(f) | NaryTable::Forbidden(f)) => {
                let m = (f.len() / vars.len()) as u128;
                if m > u128::from(Self::MAX_TUPLES) {
                    Err(NaryAcError::TooLarge {
                        size: m,
                        max: Self::MAX_TUPLES,
                    })
                } else {
                    Ok(())
                }
            }
            None => Ok(()),
        }
    }

    /// Limits on the current (non-empty) domains.
    fn domain_check(rel: &R, algo: GacAlgo, store: &VariableStore<S>) -> Result<(), NaryAcError> {
        let vars = rel.vars();
        let bound = |size: Option<u128>, max: u64| match size {
            Some(p) if p <= u128::from(max) => Ok(()),
            p => Err(NaryAcError::TooLarge {
                size: p.unwrap_or(u128::MAX),
                max,
            }),
        };
        if matches!(algo, GacAlgo::Gac3 | GacAlgo::Gac2001) {
            bound(product(vars, store, hull_width), Self::MAX_SEARCH)?;
        }
        if algo == GacAlgo::Gac2001 {
            let words = vars
                .iter()
                .try_fold(0u128, |acc, &v| {
                    acc.checked_add(hull_width(store.get_int_var(v).domain()))
                })
                .and_then(|sum| sum.checked_mul(vars.len() as u128));
            bound(words, Self::MAX_LAST_WORDS)?;
        }
        match (rel.table(), algo) {
            (Some(NaryTable::Forbidden(_)), GacAlgo::GacSchema) => {
                let max = Self::MAX_TUPLES;
                match product(vars, store, |d| d.size() as u128) {
                    Some(p) if p <= u128::from(max) => Ok(()),
                    p => Err(NaryAcError::TooLarge {
                        size: p.unwrap_or(u128::MAX),
                        max,
                    }),
                }
            }
            _ => Ok(()),
        }
    }

    /// Size the storage for the current domains (cold path: allocates).
    fn layout(&mut self, store: &VariableStore<S>) {
        if let Err(e) = Self::domain_check(&self.rel, self.algo, store) {
            panic!("NaryAc: {e} (use try_new)");
        }
        let r = self.scope.len();
        let doms: Vec<&Domain> = self
            .scope
            .iter()
            .map(|&v| store.get_int_var(v).domain())
            .collect();
        let lo: Vec<i64> = doms.iter().map(|d| d.min()).collect();
        let hi: Vec<i64> = doms.iter().map(|d| d.max()).collect();
        self.rel.on_hulls(&lo, &hi);
        let mut d = Data::empty();
        d.r = r;
        d.vals = doms.iter().map(|d| d.iter().collect()).collect();
        for v in &d.vals {
            assert!(
                u32::try_from(v.len()).is_ok(),
                "NaryAc: a domain of more than u32::MAX values"
            );
        }
        let n: Vec<usize> = d.vals.iter().map(Vec::len).collect();
        let total: usize = n.iter().sum();
        d.t = vec![0; r];
        d.last = vec![0; r];
        let mut words: Vec<u64> = Vec::new();
        match self.algo {
            GacAlgo::Gac3 => {}
            GacAlgo::Gac2001 => {
                let mut off = 0usize;
                for &nj in &n {
                    d.ent_base.push(off);
                    off = nj
                        .checked_mul(r)
                        .and_then(|w| off.checked_add(w))
                        .expect("NaryAc: Last storage overflows usize");
                }
                words = vec![0; off];
            }
            GacAlgo::GacSchema => {
                d.tup = self.allowed_ranks(&d.vals);
                let m = d.tup.len() / r;
                // Lists of the tuples containing each value, ascending.
                for j in 0..r {
                    let mut deg = vec![0u32; n[j] + 1];
                    for k in 0..m {
                        deg[d.tup[k * r + j] as usize + 1] += 1;
                    }
                    for k in 0..n[j] {
                        deg[k + 1] += deg[k];
                    }
                    let mut slot: Vec<u32> = deg[..n[j]].to_vec();
                    let mut adj = vec![0u32; m];
                    for k in 0..m {
                        let b = d.tup[k * r + j] as usize;
                        adj[slot[b] as usize] = k as u32;
                        slot[b] += 1;
                    }
                    d.loff.push(deg);
                    d.ladj.push(adj);
                }
                d.size_base = 0;
                words.extend(n.iter().map(|&nj| nj as u64));
                for &nj in &n {
                    d.seen_base.push(words.len());
                    let nw = nj.div_ceil(64);
                    let start = words.len();
                    words.resize(start + nw, u64::MAX);
                    if nj % 64 != 0 {
                        words[start + nw - 1] = (1u64 << (nj % 64)) - 1;
                    }
                }
                for &nj in &n {
                    d.ent_base.push(words.len());
                    words.resize(words.len() + nj, 0);
                }
                d.stack = Vec::with_capacity(total);
            }
            GacAlgo::Str2 => {
                let (flat, negative) = match self.rel.table() {
                    Some(NaryTable::Allowed(f)) => (f, false),
                    Some(NaryTable::Forbidden(f)) => (f, true),
                    None => unreachable!("checked by static_check"),
                };
                d.negative = negative;
                d.tup = ranks_of(flat, &d.vals);
                let m = d.tup.len() / r;
                d.perm = (0..m as u32).collect();
                d.size_base = 0;
                words.extend(n.iter().map(|&nj| nj as u64));
                d.tsize = words.len();
                words.push(m as u64);
                d.mark = n.iter().map(|&nj| vec![0; nj]).collect();
                if negative {
                    d.cnt = n.iter().map(|&nj| vec![0; nj]).collect();
                }
                d.sval = Vec::with_capacity(r);
                d.ssup = Vec::with_capacity(r);
                d.nsup = vec![0; r];
                d.dsize = vec![0; r];
            }
        }
        d.rw = RevWords::from_words(words);
        self.data = d;
    }

    /// The allowed tuples as ranks over `vals` (`GacSchema`): the allowed
    /// table, or the complement of the forbidden one over `vals`.
    fn allowed_ranks(&self, vals: &[Vec<i64>]) -> Vec<u32> {
        match self.rel.table() {
            Some(NaryTable::Allowed(f)) => ranks_of(f, vals),
            Some(NaryTable::Forbidden(_)) => {
                // Odometer over the ranks, lexicographic; size checked by
                // `domain_check` (at most MAX_TUPLES).
                let r = vals.len();
                let mut out = Vec::new();
                let mut k = vec![0usize; r];
                let mut t: Vec<i64> = vals.iter().map(|v| v[0]).collect();
                loop {
                    if self.rel.check(&t) {
                        out.extend(k.iter().map(|&x| x as u32));
                    }
                    let mut j = r;
                    loop {
                        if j == 0 {
                            return out;
                        }
                        j -= 1;
                        k[j] += 1;
                        if k[j] < vals[j].len() {
                            t[j] = vals[j][k[j]];
                            break;
                        }
                        k[j] = 0;
                        t[j] = vals[j][0];
                    }
                }
            }
            None => unreachable!("checked by static_check"),
        }
    }
}

/// The tuples of `flat` whose values all are in `vals`, as ranks (order
/// kept).
fn ranks_of(flat: &[i64], vals: &[Vec<i64>]) -> Vec<u32> {
    let r = vals.len();
    let mut out = Vec::new();
    let mut row = vec![0u32; r];
    'tuples: for t in flat.chunks_exact(r) {
        for j in 0..r {
            match vals[j].binary_search(&t[j]) {
                Ok(k) => row[j] = k as u32,
                Err(_) => continue 'tuples,
            }
        }
        out.extend_from_slice(&row);
    }
    out
}

impl<S: StateManager, R: NaryRelation> Propagator<S> for NaryAc<S, R> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let mut inside = self.ready.get() && self.data.r == self.scope.len();
        for (j, &v) in self.scope.iter().enumerate() {
            let dom = store.get_int_var(v).domain();
            if dom.is_empty() {
                return PropagResult::Failure;
            }
            // A value outside the first-call domain can only come back
            // after a `pop` above the level of the first call, which also
            // resets `ready`; this test is a safety net.
            if inside {
                let vals = &self.data.vals[j];
                inside = vals.first().is_some_and(|&a| a <= dom.min())
                    && vals.last().is_some_and(|&b| dom.max() <= b);
            }
        }
        let fresh = !inside;
        if fresh {
            self.layout(store);
        }
        self.data.stack.clear();
        let mut c = Ctx {
            rel: &self.rel,
            vars: &self.scope,
            d: &mut self.data,
            sm,
            store,
            checks: 0,
            list_ops: 0,
            removals: 0,
        };
        let r = match (self.algo, fresh) {
            (GacAlgo::Gac3, _) => algos::gac(&mut c, false),
            (GacAlgo::Gac2001, _) => algos::gac(&mut c, true),
            (GacAlgo::GacSchema, true) => algos::schema_init(&mut c),
            (GacAlgo::GacSchema, false) => algos::schema_update(&mut c),
            (GacAlgo::Str2, _) => algos::str_filter(&mut c, fresh),
        };
        let (checks, list_ops, removals) = (c.checks, c.list_ops, c.removals);
        if let Some(cn) = &self.counters {
            cn.add(checks, list_ops, removals);
        }
        if fresh && r != PropagResult::Failure {
            self.ready.set(true, sm);
        }
        r
    }

    fn name(&self) -> &'static str {
        "NaryAc"
    }
    fn id(&self) -> PropId {
        self.id
    }
    fn scope(&self) -> &[VarId] {
        &self.scope
    }
    fn is_idempotent(&self) -> bool {
        true
    }
    fn is_stateless(&self) -> bool {
        false
    }
}

/// One call: the relation, the storage, the state manager and the store,
/// plus the local work counts (added to the shared counters once).
pub(super) struct Ctx<'a, S: StateManager, R> {
    pub rel: &'a R,
    pub vars: &'a [VarId],
    pub d: &'a mut Data,
    pub sm: &'a mut S,
    pub store: &'a mut VariableStore<S>,
    pub checks: u64,
    pub list_ops: u64,
    pub removals: u64,
}

impl<S: StateManager, R: NaryRelation> Ctx<'_, S, R> {
    #[inline]
    pub fn dom(&self, j: usize) -> &Domain {
        self.store.get_int_var(self.vars[j]).domain()
    }

    /// Is rank `k` of `j` in the current domain?
    #[inline]
    pub fn has(&self, j: usize, k: usize) -> bool {
        self.dom(j).contains(self.d.vals[j][k])
    }

    /// `relation(t)` on the scratch tuple. Counted.
    #[inline]
    pub fn check(&mut self) -> bool {
        self.checks += 1;
        self.rel.check(&self.d.t)
    }

    /// Remove `v` from `j`. Counted when it changes the domain.
    #[inline]
    pub fn remove(&mut self, j: usize, v: i64) -> PropagResult {
        let r = self.store.get_int_var_mut(self.vars[j]).remove(v, self.sm);
        if r == PropagResult::Changed {
            self.removals += 1;
        }
        r
    }

    #[inline]
    pub fn word(&self, k: usize) -> u64 {
        self.d.rw.get(k)
    }

    #[inline]
    pub fn set_word(&mut self, k: usize, w: u64) {
        self.d.rw.set(k, w, self.sm);
    }
}
