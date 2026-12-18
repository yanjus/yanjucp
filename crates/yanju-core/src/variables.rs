// YAnJu CP Solver (Yet ANother JUstified) - yanju-core
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Variable types: IntVar, BoolVar, SetVar, SequenceVar.
//! All generic over S: StateManager.
//! See specs.md § Feature 1 — Variable types.
//! Unit tests: #[cfg(test)] at bottom of this file.

use crate::{
    domain::{Domain, PropagResult, MAX_DOMAIN_WIDTH},
    state::{next_token, RevDomain, StateManager},
};
use std::collections::HashMap;

/// Opaque variable identifier. u32 for GPU compatibility.
///
/// Integer, set and sequence variables number their ids from 0 in separate
/// spaces (set/sequence ids alias integer ids). Structured variables
/// ([`StructVar`]) carry [`VarId::STRUCT_TAG`] and never alias an integer id;
/// integer ids stay below the tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct VarId(pub u32);

impl VarId {
    /// High bit marking the id of a structured variable.
    pub const STRUCT_TAG: u32 = 1 << 31;

    /// Id of the structured variable number `k` (`k < 2^31`).
    #[inline]
    pub const fn structured(k: u32) -> VarId {
        VarId(Self::STRUCT_TAG | k)
    }

    /// True if this is the id of a structured variable.
    #[inline]
    pub const fn is_structured(self) -> bool {
        self.0 & Self::STRUCT_TAG != 0
    }

    /// Index of a structured variable in the store (the id without the tag).
    #[inline]
    pub const fn struct_index(self) -> usize {
        (self.0 & !Self::STRUCT_TAG) as usize
    }
}

/// Opaque propagator identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PropId(pub u32);

/// Assignment: a mapping from variable id to its fixed value.
pub type Assignment = HashMap<VarId, i64>;

// ---- Variable trait -----------------------------------------------------

pub trait Variable<S: StateManager>: Send + Sync {
    fn is_fixed(&self) -> bool;
    fn size(&self) -> usize;
    fn id(&self) -> VarId;
}

// ---- VarStamp -----------------------------------------------------------

/// Modification stamp of an integer variable ([`IntVar::stamp`],
/// [`VariableStore::var_stamp`]), compared for equality only.
///
/// **Guarantee**: if two reads of the same variable's stamp are equal, its
/// domain had the same contents at both reads and was not modified in
/// between. Every effective change bumps the stamp, whatever the path:
/// `IntVar` mutators (propagators, solver decisions and refutations,
/// `solve_with_fixed` fixings, objective cuts), a failure that empties the
/// domain, a state manager restoring it on `pop()` (trailing: every trailed
/// entry; copying: every restore that actually changes the contents), and
/// [`IntVar::domain_mut`] (which may even replace the whole `Domain`).
///
/// Stamps are deliberately **not** trailed: a `pop()` that restores a domain
/// bumps its stamp instead of rolling it back, so a domain that was pruned
/// and then restored (possibly to a *larger* set) never looks unchanged.
/// This is what consistency algorithms rely on to skip propagators whose
/// scope did not change since a fix-point (see `Propagator::is_stateless`):
/// no assumption is needed about where `push()`/`pop()` happen relative to
/// fix-points. Stamps of different variables (or stores) never collide:
/// `epoch` is minted from a process-wide source when the variable is created
/// and on every `domain_mut()`.
///
/// Representation: `epoch` (process-unique, changes when the `Domain` value
/// may be replaced) + `version` (the domain's in-cell change counter, never
/// decreased). Wrap-around of the 64-bit `version` is not a practical
/// concern (2^64 changes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VarStamp {
    epoch: u64,
    version: u64,
}

/// Writes since the last [`VariableStore::take_write_log`] that the log
/// does not name.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteLogExtra {
    /// Integer variables written through a split borrow
    /// (`struct_and_ints_mut`): compare every integer counter.
    pub unlogged_ints: bool,
    /// A set or sequence variable was accessed mutably: revise everyone.
    pub opaque: bool,
}

// ---- IntVar -------------------------------------------------------------

/// Integer variable. Domain: sparse bitset + interval cache.
/// BoolVar is IntVar with domain {0,1}.
/// See specs.md § Feature 1.
pub struct IntVar<S: StateManager> {
    id: VarId,
    domain: RevDomain,
    /// Process-unique; re-minted whenever the `Domain` value may be replaced
    /// (`domain_mut`). See [`VarStamp`].
    epoch: u64,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> IntVar<S> {
    pub fn new(id: VarId, domain: Domain) -> Self {
        IntVar {
            id,
            domain: RevDomain::new(domain),
            epoch: next_token(),
            _marker: std::marker::PhantomData,
        }
    }

    pub fn domain(&self) -> &Domain {
        self.domain.get()
    }

    /// Modification stamp: equal stamps mean an unchanged domain (see
    /// [`VarStamp`]). O(1), no allocation.
    #[inline]
    pub fn stamp(&self) -> VarStamp {
        VarStamp {
            epoch: self.epoch,
            version: self.domain.get().version(),
        }
    }

    /// Untrailed (irreversible) access to the domain, for model construction
    /// only. Panics once a state manager has started tracking this variable,
    /// i.e. after its first mutation above search level 0.
    pub fn domain_mut(&mut self) -> &mut Domain {
        // The caller may change or even replace the domain: new stamp epoch.
        self.epoch = next_token();
        self.domain.get_mut_untrailed().expect(
            "IntVar::domain_mut() is only available before search (the domain is \
             already shared with a state manager)",
        )
    }

    pub fn min(&self) -> i64 {
        self.domain.get().min()
    }

    pub fn max(&self) -> i64 {
        self.domain.get().max()
    }

    /// Remove a value. Returns Failure if domain becomes empty.
    pub fn remove(&mut self, val: i64, sm: &mut S) -> PropagResult {
        if !self.domain.get().contains(val) {
            return PropagResult::NoChange;
        }
        self.domain.save(sm).remove_shared(val)
    }

    /// Assign the variable to a single value.
    pub fn assign(&mut self, val: i64, sm: &mut S) -> PropagResult {
        let d = self.domain.get();
        if d.is_fixed() && d.min() == val {
            return PropagResult::NoChange;
        }
        self.domain.save_bounds(sm).assign_shared(val)
    }

    pub fn update_min(&mut self, new_min: i64, sm: &mut S) -> PropagResult {
        let d = self.domain.get();
        if !d.is_empty() && new_min <= d.min() {
            return PropagResult::NoChange;
        }
        self.domain.save_bounds(sm).update_min_shared(new_min)
    }

    pub fn update_max(&mut self, new_max: i64, sm: &mut S) -> PropagResult {
        let d = self.domain.get();
        if !d.is_empty() && new_max >= d.max() {
            return PropagResult::NoChange;
        }
        self.domain.save_bounds(sm).update_max_shared(new_max)
    }

    pub fn contains(&self, val: i64) -> bool {
        self.domain.get().contains(val)
    }
}

impl<S: StateManager> Variable<S> for IntVar<S> {
    fn is_fixed(&self) -> bool {
        self.domain.get().is_fixed()
    }

    fn size(&self) -> usize {
        self.domain.get().size()
    }

    fn id(&self) -> VarId {
        self.id
    }
}

/// BoolVar is an IntVar with domain {0, 1}.
pub type BoolVar<S> = IntVar<S>;

// ---- SetVar -------------------------------------------------------------

/// Set variable: lower bound (must-be-in) and upper bound (may-be-in).
/// See specs.md § Feature 1.
pub struct SetVar<S: StateManager> {
    id: VarId,
    /// Must be in the set.
    lower_bound: RevDomain,
    /// May be in the set.
    upper_bound: RevDomain,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> SetVar<S> {
    pub fn new(id: VarId, possible_values: Domain) -> Self {
        SetVar {
            id,
            lower_bound: RevDomain::new(Domain::empty_like(&possible_values)),
            upper_bound: RevDomain::new(possible_values),
            _marker: std::marker::PhantomData,
        }
    }

    /// Add element to the lower bound (require it to be in the set).
    pub fn include(&mut self, val: i64, sm: &mut S) -> PropagResult {
        if !self.upper_bound.get().contains(val) {
            return PropagResult::Failure;
        }
        if self.lower_bound.get().contains(val) {
            return PropagResult::NoChange;
        }
        self.lower_bound.save(sm).insert_shared(val)
    }

    /// Remove element from the upper bound (exclude it from the set).
    pub fn exclude(&mut self, val: i64, sm: &mut S) -> PropagResult {
        if self.lower_bound.get().contains(val) {
            return PropagResult::Failure;
        }
        if !self.upper_bound.get().contains(val) {
            return PropagResult::NoChange;
        }
        // An empty upper bound is a legal (empty) set, not a wipe-out.
        match self.upper_bound.save(sm).remove_shared(val) {
            PropagResult::NoChange => PropagResult::NoChange,
            _ => PropagResult::Changed,
        }
    }

    pub fn lower_bound(&self) -> &Domain {
        self.lower_bound.get()
    }
    pub fn upper_bound(&self) -> &Domain {
        self.upper_bound.get()
    }

    pub fn is_fixed(&self) -> bool {
        self.lower_bound.get().size() == self.upper_bound.get().size()
    }

    pub fn id(&self) -> VarId {
        self.id
    }
}

// ---- SequenceVar --------------------------------------------------------

/// Sequence variable for routing/VRP. Tracks membership, ordering, insertions.
/// See specs.md § Feature 1 — SequenceVar.
///
/// Reversible state is three domains over `0..max_size`: `fixed` (positions
/// already decided), `possible` (positions still open) and `member_set`
/// (values already placed, for O(1) alloc-free membership tests). The value
/// placed at a fixed position lives in the plain `slots` array: a slot is
/// only written when its position is being fixed and is never read unless
/// the position is in `fixed`, so it needs no trailing.
///
/// Capacity: positions and members are dense [`Domain`]s, so `max_size` is
/// capped at [`MAX_DOMAIN_WIDTH`] (2^24). [`SequenceVar::try_new`] returns
/// `None` above the cap; [`SequenceVar::new`] `debug_assert!`s and, in
/// release, builds a degenerate variable with no possible position.
pub struct SequenceVar<S: StateManager> {
    id: VarId,
    max_size: usize,
    /// `slots[p]` = member placed at position `p` (valid iff `fixed` holds `p`).
    slots: Vec<usize>,
    /// Positions already fixed.
    fixed: RevDomain,
    /// Positions that are still possible.
    possible: RevDomain,
    /// Values already placed at some position.
    member_set: RevDomain,
    _marker: std::marker::PhantomData<S>,
}

impl<S: StateManager> SequenceVar<S> {
    /// New sequence variable with positions (and member values) `0..max_size`.
    ///
    /// `max_size` must not exceed [`MAX_DOMAIN_WIDTH`]; this is a
    /// `debug_assert!`. In release an oversized variable has no possible
    /// position (it is immediately fixed and every `fix_position` fails).
    /// Use [`SequenceVar::try_new`] to handle the cap explicitly.
    pub fn new(id: VarId, max_size: usize) -> Self {
        debug_assert!(
            max_size as u64 <= MAX_DOMAIN_WIDTH,
            "SequenceVar::new: max_size {max_size} exceeds MAX_DOMAIN_WIDTH ({MAX_DOMAIN_WIDTH})"
        );
        Self::try_new(id, max_size)
            .unwrap_or_else(|| Self::build(id, max_size, Domain::from_values(&[])))
    }

    /// Like [`SequenceVar::new`], but `None` when `max_size` exceeds
    /// [`MAX_DOMAIN_WIDTH`].
    pub fn try_new(id: VarId, max_size: usize) -> Option<Self> {
        if max_size as u64 > MAX_DOMAIN_WIDTH {
            return None;
        }
        // max_size <= 2^24: the conversion and the range are exact.
        let hi = i64::try_from(max_size).ok()? - 1;
        let possible = Domain::try_from_range(0, hi)?;
        Some(Self::build(id, max_size, possible))
    }

    fn build(id: VarId, max_size: usize, possible: Domain) -> Self {
        SequenceVar {
            id,
            max_size,
            slots: vec![usize::MAX; possible.size()],
            fixed: RevDomain::new(Domain::empty_like(&possible)),
            member_set: RevDomain::new(Domain::empty_like(&possible)),
            possible: RevDomain::new(possible),
            _marker: std::marker::PhantomData,
        }
    }

    /// Fix a position in the sequence. O(1) checks, no allocation.
    pub fn fix_position(&mut self, pos: usize, val: usize, sm: &mut S) -> PropagResult {
        let (Ok(pos_i), Ok(val_i)) = (i64::try_from(pos), i64::try_from(val)) else {
            return PropagResult::Failure;
        };
        if pos >= self.slots.len()
            || val >= self.max_size
            || !self.possible.get().contains(pos_i)
            || self.member_set.get().contains(val_i)
        {
            return PropagResult::Failure;
        }
        // Exhausting the possible positions is fine here: the sequence is full.
        let _ = self.possible.save(sm).remove_shared(pos_i);
        let _ = self.fixed.save(sm).insert_shared(pos_i);
        let _ = self.member_set.save(sm).insert_shared(val_i);
        self.slots[pos] = val;
        PropagResult::Changed
    }

    /// True if `val` is already placed at some position. O(1), no allocation.
    pub fn is_member(&self, val: usize) -> bool {
        i64::try_from(val).is_ok_and(|v| self.member_set.get().contains(v))
    }

    /// The current members as a domain over `0..max_size` (same set as
    /// `members()`, unordered, without allocating).
    pub fn member_set(&self) -> &Domain {
        self.member_set.get()
    }

    /// The member placed at `pos`, if that position is fixed. O(1), no
    /// allocation.
    pub fn member_at(&self, pos: usize) -> Option<usize> {
        let p = i64::try_from(pos).ok()?;
        self.fixed.get().contains(p).then(|| self.slots[pos])
    }

    /// Remove a possible insertion point.
    pub fn remove_possible(&mut self, pos: usize, sm: &mut S) -> PropagResult {
        let Ok(pos_i) = i64::try_from(pos) else {
            return PropagResult::NoChange;
        };
        if !self.possible.get().contains(pos_i) {
            return PropagResult::NoChange;
        }
        self.possible.save(sm).remove_shared(pos_i)
    }

    /// Current members, ordered by position.
    pub fn members(&self) -> Vec<usize> {
        self.fixed
            .get()
            .iter()
            .map(|p| self.slots[p as usize])
            .collect()
    }
    pub fn max_size(&self) -> usize {
        self.max_size
    }
    /// Positions (in the same order as `members()`) already fixed.
    pub fn positions(&self) -> Vec<usize> {
        self.fixed.get().iter().map(|p| p as usize).collect()
    }
    /// Positions already fixed, as a domain over `0..max_size` (same set as
    /// `positions()`, without allocating).
    pub fn fixed_positions(&self) -> &Domain {
        self.fixed.get()
    }
    /// Positions still open for insertion.
    pub fn possible(&self) -> &Domain {
        self.possible.get()
    }
    pub fn is_fixed(&self) -> bool {
        self.possible.get().is_empty()
    }
    pub fn id(&self) -> VarId {
        self.id
    }
}

// ---- VariableStore ------------------------------------------------------

// ---- Structured variables -----------------------------------------------

/// A variable kind defined outside yanju-core (e.g. a pattern variable in
/// yanju-mining): its own domain representation, its own branching decisions
/// and its own reversible state. See `docs/dev/design/patternvar.md`. The
/// interface serves the pattern variables of the author's research report:
/// J. O. R. Aoga, "Pattern Variables: A Constraint Programming Computational
/// Domain for Constrained Pattern Mining", research report, 2026.
///
/// Contract:
/// * all reversible state uses the store's [`StateManager`] primitives, so
///   `push()`/`pop()` restore it on both state managers;
/// * [`StructVar::changes`] grows on every effective domain reduction
///   (including one that ends in a failure) and never decreases — it is not
///   trailed. Schedulers compare it before and after a propagator revision
///   to wake the propagators watching the variable;
/// * a propagator that reads or modifies a structured variable lists its id
///   in [`Propagator::scope`](crate::Propagator::scope). Such a propagator is
///   never skipped as stateless.
///
/// `as_any`/`as_any_mut` give typed access
/// ([`VariableStore::struct_var`]); the MSRV predates trait upcasting.
pub trait StructVar<S: StateManager>: std::any::Any + Send + Sync {
    /// Short name of the variable kind (diagnostics).
    fn kind(&self) -> &'static str;
    /// True when the domain holds a single value.
    fn is_fixed(&self) -> bool;
    /// Monotone modification counter (see the trait docs).
    fn changes(&self) -> u64;
    /// Monotone count of the events of the kinds in `mask`
    /// ([`crate::events`]); never restored on backtrack. Default:
    /// [`changes`](Self::changes) for every mask (every change is every
    /// event).
    fn event_count(&self, mask: u32) -> u64 {
        let _ = mask;
        self.changes()
    }
    /// Apply decision `op(arg)` when `positive`, else its refutation
    /// ([`DecisionKind::Refine`](crate::DecisionKind::Refine) /
    /// [`DecisionKind::Refute`](crate::DecisionKind::Refute)). Op codes are
    /// defined by the implementing type.
    fn apply(&mut self, op: u32, arg: i64, positive: bool, sm: &mut S) -> PropagResult;
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Mutable access to the integer variables of a [`VariableStore`] while a
/// structured variable is borrowed ([`VariableStore::struct_and_ints_mut`]).
pub struct IntVarsMut<'a, S: StateManager> {
    vars: &'a mut Vec<IntVar<S>>,
}

impl<S: StateManager> IntVarsMut<'_, S> {
    /// Integer variable `id`.
    #[inline]
    pub fn get(&self, id: VarId) -> &IntVar<S> {
        &self.vars[id.0 as usize]
    }

    /// Integer variable `id`, mutably.
    #[inline]
    pub fn get_mut(&mut self, id: VarId) -> &mut IntVar<S> {
        &mut self.vars[id.0 as usize]
    }
}

/// Holds all variables for a solver instance.
///
/// Threading: a store and the [`StateManager`] that trails it are a
/// single-threaded pair; never read the store on one thread while another
/// thread mutates the pair (see the contract on [`StateManager`]). Moving
/// the pair to another thread, or sharing it read-only, is fine.
pub struct VariableStore<S: StateManager> {
    int_vars: Vec<IntVar<S>>,
    set_vars: Vec<SetVar<S>>,
    seq_vars: Vec<SequenceVar<S>>,
    struct_vars: Vec<Box<dyn StructVar<S>>>,
    /// Write log for the propagation-queue fix-point
    /// ([`crate::queue::QueueFixPoint`]): when `log_on`, every
    /// `get_int_var_mut`, `struct_var_mut` / `struct_var_dyn_mut` and
    /// `struct_and_ints_mut` appends the id (raw, structured ids tagged; a
    /// superset of the variables written), and a split borrow of the
    /// integer variables (`struct_and_ints_mut`) sets `unlogged`; a mutable
    /// access to a set or sequence variable (ids not distinguishable from
    /// integer ids) sets `opaque`.
    log_on: bool,
    mut_log: Vec<u32>,
    unlogged: bool,
    opaque: bool,
    /// A level was pushed while logged writes were pending: the saved
    /// state is not a fix-point (see [`VariableStore::note_push`]).
    pushed_pending: bool,
}

impl<S: StateManager> VariableStore<S> {
    pub fn new() -> Self {
        VariableStore {
            int_vars: Vec::new(),
            set_vars: Vec::new(),
            seq_vars: Vec::new(),
            struct_vars: Vec::new(),
            log_on: false,
            mut_log: Vec::new(),
            unlogged: false,
            opaque: false,
            pushed_pending: false,
        }
    }

    fn next_id(len: usize) -> VarId {
        VarId(u32::try_from(len).expect("VariableStore: more than u32::MAX variables"))
    }

    pub fn add_int_var(&mut self, domain: Domain) -> VarId {
        let id = Self::next_id(self.int_vars.len());
        assert!(
            !id.is_structured(),
            "VariableStore: more than 2^31 integer variables"
        );
        self.int_vars.push(IntVar::new(id, domain));
        id
    }

    pub fn add_bool_var(&mut self) -> VarId {
        // BoolVar is IntVar with domain {0,1}
        self.add_int_var(Domain::from_values(&[0, 1]))
    }

    pub fn add_set_var(&mut self, possible: Domain) -> VarId {
        let id = Self::next_id(self.set_vars.len());
        self.set_vars.push(SetVar::new(id, possible));
        id
    }

    /// Add a sequence variable. `max_size` must not exceed
    /// [`MAX_DOMAIN_WIDTH`] (see [`SequenceVar::new`]).
    pub fn add_seq_var(&mut self, max_size: usize) -> VarId {
        let id = Self::next_id(self.seq_vars.len());
        self.seq_vars.push(SequenceVar::new(id, max_size));
        id
    }

    /// Like [`VariableStore::add_seq_var`], but `None` (and nothing added)
    /// when `max_size` exceeds [`MAX_DOMAIN_WIDTH`].
    pub fn try_add_seq_var(&mut self, max_size: usize) -> Option<VarId> {
        let id = Self::next_id(self.seq_vars.len());
        self.seq_vars.push(SequenceVar::try_new(id, max_size)?);
        Some(id)
    }

    /// Add a structured variable; returns its (tagged) id.
    pub fn add_struct_var(&mut self, var: Box<dyn StructVar<S>>) -> VarId {
        let k = u32::try_from(self.struct_vars.len())
            .ok()
            .filter(|&k| k < VarId::STRUCT_TAG)
            .expect("VariableStore: more than 2^31 structured variables");
        self.struct_vars.push(var);
        VarId::structured(k)
    }

    /// The structured variable `id`, untyped. Panics if `id` is not the id
    /// of a structured variable of this store.
    #[inline]
    pub fn struct_var_dyn(&self, id: VarId) -> &dyn StructVar<S> {
        debug_assert!(id.is_structured(), "{id:?} is not a structured variable");
        &*self.struct_vars[id.struct_index()]
    }

    /// Mutable [`VariableStore::struct_var_dyn`].
    #[inline]
    pub fn struct_var_dyn_mut(&mut self, id: VarId) -> &mut dyn StructVar<S> {
        debug_assert!(id.is_structured(), "{id:?} is not a structured variable");
        if self.log_on && self.mut_log.last() != Some(&id.0) {
            self.mut_log.push(id.0);
        }
        &mut *self.struct_vars[id.struct_index()]
    }

    /// The structured variable `id` as a `T`; `None` if it has another type.
    /// Panics if `id` is not the id of a structured variable of this store.
    #[inline]
    pub fn struct_var<T: StructVar<S>>(&self, id: VarId) -> Option<&T> {
        self.struct_var_dyn(id).as_any().downcast_ref::<T>()
    }

    /// Mutable [`VariableStore::struct_var`].
    #[inline]
    pub fn struct_var_mut<T: StructVar<S>>(&mut self, id: VarId) -> Option<&mut T> {
        self.struct_var_dyn_mut(id).as_any_mut().downcast_mut::<T>()
    }

    /// Modification counter of structured variable `id`
    /// ([`StructVar::changes`]).
    #[inline]
    pub fn struct_changes(&self, id: VarId) -> u64 {
        self.struct_var_dyn(id).changes()
    }

    pub fn num_struct_vars(&self) -> usize {
        self.struct_vars.len()
    }

    /// Ids of the structured variables, in creation order.
    pub fn struct_var_ids(&self) -> impl ExactSizeIterator<Item = VarId> + '_ {
        // `add_struct_var` keeps every index below the tag.
        (0..self.struct_vars.len()).map(|k| VarId::structured(k as u32))
    }

    /// The structured variable `id` as a `T` together with mutable access to
    /// the integer variables (a split borrow, for propagators linking a
    /// structured variable to integer variables). `None` if `id` holds
    /// another type.
    pub fn struct_and_ints_mut<T: StructVar<S>>(
        &mut self,
        id: VarId,
    ) -> Option<(&mut T, IntVarsMut<'_, S>)> {
        debug_assert!(id.is_structured(), "{id:?} is not a structured variable");
        if self.log_on && self.mut_log.last() != Some(&id.0) {
            self.mut_log.push(id.0);
        }
        let v = self
            .struct_vars
            .get_mut(id.struct_index())?
            .as_any_mut()
            .downcast_mut::<T>()?;
        self.unlogged |= self.log_on;
        Some((
            v,
            IntVarsMut {
                vars: &mut self.int_vars,
            },
        ))
    }

    pub fn get_int_var(&self, id: VarId) -> &IntVar<S> {
        &self.int_vars[id.0 as usize]
    }

    pub fn get_int_var_mut(&mut self, id: VarId) -> &mut IntVar<S> {
        if self.log_on && self.mut_log.last() != Some(&id.0) {
            self.mut_log.push(id.0);
        }
        &mut self.int_vars[id.0 as usize]
    }

    /// True once [`enable_write_log`](Self::enable_write_log) was called.
    /// Engine internals of [`QueueFixPoint`](crate::queue::QueueFixPoint).
    #[doc(hidden)]
    pub fn write_log_enabled(&self) -> bool {
        self.log_on
    }

    /// Turn the write log off and clear it.
    /// [`Solver::add_property`](crate::Solver::add_property) calls it when
    /// the consistency algorithm is replaced, so no write is logged when the
    /// new algorithm does not drain the log.
    #[doc(hidden)]
    pub fn disable_write_log(&mut self) {
        self.log_on = false;
        self.mut_log.clear();
        self.unlogged = false;
        self.opaque = false;
        self.pushed_pending = false;
    }

    /// Turn the write log on (see the `log_on` field).
    #[doc(hidden)]
    pub fn enable_write_log(&mut self) {
        self.log_on = true;
    }

    /// Called by the solver right before every `push`: when logged writes
    /// are pending (made since the last fix-point), the state the new level
    /// saves is not a fix-point, which the queue must know when it comes
    /// back to it ([`take_pushed_pending`](Self::take_pushed_pending)).
    #[inline]
    pub(crate) fn note_push(&mut self) {
        if self.log_on && (!self.mut_log.is_empty() || self.unlogged || self.opaque) {
            self.pushed_pending = true;
        }
    }

    /// Called by the solver right after every `pop`: the logged writes were
    /// made in the popped level (undone by the pop) or before a push that
    /// [`note_push`](Self::note_push) flagged, so they are dropped. Keeps
    /// [`note_push`](Self::note_push) exact: a write undone by a pop is not
    /// pending.
    #[inline]
    pub(crate) fn note_pop(&mut self) {
        if self.log_on {
            self.mut_log.clear();
            self.unlogged = false;
            self.opaque = false;
        }
    }

    /// True (once) if a level was pushed over pending writes since the last
    /// call (see [`note_push`](Self::note_push)).
    #[inline]
    pub(crate) fn take_pushed_pending(&mut self) -> bool {
        std::mem::take(&mut self.pushed_pending)
    }

    /// Move the logged ids into `out` (cleared first) and report the writes
    /// the log does not name (see [`WriteLogExtra`]).
    #[doc(hidden)]
    pub fn take_write_log(&mut self, out: &mut Vec<u32>) -> WriteLogExtra {
        out.clear();
        std::mem::swap(out, &mut self.mut_log);
        WriteLogExtra {
            unlogged_ints: std::mem::take(&mut self.unlogged),
            opaque: std::mem::take(&mut self.opaque),
        }
    }

    /// Modification stamp of integer variable `id` (see [`VarStamp`]).
    /// O(1), no allocation.
    #[inline]
    pub fn var_stamp(&self, id: VarId) -> VarStamp {
        self.int_vars[id.0 as usize].stamp()
    }

    pub fn get_set_var(&self, id: VarId) -> &SetVar<S> {
        &self.set_vars[id.0 as usize]
    }

    pub fn get_set_var_mut(&mut self, id: VarId) -> &mut SetVar<S> {
        self.opaque |= self.log_on;
        &mut self.set_vars[id.0 as usize]
    }

    pub fn get_seq_var(&self, id: VarId) -> &SequenceVar<S> {
        &self.seq_vars[id.0 as usize]
    }

    pub fn get_seq_var_mut(&mut self, id: VarId) -> &mut SequenceVar<S> {
        self.opaque |= self.log_on;
        &mut self.seq_vars[id.0 as usize]
    }

    pub fn num_int_vars(&self) -> usize {
        self.int_vars.len()
    }

    pub fn num_set_vars(&self) -> usize {
        self.set_vars.len()
    }

    pub fn num_seq_vars(&self) -> usize {
        self.seq_vars.len()
    }

    /// All integer variables, in id order.
    pub fn int_vars(&self) -> impl Iterator<Item = &IntVar<S>> + '_ {
        self.int_vars.iter()
    }

    /// The unfixed integer variable with the lowest id: neither fixed nor
    /// empty (an empty domain only appears at an inconsistent node, where
    /// no branching is asked for). `None` when every integer variable is fixed.
    #[inline]
    pub fn first_unfixed_int(&self) -> Option<&IntVar<S>> {
        self.int_vars
            .iter()
            .find(|v| !v.is_fixed() && !v.domain().is_empty())
    }

    /// True if any integer variable has an empty domain.
    pub fn any_empty(&self) -> bool {
        self.int_vars.iter().any(|v| v.domain().is_empty())
    }

    /// True if every **integer** and every **structured** variable is
    /// fixed. This is the solver's solution criterion: the built-in search
    /// branches on integer variables and, through
    /// [`DecisionKind::Refine`](crate::DecisionKind::Refine), on structured
    /// ones. Set/sequence variables are deliberately excluded here (the
    /// built-in search does not branch on them). Use
    /// [`VariableStore::all_vars_fixed`] to include them.
    pub fn all_fixed(&self) -> bool {
        self.int_vars.iter().all(|v| v.is_fixed()) && self.struct_vars.iter().all(|v| v.is_fixed())
    }

    /// Log of the integer search-space size: `Σ ln |D(x)|` over all integer
    /// variables (0.0 when every variable is fixed, `-inf` if a domain is
    /// empty). O(#int vars), no allocation.
    pub fn log_search_space(&self) -> f64 {
        self.int_vars
            .iter()
            .map(|v| (v.domain().size() as f64).ln())
            .sum()
    }

    /// True if every variable of every kind (int, set, sequence, structured)
    /// is fixed.
    pub fn all_vars_fixed(&self) -> bool {
        self.all_fixed()
            && self.set_vars.iter().all(|v| v.is_fixed())
            && self.seq_vars.iter().all(|v| v.is_fixed())
    }

    /// The integer assignment, if [`VariableStore::all_fixed`] holds.
    /// Structured variables have no integer value: read them from the store.
    pub fn extract_assignment(&self) -> Option<Assignment> {
        if !self.all_fixed() {
            return None;
        }
        Some(
            self.int_vars
                .iter()
                .map(|v| (v.id(), v.domain().value()))
                .collect(),
        )
    }
}

impl<S: StateManager> Default for VariableStore<S> {
    fn default() -> Self {
        Self::new()
    }
}

// ---- Unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::TrailingStateManager;

    fn make_store() -> VariableStore<TrailingStateManager> {
        VariableStore::new()
    }

    #[test]
    fn test_variable_store_new_is_empty() {
        let store = make_store();
        assert!(store.all_fixed()); // vacuously true when no variables
    }

    #[test]
    fn test_add_int_var_returns_valid_id() {
        let mut store = make_store();
        let id = store.add_int_var(Domain::from_range(1, 5));
        let var = store.get_int_var(id);
        assert_eq!(var.size(), 5);
    }

    #[test]
    fn test_int_var_is_not_fixed_initially_when_range_domain() {
        let mut store = make_store();
        let id = store.add_int_var(Domain::from_range(1, 5));
        assert!(!store.get_int_var(id).is_fixed());
    }

    #[test]
    fn test_int_var_is_fixed_when_singleton_domain() {
        let mut store = make_store();
        let id = store.add_int_var(Domain::from_values(&[7]));
        assert!(store.get_int_var(id).is_fixed());
    }

    #[test]
    fn test_int_var_assign_makes_it_fixed() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let id = store.add_int_var(Domain::from_range(1, 9));
        let result = store.get_int_var_mut(id).assign(5, &mut sm);
        assert_ne!(result, PropagResult::Failure);
        assert!(store.get_int_var(id).is_fixed());
        assert_eq!(store.get_int_var(id).min(), 5);
    }

    #[test]
    fn test_int_var_assign_to_absent_value_returns_failure() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let id = store.add_int_var(Domain::from_range(1, 5));
        let result = store.get_int_var_mut(id).assign(10, &mut sm);
        assert_eq!(result, PropagResult::Failure);
    }

    #[test]
    fn test_int_var_remove_decreases_size() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let id = store.add_int_var(Domain::from_range(1, 5));
        let result = store.get_int_var_mut(id).remove(3, &mut sm);
        assert_ne!(result, PropagResult::Failure);
        assert_eq!(store.get_int_var(id).size(), 4);
    }

    #[test]
    fn test_bool_var_domain_is_zero_one() {
        let mut store = make_store();
        let id = store.add_bool_var();
        let var = store.get_int_var(id);
        assert!(var.contains(0));
        assert!(var.contains(1));
        assert_eq!(var.size(), 2);
    }

    #[test]
    fn test_all_fixed_returns_true_when_all_vars_fixed() {
        let mut store = VariableStore::<TrailingStateManager>::new();
        let id1 = store.add_int_var(Domain::from_values(&[1]));
        let id2 = store.add_int_var(Domain::from_values(&[2]));
        assert!(store.get_int_var(id1).is_fixed());
        assert!(store.get_int_var(id2).is_fixed());
        assert!(store.all_fixed());
    }

    #[test]
    fn test_int_var_assign_conflicting_value_twice_returns_failure() {
        // AGENT.md Feature 1: "variable assigned twice with conflicting values → Failure"
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::new();
        let id = store.add_int_var(Domain::from_range(1, 9));
        assert_eq!(
            store.get_int_var_mut(id).assign(3, &mut sm),
            PropagResult::Changed
        );
        // Same value again: already fixed there → NoChange, still fixed at 3.
        assert_eq!(
            store.get_int_var_mut(id).assign(3, &mut sm),
            PropagResult::NoChange
        );
        assert_eq!(store.get_int_var(id).min(), 3);
        // Conflicting value: must fail without panicking.
        assert_eq!(
            store.get_int_var_mut(id).assign(4, &mut sm),
            PropagResult::Failure
        );
        assert!(store.get_int_var(id).domain().is_empty());
        assert!(store.any_empty());
    }

    #[test]
    fn test_all_fixed_returns_false_when_any_var_unfixed() {
        let mut store = make_store();
        store.add_int_var(Domain::from_range(1, 5));
        assert!(!store.all_fixed());
    }

    #[test]
    fn test_extract_assignment_returns_some_when_all_fixed() {
        let mut store = make_store();
        store.add_int_var(Domain::from_values(&[42]));
        let assignment = store.extract_assignment();
        assert!(assignment.is_some());
    }

    #[test]
    fn test_extract_assignment_returns_none_when_not_all_fixed() {
        let mut store = make_store();
        store.add_int_var(Domain::from_range(1, 5));
        let assignment = store.extract_assignment();
        assert!(assignment.is_none());
    }

    #[test]
    fn test_set_var_lower_bound_is_initially_empty() {
        let mut store = make_store();
        let id = store.add_set_var(Domain::from_values(&[1, 2, 3]));
        let var = store.get_set_var(id);
        assert!(var.lower_bound().is_empty());
        assert_eq!(var.upper_bound().size(), 3);
        assert!(!var.is_fixed());
    }

    #[test]
    fn test_sequence_var_max_size_is_set() {
        let mut store = make_store();
        let id = store.add_seq_var(5);
        let var = store.get_seq_var(id);
        assert_eq!(var.max_size(), 5);
        assert!(var.members().is_empty());
    }
}

#[cfg(test)]
mod var_kind_tests {
    use super::*;
    use crate::state::{CopyingStateManager, StateManager, TrailingStateManager};

    #[test]
    fn test_all_fixed_ignores_seq_and_set_vars() {
        let mut store = VariableStore::<TrailingStateManager>::new();
        store.add_int_var(Domain::from_values(&[1]));
        store.add_seq_var(3);
        store.add_set_var(Domain::from_range(0, 2));
        assert!(store.all_fixed());
        assert!(!store.all_vars_fixed());
        assert!(store.extract_assignment().is_some());
    }

    #[test]
    fn test_sequence_var_fix_then_pop_restores() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let q = store.add_seq_var(4);
        sm.push();
        let v = store.get_seq_var_mut(q);
        assert_eq!(v.fix_position(2, 7, &mut sm), PropagResult::Failure); // val >= max_size
        assert_eq!(v.fix_position(2, 1, &mut sm), PropagResult::Changed);
        assert_eq!(v.fix_position(0, 3, &mut sm), PropagResult::Changed);
        assert_eq!(v.fix_position(1, 3, &mut sm), PropagResult::Failure); // duplicate member
        assert_eq!(v.fix_position(2, 0, &mut sm), PropagResult::Failure); // position taken
        assert_eq!(v.members(), vec![3, 1]);
        assert_eq!(v.positions(), vec![0, 2]);
        assert_eq!(v.possible().size(), 2);
        assert!(!v.is_fixed());
        sm.pop();
        let v = store.get_seq_var(q);
        assert!(v.members().is_empty());
        assert!(v.positions().is_empty());
        assert_eq!(v.possible().size(), 4);
    }

    #[test]
    fn test_sequence_var_fixed_positions_matches_positions() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let q = store.add_seq_var(5);
        assert!(store.get_seq_var(q).fixed_positions().is_empty());
        sm.push();
        let v = store.get_seq_var_mut(q);
        assert_eq!(v.fix_position(3, 0, &mut sm), PropagResult::Changed);
        assert_eq!(v.fix_position(1, 4, &mut sm), PropagResult::Changed);
        let fp: Vec<usize> = v.fixed_positions().iter().map(|p| p as usize).collect();
        assert_eq!(fp, v.positions());
        assert_eq!(fp, vec![1, 3]);
        assert!(!v.fixed_positions().contains(2));
        sm.pop();
        assert!(store.get_seq_var(q).fixed_positions().is_empty());
    }

    #[test]
    fn test_sequence_var_with_copying_manager() {
        let mut sm = CopyingStateManager::new();
        let mut store = VariableStore::<CopyingStateManager>::new();
        let q = store.add_seq_var(3);
        sm.push();
        assert_eq!(
            store.get_seq_var_mut(q).fix_position(1, 2, &mut sm),
            PropagResult::Changed
        );
        assert_eq!(
            store.get_seq_var_mut(q).remove_possible(0, &mut sm),
            PropagResult::Changed
        );
        assert_eq!(store.get_seq_var(q).possible().size(), 1);
        sm.pop();
        assert_eq!(store.get_seq_var(q).possible().size(), 3);
        assert!(store.get_seq_var(q).members().is_empty());
    }

    fn seq_membership_roundtrip<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut store = VariableStore::<S>::new();
        let q = store.add_seq_var(6);
        sm.push();
        let v = store.get_seq_var_mut(q);
        assert_eq!(v.fix_position(0, 4, &mut sm), PropagResult::Changed);
        sm.push();
        let v = store.get_seq_var_mut(q);
        assert_eq!(v.fix_position(1, 2, &mut sm), PropagResult::Changed);
        assert!(v.is_member(4) && v.is_member(2) && !v.is_member(0));
        assert!(!v.is_member(usize::MAX));
        assert_eq!(v.member_at(1), Some(2));
        assert_eq!(v.member_at(2), None);
        assert_eq!(v.member_at(usize::MAX), None);
        assert_eq!(v.member_set().iter().collect::<Vec<_>>(), vec![2, 4]);
        // Duplicate member, even at an open position, fails.
        assert_eq!(v.fix_position(3, 4, &mut sm), PropagResult::Failure);
        sm.pop();
        let v = store.get_seq_var_mut(q);
        assert!(v.is_member(4) && !v.is_member(2));
        assert_eq!(v.member_at(1), None);
        // 2 is free again after the pop.
        assert_eq!(v.fix_position(5, 2, &mut sm), PropagResult::Changed);
        assert_eq!(v.members(), vec![4, 2]);
        sm.pop();
        let v = store.get_seq_var(q);
        assert!(v.member_set().is_empty());
        assert!(v.members().is_empty());
        assert_eq!(v.possible().size(), 6);
    }

    #[test]
    fn test_sequence_var_membership_is_reversible_both_managers() {
        seq_membership_roundtrip::<TrailingStateManager>();
        seq_membership_roundtrip::<CopyingStateManager>();
    }

    #[test]
    fn test_sequence_var_try_new_respects_domain_cap() {
        use crate::domain::MAX_DOMAIN_WIDTH;
        let cap = MAX_DOMAIN_WIDTH as usize;
        assert!(SequenceVar::<TrailingStateManager>::try_new(VarId(0), cap + 1).is_none());
        assert!(SequenceVar::<TrailingStateManager>::try_new(VarId(0), usize::MAX).is_none());
        let z = SequenceVar::<TrailingStateManager>::try_new(VarId(0), 0).expect("0 is fine");
        assert!(z.is_fixed());
        let mut store = VariableStore::<TrailingStateManager>::new();
        assert_eq!(store.try_add_seq_var(cap + 1), None);
        assert_eq!(store.num_seq_vars(), 0);
        assert_eq!(store.try_add_seq_var(3), Some(VarId(0)));
        assert_eq!(store.get_seq_var(VarId(0)).possible().size(), 3);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "exceeds MAX_DOMAIN_WIDTH")]
    fn test_sequence_var_new_over_cap_asserts_in_debug() {
        let _ = SequenceVar::<TrailingStateManager>::new(VarId(0), (1 << 24) + 1);
    }

    #[test]
    fn test_set_var_include_exclude_and_restore() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let s = store.add_set_var(Domain::from_values(&[1, 2, 3]));
        sm.push();
        assert_eq!(
            store.get_set_var_mut(s).include(2, &mut sm),
            PropagResult::Changed
        );
        assert_eq!(
            store.get_set_var_mut(s).exclude(2, &mut sm),
            PropagResult::Failure
        );
        assert_eq!(
            store.get_set_var_mut(s).exclude(3, &mut sm),
            PropagResult::Changed
        );
        assert_eq!(store.get_set_var(s).lower_bound().size(), 1);
        assert_eq!(store.get_set_var(s).upper_bound().size(), 2);
        sm.pop();
        assert!(store.get_set_var(s).lower_bound().is_empty());
        assert_eq!(store.get_set_var(s).upper_bound().size(), 3);
    }

    #[test]
    fn test_domain_mut_works_before_search() {
        let mut store = VariableStore::<TrailingStateManager>::new();
        let id = store.add_int_var(Domain::from_range(0, 9));
        store.get_int_var_mut(id).domain_mut().update_min(5);
        assert_eq!(store.get_int_var(id).min(), 5);
    }

    #[test]
    #[should_panic]
    fn test_domain_mut_panics_once_tracked_by_manager() {
        let mut sm = TrailingStateManager::new();
        let mut store = VariableStore::<TrailingStateManager>::new();
        let id = store.add_int_var(Domain::from_range(0, 9));
        sm.push();
        store.get_int_var_mut(id).remove(0, &mut sm);
        let _ = store.get_int_var_mut(id).domain_mut();
    }

    #[test]
    fn test_log_search_space_sums_log_domain_sizes() {
        let mut store = VariableStore::<TrailingStateManager>::new();
        assert_eq!(store.log_search_space(), 0.0);
        store.add_int_var(Domain::from_range(0, 3));
        store.add_int_var(Domain::from_values(&[7]));
        store.add_int_var(Domain::from_range(1, 5));
        assert!((store.log_search_space() - 20f64.ln()).abs() < 1e-12);
        store.add_int_var(Domain::from_values(&[]));
        assert_eq!(store.log_search_space(), f64::NEG_INFINITY);
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;
    use crate::state::{CopyingStateManager, StateManager, TrailingStateManager};

    /// Every effective change bumps the stamp; no-ops do not.
    fn stamps_track_every_change<S: StateManager + Default>() {
        let mut sm = S::default();
        let mut store = VariableStore::<S>::new();
        let x = store.add_int_var(Domain::from_range(0, 9));
        let y = store.add_int_var(Domain::from_range(0, 9));
        assert_ne!(store.var_stamp(x), store.var_stamp(y));
        let s0 = store.var_stamp(x);
        // Level-0 change (not trailed) still bumps.
        assert_eq!(
            store.get_int_var_mut(x).remove(9, &mut sm),
            PropagResult::Changed
        );
        let s1 = store.var_stamp(x);
        assert_ne!(s0, s1);
        // No-ops keep the stamp.
        let xv = store.get_int_var_mut(x);
        assert_eq!(xv.remove(9, &mut sm), PropagResult::NoChange);
        assert_eq!(xv.update_min(0, &mut sm), PropagResult::NoChange);
        assert_eq!(xv.update_max(8, &mut sm), PropagResult::NoChange);
        assert_eq!(store.var_stamp(x), s1);
        sm.push();
        let mut last = s1;
        for op in 0..4 {
            let xv = store.get_int_var_mut(x);
            let r = match op {
                0 => xv.update_min(1, &mut sm),
                1 => xv.update_max(7, &mut sm),
                2 => xv.remove(4, &mut sm),
                _ => xv.assign(5, &mut sm),
            };
            assert_eq!(r, PropagResult::Changed);
            assert_ne!(store.var_stamp(x), last, "op {op}");
            last = store.var_stamp(x);
        }
        assert_eq!(
            store.get_int_var_mut(x).assign(5, &mut sm),
            PropagResult::NoChange
        );
        assert_eq!(store.var_stamp(x), last);
        let y_before = store.var_stamp(y);
        // Restore on pop (to a LARGER domain) is a change too.
        sm.pop();
        assert_eq!(store.get_int_var(x).size(), 9);
        assert_ne!(store.var_stamp(x), last);
        assert_ne!(store.var_stamp(x), s1, "restored contents, new stamp");
        assert_eq!(
            store.var_stamp(y),
            y_before,
            "untouched var keeps its stamp"
        );
        // Failure (wipe-out) bumps; the restore after it bumps again.
        sm.push();
        let before_fail = store.var_stamp(x);
        assert_eq!(
            store.get_int_var_mut(x).assign(42, &mut sm),
            PropagResult::Failure
        );
        let failed = store.var_stamp(x);
        assert_ne!(failed, before_fail);
        sm.pop();
        assert_ne!(store.var_stamp(x), failed);
        assert_ne!(store.var_stamp(x), before_fail);
    }

    #[test]
    fn test_var_stamp_tracks_every_change_both_managers() {
        stamps_track_every_change::<TrailingStateManager>();
        stamps_track_every_change::<CopyingStateManager>();
    }

    #[test]
    fn test_var_stamp_copying_pop_without_change_keeps_stamp() {
        let mut sm = CopyingStateManager::new();
        let mut store = VariableStore::<CopyingStateManager>::new();
        let x = store.add_int_var(Domain::from_range(0, 9));
        let y = store.add_int_var(Domain::from_range(0, 9));
        sm.push();
        // Register both cells with the copying manager.
        let _ = store.get_int_var_mut(x).remove(0, &mut sm);
        let _ = store.get_int_var_mut(y).remove(0, &mut sm);
        sm.push();
        let _ = store.get_int_var_mut(x).remove(1, &mut sm);
        let (sx, sy) = (store.var_stamp(x), store.var_stamp(y));
        sm.pop();
        assert_ne!(store.var_stamp(x), sx);
        assert_eq!(store.var_stamp(y), sy);
    }

    #[test]
    fn test_var_stamp_changes_on_domain_mut_even_if_replaced() {
        let mut store = VariableStore::<TrailingStateManager>::new();
        let x = store.add_int_var(Domain::from_range(0, 9));
        let snapshot = store.get_int_var(x).domain().clone();
        let s0 = store.var_stamp(x);
        // Replace by a domain whose in-cell counter equals the old one.
        *store.get_int_var_mut(x).domain_mut() = snapshot;
        assert_ne!(store.var_stamp(x), s0);
        let s1 = store.var_stamp(x);
        store.get_int_var_mut(x).domain_mut().remove(3);
        assert_ne!(store.var_stamp(x), s1);
    }

    #[test]
    fn test_var_stamps_differ_across_stores() {
        let mut a = VariableStore::<TrailingStateManager>::new();
        let mut b = VariableStore::<TrailingStateManager>::new();
        let xa = a.add_int_var(Domain::from_range(0, 3));
        let xb = b.add_int_var(Domain::from_range(0, 3));
        assert_eq!(xa, xb);
        assert_ne!(a.var_stamp(xa), b.var_stamp(xb));
    }
}
