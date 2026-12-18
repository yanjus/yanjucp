# Adding a propagator

A propagator is any type implementing `yanju_core::Propagator<S>`. It can live
in your own crate; built-in ones live in `crates/yanju-propagators/src/`.

```rust
pub trait Propagator<S: StateManager>: Send + Sync {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult;
    fn name(&self) -> &'static str;
    fn id(&self) -> PropId;
    fn is_idempotent(&self) -> bool { false }
    fn scope(&self) -> &[VarId] { &[] }
    fn subscriptions(&self) -> u32 { events::ALL }
    fn is_stateless(&self) -> bool { false }
}
```

## Step 1: write the filtering

The model to follow is `LessOrEqual` in
[`arith.rs`](../../crates/yanju-propagators/src/arith.rs) (`x <= y + c`). The
example below is a self-contained `x < y` written outside the workspace,
compiled and tested against the current API:

```rust
use std::marker::PhantomData;
use yanju_core::{
    domain::PropagResult,
    state::StateManager,
    variables::{PropId, VarId, VariableStore},
    Propagator,
};

/// `x < y` on two integer variables (bounds consistency).
pub struct Less<S: StateManager> {
    id: PropId,
    scope: [VarId; 2],
    _m: PhantomData<S>,
}

impl<S: StateManager> Less<S> {
    pub fn new(id: PropId, x: VarId, y: VarId) -> Self {
        Less { id, scope: [x, y], _m: PhantomData }
    }
}

impl<S: StateManager> Propagator<S> for Less<S> {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [x, y] = self.scope;
        if x == y {
            return PropagResult::Failure; // x < x never holds
        }
        let mut res = PropagResult::NoChange;
        // x <= max(y) - 1
        let ymax = store.get_int_var(y).max();
        let Some(bound) = ymax.checked_sub(1) else {
            return PropagResult::Failure; // y = i64::MIN leaves no x
        };
        match store.get_int_var_mut(x).update_max(bound, sm) {
            PropagResult::Failure => return PropagResult::Failure,
            r => res = res.combine(r),
        }
        // y >= min(x) + 1
        let xmin = store.get_int_var(x).min();
        let Some(bound) = xmin.checked_add(1) else {
            return PropagResult::Failure;
        };
        match store.get_int_var_mut(y).update_min(bound, sm) {
            PropagResult::Failure => return PropagResult::Failure,
            r => res = res.combine(r),
        }
        res
    }
    fn name(&self) -> &'static str { "Less" }
    fn id(&self) -> PropId { self.id }
    fn scope(&self) -> &[VarId] { &self.scope }
    fn is_idempotent(&self) -> bool { true }
    fn is_stateless(&self) -> bool { true }
}
```

Rules for `propagate`:

- **Write only through the variable API with `sm`**:
  `IntVar::{remove, assign, update_min, update_max}` take the state manager so
  the change is trailed or snapshotted. Never use `IntVar::domain_mut` inside
  search.
- **Return** `Failure` as soon as any operation fails, `Changed` if any
  operation changed a domain, `NoChange` otherwise (`PropagResult::combine`).
  Never panic on an inconsistent input; panics are for programming errors.
- **No allocation** in the steady state. Size scratch buffers in `new` (or on
  the first call) and reuse them.
- **Overflow**: combine bounds with `checked_*` or in `i128` and saturate
  (the built-ins use `i128` plus a `sat` helper). A bound update may land in a
  hole of the domain; that is handled by the domain.
- **Storage-agnostic loops**: iterate values with `Domain::iter`,
  `next_value`, `prev_value`; test with `contains`. Never assume
  `value = offset + bit` or allocate O(max - min): a `Discrete` domain can
  span the whole `i64` range with three values.
- **Repeated variables**: a variable may appear several times in the scope
  (`x == y` above). Stay sound in that case.

## Step 2: declare the metadata correctly

| Method | Meaning | Wrong value causes |
|--------|---------|--------------------|
| `scope()` | every variable whose domain `propagate` reads or writes. The queue and AC-x algorithms wake the propagator only when one of them changes. Empty = "unknown": revised at every fix-point | missed propagation if a read variable is missing; writing to an integer variable outside a non-empty scope breaks the AC-x change detection |
| `is_idempotent()` | a second call at the same fix-point would prune nothing (usually: the propagator loops to its own fix-point) | `true` when false: missed propagation; `false` when true: extra revisions only |
| `is_stateless()` | pruning depends only on the current domains of the integer variables of a non-empty scope: no internal state, no set / sequence / structured variable reads | `true` when false: missed propagation (the AC-x skip it at fix-point entry) |
| `subscriptions()` | event kinds of structured scope variables that can make it prune (`yanju_core::events`) | a missing kind: missed propagation under `EventFixPoint` / `QueueFixPoint::with_event_skip()` |
| `name()` | static name, used in failure causes and traces | |
| `id()` | the `PropId` given by the caller | |

Under the default `QueueFixPoint`, a propagator with a non-empty scope is
revised only when a scope variable changed since its last revision (or after
a backtrack to a state where it was at its fix-point). It must therefore not
prune more because of state kept in plain fields across nodes. Information
kept across nodes must be reversible (`sm.make_reversible_*`, `RevWords`,
`RevSparseSet`, `ReversibleSparseBitSet`) or be a pure cache.

Wrappers around another propagator must forward `scope`, `is_idempotent`,
`is_stateless` and `subscriptions` explicitly.

## Step 3: reversible state (when needed)

A propagator that keeps incremental state allocates its reversible cells from
the state manager before posting:

```rust
let t = Table::new(PropId(1), vars, &tuples, s.state_manager_mut());
s.add_constraint(t);
```

`Table` keeps a `ReversibleSparseBitSet` of valid tuples; incremental
`WeightedSum` keeps reversible partial sums. Read them in `propagate` and
update them with `sm`; the state manager restores them on `pop`.

## Step 4: test it

The repository tests every propagator against a brute-force oracle on both
state managers. The minimum is:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use yanju_core::{CopyingStateManager, Domain, Solver, TrailingStateManager};

    fn count<S: StateManager + Default>(dx: &[i64], dy: &[i64]) -> u64 {
        let mut s = Solver::<S>::new();
        let x = s.add_int_var(Domain::from_values(dx));
        let y = s.add_int_var(Domain::from_values(dy));
        s.add_constraint(Less::new(PropId(0), x, y));
        s.solve_all(|_| {}).stats.solutions_found
    }

    #[test]
    fn matches_brute_force_on_both_managers() {
        let (dx, dy) = ([-3, 0, 2, 5], [-4, 1, 2, 9]);
        let want = dx.iter().flat_map(|a| dy.iter().map(move |b| (a, b)))
            .filter(|(a, b)| a < b).count() as u64;
        assert_eq!(count::<TrailingStateManager>(&dx, &dy), want);
        assert_eq!(count::<CopyingStateManager>(&dx, &dy), want);
    }

    #[test]
    fn idempotent_at_root() {
        let mut s = Solver::<TrailingStateManager>::new();
        let x = s.add_int_var(Domain::from_range(0, 9));
        let y = s.add_int_var(Domain::from_range(0, 9));
        let mut p = Less::new(PropId(0), x, y);
        let (sm, store) = s.parts_mut();
        assert_eq!(p.propagate(sm, store), PropagResult::Changed);
        assert_eq!(p.propagate(sm, store), PropagResult::NoChange);
        assert_eq!(store.get_int_var(x).max(), 8);
        assert_eq!(store.get_int_var(y).min(), 1);
    }
}
```

For a built-in propagator, also follow
[`tests/basic_constraints.rs`](../../crates/yanju-propagators/tests/basic_constraints.rs)
and [`tests/global_constraints.rs`](../../crates/yanju-propagators/tests/global_constraints.rs):

- random small models, full search on both managers, solution sets compared
  with brute force;
- the root fix-point compared with the documented strength (every remaining
  value has a support, for domain consistency);
- a second call returning `NoChange` (idempotence);
- repeated variables in the scope;
- wide and sparse (`Discrete`) domains
  ([`tests/storage_agreement.rs`](../../crates/yanju-propagators/tests/storage_agreement.rs));
- every consistency algorithm (`QueueFixPoint`, `SimpleFixPoint`, the AC-x)
  giving the same solutions.

Mutating the filtering by hand (dropping a rule, an off-by-one) and checking
that a test fails is the usual way to show the tests have teeth. See
[testing.md](testing.md).

## Step 5: integrate (built-in propagators)

1. Put it in the module of its family in `crates/yanju-propagators/src/`
   (`arith`, `logic`, `table`, `structure`, `packing`, `unary`, …) or a new
   module, with the source file header ([contributing.md](contributing.md)).
2. Document on the type: the constraint, its strength, its cost per call,
   idempotence and statelessness, the behaviour on malformed input, and its
   source (paper, MaxiCP / OscaR class).
3. Re-export it from `crates/yanju-propagators/src/lib.rs`.
4. Add a row to the catalogue in [../user/modeling.md](../user/modeling.md).
5. Optionally expose it as a `CpModel` kind in yanju-bridges (validation,
   limits, native translation, each external bridge).
