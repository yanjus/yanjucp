# PatternVar: pattern variables for constrained mining (design note)

Status: design + first slice (itemset variable). Date: 2026-12-07.

Sources: the research report *Pattern Variables: A Constraint Programming
Computational Domain for Constrained Pattern Mining* (Aoga, July 2026) and the
Java reference implementation on the `patternvar` branch of MaxiCP
(`CPItemsetVar`, `CPSeqPatternVar`, `CPSeqPatternVarTimedImpl`,
`constraints/patternvar/`). Where the October 2026 implementation spec and the
Java code disagree, **the Java code is the reference** (user decision
2026-12-07).

## 1. Goal

A pattern (an itemset, a sequence) becomes one solver variable whose domain
is a set of patterns, whose decisions are pattern refinements, and whose
occurrence state (cover, projected database) lives in the variable and is
shared by every constraint posted on it. The existing native-variable globals
of `yanju-mining` (`Fim`, `ClosedFim`, `CoverSize`, `CoverClosure`, `Zdc`,
`Ppic`, `Ppdc`, `PpMixed`, `PpicT`, `EpisodeSupport`) stay untouched: they are
the NV-GC baselines of the report's three-level comparison (STD / NV-GC / PV).
The pattern-variable models are added beside them.

## 2. Layers

```
yanju-core        StructVar<S> extension point (mining-agnostic):
               store slot, tagged VarId, change counter, Refine/Refute decisions
yanju-propagators schedulers wake the propagators watching a structured variable
yanju-mining      pattern::PatternVar trait (shared contract)
               pattern::ItemsetPatternVar   (M/O/X partition + cover kernel)
               pattern::SequencePatternVar  (prefix + frontier + termination
                                             + PPIC / PPDC / PPmixed / PPICt kernel)  [later]
               pattern constraints, branching, model helpers
```

### 2.1 yanju-core: structured variables

A *structured variable* is a variable kind defined outside yanju-core:

```rust
pub trait StructVar<S: StateManager>: Any + Send + Sync {
    fn kind(&self) -> &'static str;
    fn is_fixed(&self) -> bool;
    /// Monotone modification counter: grows on every effective domain
    /// reduction (never decreases, not trailed). Used for change detection.
    fn changes(&self) -> u64;
    /// Apply decision `op(arg)` (`positive`) or its refutation.
    fn apply(&mut self, op: u32, arg: i64, positive: bool, sm: &mut S) -> PropagResult;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}
```

* **Storage and ids.** `VariableStore` holds `Vec<Box<dyn StructVar<S>>>`.
  Their ids are `VarId(STRUCT_TAG | k)` with `STRUCT_TAG = 1 << 31`, so they
  never alias an integer id (unlike set/sequence ids today). Integer ids stay
  below the tag. Typed access is `store.struct_var::<T>(id)` /
  `struct_var_mut::<T>(id)` (a `TypeId` check); `as_any` is needed because
  the MSRV (1.85) predates trait upcasting.
* **Reversible state** uses the existing primitives (`ReversibleUsize`,
  `RevSparseSet`, `ReversibleSparseBitSet`, and the new `RevTriPartition`),
  so both state managers work unchanged.
* **Scheduling.** A propagator lists the structured variable in its
  `scope()`. The schedulers snapshot `changes()` instead of a domain size and
  wake the variable's watchers when it moved. A scope holding a structured
  id is never treated as stateless.
* **Decisions.** `DecisionKind` gains `Refine(op)` and `Refute(op)`; the
  solver applies them through `StructVar::apply` and negates one into the
  other. `value` carries the argument (item, symbol).
* **Solutions.** `all_fixed()` (the solver's solution test) now also requires
  every structured variable to be fixed: a heuristic must branch on them.
  Values are read from the store in the `solve_all_with` callback.
  Set/sequence variables keep their current (excluded) status.
* **Events.** Besides `changes()`, a structured variable counts its
  events per kind (`yanju_core::events`: kernel, removal, frontier, cover,
  support, fix) and a propagator declares the kinds it depends on
  (`Propagator::subscriptions`); the event-driven fix-point (experiment AB2)
  revises a propagator only when a subscribed event was raised.
* **Not in scope yet:** the trace UI (a `Refine` decision is traced as
  `SearchPush`, a `Refute` as `SearchPushRemove`, with the tagged id),
  bridges (no IR layout).

### 2.2 yanju-mining: the shared `PatternVar` contract

```rust
pub trait PatternVar<S: StateManager>: StructVar<S> {
    fn candidates(&self) -> &[u32];          // refinements still possible
    fn is_candidate(&self, e: u32) -> bool;
    fn kernel_len(&self) -> usize;           // committed refinements; equal on a branch = same kernel
    fn can_terminate(&self) -> bool;         // itemsets: always true
    fn termination_open(&self) -> bool { false } // R1: may end here and may also be refined
    fn support(&self) -> usize;              // |cover(kernel)|, upper bound of completions
    fn support_after(&self, e: u32, cap: usize) -> usize; // stops counting at cap
    fn support_lower_bound(&self) -> usize { 0 } // itemsets: |∩_{M∪O} T_i|;
                                             // sequences: complete support once terminated
    fn complete_support(&self) -> usize { self.support() } // differs only under minspan
    fn forbid_terminate(&mut self, sm: &mut S) -> PropagResult { NoChange } // must refine
    fn commit(&mut self, e: u32, sm: &mut S) -> PropagResult;
    fn refute(&mut self, e: u32, sm: &mut S) -> PropagResult;
    fn forbid_everywhere(&mut self, e: u32, sm: &mut S) -> PropagResult { self.refute(e, sm) }
    fn subpattern_anti_monotone(&self) -> bool { true } // false for episodes
}
```

`forbid_everywhere(e)`: `e` occurs nowhere in the pattern (fails if the
kernel holds it); sequences also drop it from every later frontier, the
itemset-sequence variable drops both `s(a)` and `i(a)` (now and later).
`MinSupport` calls it at the root for a rare one-element pattern when the
language is `subpattern_anti_monotone`. `termination_open` tells the
branching (R1, `terminate_first`) that a terminate / forbid-terminate
decision is open at the current kernel.

Decision op codes: `OP_COMMIT = 0` (refinement `arg`), `OP_TERMINATE = 1`
(sequences: refute = forbid termination). Refinements are `u32` codes on all
hot paths (report risk "abstraction overhead"; Java design decision 1).
Generic code is written over `P: PatternVar<S>` and monomorphised: no virtual
call per query.

Generic clients: `MinSupport<P>` (fail if `support < θ`, refute every
candidate with `support_after(e, θ) < θ`), refinement branching, the
min-extension-support selector, the support view `PatternSupport<P>`.
Language-specific clients use the concrete type: `ClosedItemset`,
`ItemsetSize` (size view), `ClassSupport` (itemsets); prefix automaton,
symbol cardinality, length (sequences). The existing `fim::Zdc` works on
integer variables, so it is reused unchanged on two `ClassSupport` views of
one itemset variable.

Scan skipping: a refutation changes neither the support nor any extension
support, so `MinSupport`, `PatternSupport` and `ClosedItemset` re-scan the
candidates only when `kernel_len` (and, for the view, `min(sup)`) changed
since their last scan on the branch (a reversible marker). This is what
keeps exclude-heavy searches (retail: 16k items) at NV-GC speed.

`ClassSupport` (Java `ItemsetSupportIn`) reads the class support off the
variable's own cover with static class columns `T_i ∩ K` (`|C_M ∩ K|`,
`|C_M ∩ T_i ∩ K|`), instead of keeping a second reversible cover per class:
the kernel is shared, the constraint has no reversible state.

### 2.3 `ItemsetPatternVar`

* Universe: item ids `0..db.n_items()`; epsilon (item 0) is excluded at
  creation, as in the existing globals.
* Domain: `RevTriPartition` — one permutation `[M | O | X]` with two trailed
  boundaries; `require` / `exclude` swap at a boundary, O(1), allocation-free.
  `dom(P) = {p : M ⊆ p ⊆ M ∪ O}`; fixed when `O = ∅`.
* Kernel: `ReversibleSparseBitSet` cover `C_M = ∩_{i∈M} T_i` and the static
  columns `T_i`. `require(i)` intersects; `exclude` leaves the cover alone.
  `support_after(i, cap) = |C_M ∩ T_i|` (bounded count);
  `cover_subset_of(i)` = `C_M ⊆ T_i` (closure test);
  `support_lower_bound()` = `|∩_{i∈M∪O} T_i|` (optional, O(|O|·words)).
* Errors: `require(i)` on an excluded item and `exclude(i)` on a required
  item fail; on an item already in the target set they are no-ops.
* Invariants (tested after every update and restore): partition of the
  universe; `cover == ∩_{i∈M} T_i`.

### 2.3b `SequencePatternVar` (slice 3)

* Universe: symbol ids `1..db.n_items()`; a pattern is a sequence of
  symbols, occurring in a sequence when it is a subsequence of it.
* Domain: committed **prefix** (reversible length), per-depth **frontier**
  of admissible next symbols (reversible size) and a three-valued
  **status** (`Possible`, `Terminated`, `Forbidden`). The variable is fixed
  when terminated and terminates by itself when its frontier empties (fails
  if `Forbidden`), so append / refute branching enumerates each pattern once
  — the empty one included — without a terminate decision (`OP_TERMINATE`
  exists for custom heuristics and constraints).
* Kernel: PPIC pseudo-projection on the sparse `spm::SeqTables` (shared with
  the NV globals): `(sid, next position)` pairs in a grow-only inner trail
  with reversible start / size; the projection entering depth `d` computes
  every extension support. Frontier, supports and positions of depth `d` are
  rewritten on append without a trail (LIFO restoration makes the older
  content dead), allocated the first time a depth is reached.
* `forbid_everywhere(e)` (trait method; itemsets: `exclude`): a reversible
  alphabet; forbidden symbols never enter a frontier. `MinSupport` uses it
  at the empty kernel (the support of `⟨e⟩` bounds every pattern containing
  `e`). This replaces the NV models' "positions range over the frequent
  symbols only" and removes most of the frontier work on large alphabets.
* Constraints: `SequenceLength` (Java `PatternLengthSeq`),
  `PrefixAutomaton` + `Dfa` (Java `PrefixAutomaton`, extension consistency,
  minimum steps to acceptance vs remaining length), `SymbolCount` (the
  spec's `SequenceCardinality`, with the remaining length instead of the
  frontier size — discrepancy 4).
* Timed kernel (slice 4): `SequencePatternVar::timed(db, opts)` swaps the
  PPIC projection for the workspace's `spm` PPICt engine (embedding windows,
  dominance modes, `next_pos_gap`), refactored so the NV `PpicT` and the
  variable share it; the engine now also lists the symbols it counted (and
  resets only those, instead of the whole alphabet). Gaps and maximum span
  are anti-monotone: they define `support`, `support_after` and the
  frontiers. The minimum span only defines `complete_support`, stored per
  depth like the frontiers; a non-empty pattern must have a positive
  complete support to end, and `MinSupport` forbids termination when it is
  below θ (trait method `forbid_terminate`, a no-op for itemsets).
* Time semantics follow the Rust `spm` module, not the Java variable
  (discrepancy 11): `min_gap = 0` allows simultaneous events (Java
  normalises it to 1) and one-symbol patterns are exempt from the minimum
  span (Java gives them a complete support of 0), so the variable, NV
  `PpicT` and `spm::support_with_time` agree.
* Tried and reverted: appending the last candidate of a forbidden prefix
  inside the variable (the NV model gets that position by assignment, which
  saves a node). A kernel change inside a propagator's call invalidates the
  candidates it buffered (they would be refuted at the next depth): kernel
  changes stay decisions.

### 2.3c Episodes (slice 5, no Java reference)

Designed here; the Java branch has no episode variable.

* Language and domain. A serial episode is a sequence of symbols, mined in
  one long event sequence. Its refinements are the sequential ones (append
  a symbol, refute the next symbol, end), so the episode variable is the
  `SequencePatternVar` with two more kernels
  (`SequencePatternVar::episode`, `::timed_episode`). The per-depth
  frontiers, the termination status, `SequenceLength`, `PrefixAutomaton`,
  `SymbolCount` and the branching are reused unchanged. Only the occurrence
  measure differs.
* Support = occurrences counted by start, as the `fem` globals and
  `fem::support` / `fem::support_with_time` define it. The kernels are
  the `fem` engines, extracted so NV and PV share them:
  * `EpisodeEngine`: a sorted list of next search positions, with the
    extension supports read off one merge with the items sorted by last
    occurrence. The stack now grows instead of being sized `len * L`.
  * `EpisodeTEngine`: the end positions per start, the minimum span only
    in `complete_support`, and counts reset sparsely.
* The empty episode has support `len` (every position may start an
  occurrence). That bounds every episode, and the empty episode is a
  value, as for sequences.
* Not anti-monotone under sub-patterns. `<A C>` can be more frequent than
  `<C>`, because a rare event can end a frequent episode. So `MinSupport`
  must not forbid a rare symbol everywhere at the root. A new trait method,
  `PatternVar::subpattern_anti_monotone` (true by default, false for
  episodes), gates that step. The extension-wise anti-monotonicity that
  pruning needs still holds.
* `SequenceLength` now terminates the variable at the maximum length
  instead of refuting every candidate. The outcome is the same, in constant
  time (episodes have wide frontiers).

### 2.4 Search

`PatternBranching` is a `BranchingHeuristic` over one or more pattern
variables: it picks an unfixed variable and a candidate `e` with a selector
(static order, e.g. ascending item support as the NV-GC models use, or
min-extension-support), and returns `Refine(OP_COMMIT)` on `e`; the solver's
refutation is `refute(e)`. For itemsets this is the require/exclude binary
tree, so each itemset is enumerated exactly once (the empty one included,
like `Fim`).

## 3. Discrepancies with the October spec (resolved by the Java reference)

1. `ClosedItemset` uses `|C_M|` and fails when an **excluded** item `j` has
   `C_M ⊆ T_j` (spec: support lower bound, no excluded-item check — accepts
   non-closed itemsets).
2. The support lower bound starts at `|∩_{M∪O} T_i|`, not `m`.
3. Projection searches strictly after the last matched position (spec
   off-by-one rematches the same occurrence for `A·A`).
4. Length / cardinality reasoning on sequences uses remaining length and
   termination, not frontier size.
5. `MaxCoverReduction` equals `MinExtensionSupport` (same argmin): one
   selector.
6. Variable updates schedule propagators; they never run a nested fix-point.
7. `MinSupport` on itemsets wakes on require (cover change) only in spirit;
   with a single change counter it wakes on any change — cheap because an
   exclude leaves `support()` unchanged and the scan is bounded.
8. The cover is a sparse reversible bitset that trails changed words only
   (spec: full copy per save).
9. Sequences keep the three-state termination and `terminate ∨
   forbidTerminate` branching; the timed kernel exposes `complete_support`
   for minspan; discriminative (ZDC) and PPICt are in scope.

10. The `CoverSize` rule "when `|C| == min(sup)`, exclude every item that
    reduces the cover" (kept by the Java `ItemsetSupport(In)`) is implied by
    the extension rule: such an item has `support_after < |C| = min(sup)`,
    and the lower bound can raise `min(sup)` to `|C|` only when no possible
    item reduces the cover. Not ported (`PatternSupport`, `ClassSupport`).

11. Time constraints: `min_gap = 0` and the minimum span of one-symbol
    patterns follow the Rust `spm` conventions (see §2.3b), which the
    existing NV `PpicT` and its OscaR-derived tests already fix.

## 4. Plan

1. **Slice 1 (done):** yanju-core extension point + `RevTriPartition`;
   scheduler support (all four AC-x and the default fix-point);
   `ItemsetPatternVar`, `MinSupport`, `PatternBranching`, `add_itemset_var`;
   tests: domain/restore invariants on both state managers, frequent
   itemsets PV ≡ `Fim` ≡ brute force on fixtures and random databases, every
   consistency algorithm.
2. **Slice 2 (done):** `ClosedItemset`, size view (`ItemsetSize`), support
   view (`PatternSupport`), class supports (`ClassSupport`) and `Zdc` on one
   variable; NV `fim::Closure` (MaxiCP `ClosedNv`) as the duplicated-kernel
   baseline; `examples/pattern_bench.rs` (Gate 2: frequent, five arms;
   Gate 4: closed, shared / fused / duplicated). Results in §5.
3. **Slice 3 (done):** `SequencePatternVar` (PPIC kernel), `MinSupport`
   reuse (with `forbid_everywhere` at the root), `SequenceLength`,
   `PrefixAutomaton` + `Dfa`, `SymbolCount`, `Selector::MaxExtensionSupport`
   (Java `appendExclude`); `pattern_bench … sequence` vs NV `Ppic` / `Ppdc` /
   `PpMixed`. The PPDC / PPmixed counting strategies stay NV-only: on these
   instances PPIC is the fastest NV variant, so a PV strategy switch was not
   worth its complexity yet.
4. **Slice 4 (done):** PPICt timed kernel with `complete_support`
   (shared engine with NV `PpicT`), `MinSupport` forbidding termination,
   `add_timed_sequence_var`, `pattern_bench … timed`.
5. **Slice 5 (done):** episodes, designed from scratch (§2.3c):
   `add_episode_var`, `add_timed_episode_var`, `pattern_bench … episode`.
6. Next, separate: MaxiCP's routing `CPSeqVar` (Delecluse et al. 2025) on the
   same extension point, beside the positional `SequenceVar`.

## 5. Results (release, median of 3, identical node counts in every arm)

Gate 2 — frequent itemsets, ms:

| Instance | NV `Fim` | NV `CoverSize` | PV view | PV `MinSupport` | PV min-ext |
|---|---|---|---|---|---|
| mushroom 10% (574,432) | 213 | 500 | 290 | 179 | 173 |
| anneal 80% (215,822) | 55 | 79 | 49 | 35 | 24 |
| retail 0.25% (1,883) | 305 | 1244 | 254 | 244 | 416 |

Gate 4 — closed frequent itemsets, ms:

| Instance | PV shared kernel | NV `ClosedFim` (fused) | NV `CoverSize` + `Closure` (dup) |
|---|---|---|---|
| mushroom 10% (4,885) | 9 | 27 | 27 |
| anneal 80% (1,395) | 0.5 | 1.0 | 1.6 |
| retail 0.25% (1,883) | 471 | 2000 | 1745 |

The views cost what `CoverSize` costs for the support lower bound
(`O(|O|·words)` per call); the dedicated `MinSupport` skips it. On closed
mining the shared kernel is 2–4× faster than both NV architectures: the
closure test reads the variable's cover, and the scan-skipping applies to
it too.

Sequences — frequent sequential patterns, ms (PV counts the empty pattern:
one more solution, two more nodes):

| Instance | NV `Ppic` | NV `Ppdc` | NV `PpMixed` | PV max-ext |
|---|---|---|---|---|
| FIFA 20% (938) | 291 | 441 | 405 | 309 |
| FIFA 15% (5,110) | 1296 | 1814 | 1780 | 1387 |
| Leviathan 10% (2,411) | 161 | 323 | 252 | 218 |
| Leviathan 5% (21,474) | 1130 | 2057 | 1649 | 1109 |

Before `forbid_everywhere`, Leviathan (9,064 symbols) ran at 1.54× / 1.22×
of `Ppic`: every append rebuilt a frontier of all supported symbols, mostly
infrequent ones that `MinSupport` then refuted.

Time-constrained sequences (`timed` mode; times are positions), ms:

| Instance, options (minspan, maxspan, mingap, maxgap) | NV `PpicT` | PV timed |
|---|---|---|
| FIFA 10%, maxgap 2 | 60 | 57 |
| FIFA 10%, maxspan 10 | 236 | 228 |
| FIFA 15%, minspan 3, maxspan 20 | 357 | 358 (+20 nodes) |
| Leviathan 5%, maxgap 5 | 44 | 39 |
| Leviathan 5%, minspan 2, maxspan 15 | 145 | 125 |

With a minimum span the variable branches where the NV model assigns the
only symbol left after a forbidden end (see the reverted forced append).

Episodes (`episode` mode; event files with names mapped to ids and
sorted by time), ms:

| Instance, L, options (minspan, maxspan, mingap, maxgap) | NV `EpisodeSupport(T)` | PV episode |
|---|---|---|
| 10_M_complete 1%, L 4, untimed | 23 | 34 |
| 10_M_complete 0.5%, L 5, (0, 100, 0, 50) | 0.3 | 0.2 |
| SP500-5 0.2%, L 4, (0, 20, 1, 10) | 9.3 | 10.4 |
| SP500-5 0.1%, L 5, (0, 30, 1, 10) | 12 252 | 13 826 |

The PV costs more per node when nearly every symbol extends the prefix.
It merges the whole projected level to fill the frontier, where the NV
globals binary-search each value left in the next position's domain.
