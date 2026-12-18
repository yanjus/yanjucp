# Pattern mining and optimal decision trees

`yanju-mining` ([`crates/yanju-mining`](../../crates/yanju-mining)) is the
constraint-based data-mining crate of YAnJu: frequent, closed and
discriminative itemset mining, sequential pattern mining (with time
constraints), frequent episode mining, and optimal classification trees. It
is a Rust port of the OscaR-ML module of
[OscaR](https://bitbucket.org/oscarlib/oscar), extended with **pattern
variables**: a whole pattern (itemset, sequence, episode) as one solver
variable whose cover is shared by every constraint posted on it.

## Licence

Unlike the rest of the workspace (MIT OR Apache-2.0), this crate is
**LGPL-2.1-or-later**, because it derives from OscaR-ML. See
[`NOTICE`](../../crates/yanju-mining/NOTICE),
[`LICENSE`](../../crates/yanju-mining/LICENSE) and
[licensing](../dev/licensing.md). The generic building blocks it uses
(reversible arrays and sparse sets in `yanju-core`, the reversible sparse
bitset in `yanju-propagators`, the static-order heuristic and AND/OR driver in
`yanju-search`) stay MIT OR Apache-2.0.

The pattern-variable work is described in: J. O. R. Aoga, "Pattern Variables:
A Constraint Programming Computational Domain for Constrained Pattern
Mining", research report, 2026.

## Crate layout

| Module | Content |
|---|---|
| [`api`](../../crates/yanju-mining/src/api.rs) | One-call miners: `FimMiner`, `DiscriminativeMiner`, `SpmMiner`, `EpisodeMiner`, `mine_file` |
| [`data`](../../crates/yanju-mining/src/data) | `TransactionDb`, `SequenceDb`, `EventSequence`, `LabeledBinaryDb`, `Vocabulary`, `Format` readers / writers |
| [`fim`](../../crates/yanju-mining/src/fim) | Itemset globals on one 0/1 variable per item: `Fim`, `ClosedFim`, `CoverSize`, `CoverClosure`, `Closure`, `Zdc` |
| [`spm`](../../crates/yanju-mining/src/spm) | Sequence globals on positional variables: `Ppic`, `Ppdc`, `PpMixed`, `PpicT`, `PpicSup` |
| [`fem`](../../crates/yanju-mining/src/fem) | Episode globals: `EpisodeSupport`, `EpisodeSupportT` |
| [`pattern`](../../crates/yanju-mining/src/pattern) | Pattern variables, generic pattern constraints, refinement branching |
| [`decomp`](../../crates/yanju-mining/src/decomp) | Decomposed (STD) baselines built from generic constraints only |
| [`tree`](../../crates/yanju-mining/src/tree) | Optimal classification trees (DL8-style AND/OR search) |

Convention inherited from OscaR: item `0` is **epsilon** (the "no item"
padding of sequence patterns, never part of an itemset); real items are
`1..n_items`, with `n_items = max_item_id + 1`. Item ids above
`data::MAX_ITEM_ID` (10 000 000) are rejected. Errors are
[`MiningError`](../../crates/yanju-mining/src/error.rs).

## Quick start: the `mine` example

```sh
cargo run -p yanju-mining --release --example mine -- \
    fim|closed|spm|fem <file> --minsup X [--format F] [--max-len N] [--limit N] [--time-limit SECS]
```

- Task (first argument): `fim` (frequent itemsets), `closed` (closed
  itemsets), `spm` (sequential patterns), `fem` (episodes).
- `--minsup`: below 1 a fraction, otherwise an absolute count (default 0.5).
- `--format`: a `Format` name, matched case-insensitively with `-`, `_` and
  spaces ignored (`tdb`, `spmf`, `spade`, `long-sequence`, ...). Default:
  detected from the file (see [Format detection](#format-detection)).
- `--max-len`: longest pattern (`fem` default 5).
- `--limit`: maximum number of patterns; `--time-limit`: seconds (float).
- Every flag takes a value. Patterns go to stdout as `items #SUP: n`; a
  summary line (patterns, nodes, failures, time, `(TIMED OUT)` /
  `(TRUNCATED)`) goes to stderr.

```sh
# Closed itemsets of the OscaR test database, support >= 2
cargo run -p yanju-mining --release --example mine -- \
    closed crates/yanju-mining/tests/fixtures/contextPasquier99.txt --minsup 2
# Episodes of length <= 3 in a long sequence (not auto-detected: name the format)
cargo run -p yanju-mining --release --example mine -- \
    fem crates/yanju-mining/tests/fixtures/small_fem.txt --minsup 3 --format long-sequence --max-len 3
```

## One-call API (`api`)

Each miner builds a model, enumerates solutions with
`Solver::solve_all_with`, honours a time limit and a pattern limit, and
reports statistics. `mine(&db)` uses the `TrailingStateManager`;
`mine_with::<S>(&db)` takes any `StateManager + Default`. Every miner first
renumbers the items densely and translates the patterns back, so the model
size follows the items actually used.

| Miner | Input | Config | Result |
|---|---|---|---|
| `FimMiner` | `TransactionDb` | `FimConfig` | `MiningResult` |
| `DiscriminativeMiner` | labelled `TransactionDb` (labels 1 / 0) | `DiscriminativeConfig` | `DiscriminativeResult` |
| `SpmMiner` | `SequenceDb` | `SpmConfig` | `MiningResult` |
| `EpisodeMiner` | `EventSequence` | `EpisodeConfig` | `MiningResult` |
| `mine_file(path, Task)` / `mine_file_as(path, Option<Format>, Task)` | a file | `Task::{Fim, Spm, Fem}(config)` | `(MiningResult, Vocabulary)` |

Configuration fields (all structs implement `Default`):

| Struct | Fields (default) |
|---|---|
| `FimConfig` | `minsup: Support` (`Relative(0.5)`), `closed` (false), `min_len` / `max_len: Option<usize>` (None), `max_patterns` (None), `time_limit: Option<Duration>` (None), `filter_infrequent` (true), `include_empty` (false) |
| `DiscriminativeConfig` | `score: ZdcKind` (`Chi2`; also `InfGain`, `Gini`, `Fisher`), `scale: f64` (1000.0; the score is optimised as `floor(scale * score)`), `time_limit` |
| `SpmConfig` | `minsup` (`Relative(0.5)`), `max_len` (None = longest sequence), `algorithm: SpmAlgorithm` (`Ppic`; also `Ppdc`, `PpMixed`, same results), `time: Option<TimeOptions>` (None; when set, `PpicT` is used and `algorithm` ignored), `max_patterns`, `time_limit` |
| `EpisodeConfig` | `minsup` (`Relative(0.1)`, relative to the number of events), `max_len: usize` (5), `time: Option<TimeOptions>`, `max_patterns`, `time_limit` |

Result types:

- `Support::{Absolute(usize), Relative(f64)}`; `resolve(total)` rounds a
  fraction up.
- `Pattern { items: Vec<u32>, support: usize }`; `display(&vocab)` prints
  `name name #SUP: n`.
- `MiningResult { patterns, stats }`, `complete()` is true when neither
  `stats.timed_out` nor `stats.truncated` is set.
- `MiningStats { nodes, failures, time, timed_out, truncated }`.
  `timed_out` is conservative: a run that finished just after the limit is
  flagged too.
- `DiscriminativeResult { best: Option<DiscriminativePattern>, stats }`,
  `DiscriminativePattern { items, p, n, score }`. `best` is `None` when no
  itemset has a positive score; with `Fisher`, perfectly separating itemsets
  (infinite score) are not reported.

`FimConfig::max_patterns` bounds the output, not the time to the first
pattern (items are tried absent first): use `time_limit` for that. With a
minimum support of 0, every item id is kept.

Compiled example (closed itemsets, sequential patterns, episodes, and a
file):

```rust
use std::time::Duration;
use yanju_mining::api::{
    mine_file, EpisodeConfig, EpisodeMiner, FimConfig, FimMiner, SpmConfig, SpmMiner, Support, Task,
};
use yanju_mining::data::{EventSequence, SequenceDb, TransactionDb};

fn main() -> Result<(), yanju_mining::MiningError> {
    // Closed itemsets with support >= 2 transactions.
    let db = TransactionDb::new(vec![
        vec![1, 3, 4], vec![2, 3, 5], vec![1, 2, 3, 5], vec![2, 5], vec![1, 2, 3, 5],
    ])?;
    let cfg = FimConfig { minsup: Support::Absolute(2), closed: true, ..FimConfig::default() };
    let r = FimMiner::new(cfg).mine(&db)?;
    for p in &r.patterns {
        println!("{}", p.display(db.vocabulary())); // e.g. "2 3 5 #SUP: 3"
    }
    assert!(r.complete());

    // Sequential patterns in at least half of the sequences, length <= 3.
    let sdb = SequenceDb::new(vec![vec![1, 2, 3], vec![1, 3], vec![2, 3], vec![1, 2]], None)?;
    let cfg = SpmConfig {
        minsup: Support::Relative(0.5),
        max_len: Some(3),
        time_limit: Some(Duration::from_secs(10)),
        ..SpmConfig::default()
    };
    let r = SpmMiner::new(cfg).mine(&sdb)?;
    println!("{} sequential patterns", r.patterns.len()); // 6

    // Episodes in one long event sequence.
    let ev = EventSequence::new(vec![1, 2, 3, 1, 2, 1, 3, 2, 1], None)?;
    let cfg = EpisodeConfig { minsup: Support::Absolute(2), max_len: 3, ..EpisodeConfig::default() };
    let r = EpisodeMiner::new(cfg).mine(&ev)?;
    println!("{} episodes", r.patterns.len());

    // From a file, format detected.
    let (r, vocab) = mine_file(
        "crates/yanju-mining/tests/fixtures/contextPasquier99.txt",
        Task::Fim(FimConfig { minsup: Support::Absolute(2), ..FimConfig::default() }),
    )?;
    for p in &r.patterns {
        println!("{}", p.display(&vocab));
    }
    Ok(())
}
```

## Data (`data`)

| Type | Used by | Constructor |
|---|---|---|
| `TransactionDb` | `fim`, itemset pattern variables, `decomp::itemset` | `new(Vec<Vec<u32>>)`, `with_n_items`, `.with_labels(Vec<i32>)`, `.with_vocabulary`, `read_tokens(BufRead)` (arbitrary string tokens, ids by first appearance) |
| `SequenceDb` | `spm`, sequence pattern variables | `new(seqs, times: Option<Vec<Vec<u64>>>)`, `with_n_items` |
| `EventSequence` | `fem`, episode pattern variables | `new(items, times: Option<Vec<u64>>)` |
| `LabeledBinaryDb` | `tree` | `new(rows, labels: Vec<u8>, n_items: Option<usize>)`; `to_transaction_db()` |
| `Vocabulary` | display | `identity()`, `from_names`, `name(id)`, `pattern_to_string(&[u32], sep)` |

Preprocessing helpers include `TransactionDb::{filter_infrequent, compact,
reorder_items, split_by_label, select_label, vertical_bitsets}`,
`SequenceDb::{compact, clean, spm_tables, next_pos_gap}`, all returning a
`Reindex` (`to_old`, `to_new`, `translate_back`, `translate_forward`) when
they renumber items. `data::absolute_minsup(f64, total)` is OscaR's rule
(a value in `(0, 1)` is a fraction, anything else an absolute count).

### File formats

`Format` (13 variants, `Format::ALL`) reads with `read(BufRead)`,
`read_str(&str)`, `read_path(path)`, each returning a `Dataset`
(`into_transactions`, `into_sequences`, `into_events`, `into_labeled`), and
writes with `write(&Dataset, &mut impl Write)`, `write_string`,
`write_path`. Blank lines, trailing whitespace and CRLF are tolerated; parse
errors carry the format name and line number. Item ids are kept as written,
except in the tree formats.

| `Format` | Produces | Syntax |
|---|---|---|
| `Tdb` | transactions | one transaction per line: `1 2 4` |
| `TdbWithLabel` | transactions + labels | trailing integer label: `1 2 4 1` |
| `Spade` | sequences (timed) | rows `sid time size item`, sids from 1 |
| `BSpade` | sequences (timed, named) | 2-line header (counts, then `[0, A, B, ...]` item names), rows as `Spade` plus a trailing support column |
| `Spmf` | sequences | `1 -1 2 -1 4 -1 -2` (`-1` ends an element, `-2` the sequence); one item per element |
| `SpmfWithHeader` | sequences (named) | `@ITEM=id=name` lines, then SPMF lines (elements may carry `<time>`) |
| `SpmfWithTime` | sequences (timed) | `<2> 1 -1 <5> 2 -1 -2` |
| `LongSequence` | events | every whitespace-separated item of every line, in order |
| `LongSequenceTime` | events (timed) | `item time` per line, times non-decreasing |
| `ProteinLongSequence` | events | FASTA-like letters, `A=1 .. Z=26`; `>` lines skipped |
| `Sparse` | labelled | 0-based feature ids then the 0/1 class: `0 3 1`; feature `f` becomes item `f + 1` |
| `BinaryPre` | labelled | class then one 0/1 column per feature: `1 0 1 0` |
| `BinaryPost` | labelled | `;`-separated CSV, header line, 0/1 columns then class |

Samples from [`tests/fixtures`](../../crates/yanju-mining/tests/fixtures) and
[`tests/data_formats.rs`](../../crates/yanju-mining/tests/data_formats.rs):

```text
# contextPasquier99.txt (Tdb)
1 3 4
2 3 5
1 2 3 5
2 5
1 2 3 5
```

```text
# small_fem.txt (LongSequence)
1 2 3 1 2 1 3 2 1
```

```text
# SpmfWithHeader
@ITEM=1=A
@ITEM=2=B
@ITEM=3=C
@ITEM=4=D
1 -1 2 -1 4 -1 3 -1 2 -1 -2
3 -1 2 -1 -2
```

```text
# Spade: sid time size item
1 2 1 1
1 5 1 2
2 1 1 3
2 2 1 2
```

```text
# BinaryPost
Feat_0;Feat_1;Feat_2;target
0;1;0;1
1;1;0;0
```

`SpmfWithTime` and `SpmfWithHeader` reject a file mixing timed and untimed
sequences, and SPMF elements holding more than one item (itemset sequences
are read by `pattern::ItemsetSeqDb::read_spmf`, see below).

### Format detection

`Format::detect_path(path)` (used by `mine_file`) looks at the extension and
the first 20 lines: `.sp` Spade, `.b` BSpade, `.fasta/.fa/.faa` or
letter-only content ProteinLongSequence, `.csv` or `;`-separated content
BinaryPost, `-1`/`-2` tokens or `.spmf` Spmf / SpmfWithHeader (`@` lines) /
SpmfWithTime (`<t>`), and purely numeric content Tdb (for extensions other
than `.tdb`/`.fimi`, a file where every line has exactly two numbers is
ambiguous and rejected). `TdbWithLabel`, `LongSequence`, `LongSequenceTime`,
`Sparse` and `BinaryPre` are never detected: pass the format explicitly
(`mine_file_as`, or `--format` in the `mine` example).

## Itemset mining (`fim`)

An itemset is one 0/1 variable per item id (`items[i] = 1` iff item `i` is
in the itemset; `items[0]`, epsilon, is fixed to 0). All globals keep the
cover in a reversible sparse bitset and never allocate while propagating.

| Constraint | Meaning | Posting helper |
|---|---|---|
| `Fim` | support `>= minsup` | `post_fim(solver, &items, minsup, &db)` |
| `ClosedFim` | support `>= minsup` and closed | `post_closed_fim`, `post_closed_fim_with(.., ClosedFimOptions)` |
| `CoverSize` | `sup` (int variable) = support | `post_cover_size(solver, &items, sup, &db)` |
| `CoverClosure` | `sup` = support and closed | `post_cover_closure` |
| `Closure` | closed, no frequency | `post_closure(solver, &items, &db)` |
| `Zdc` | `score = floor(f(p, n))` for a zero-diagonal-convex `ZdcFunction` (`InfGain`, `Chi2`, `Gini`, `Fisher`, `Scaled { f, scale }`) | `post_zdc(solver, p, n, n_pos, n_neg, f, score)` |

`add_item_vars(solver, &db)` creates the item variables; `support_order(&db)`
/ `support_order_vars` give OscaR's branching order (ascending support,
value 0 first); `itemset(store, &items)` decodes a solution.
`ItemsetModel::{frequent, closed, cover_size, cover_closure}` create and
constrain everything in one call. A discriminative model posts two
`CoverSize` (positive / negative transactions, see
`TransactionDb::split_by_label`) and a `Zdc`, as `DiscriminativeMiner` does.
`post_association_rule_nv` / `post_association_rule_nv_xyz` post the
native-variable association-rule model `X -> Y`.

From the `ItemsetModel` doctest
([`src/fim/model.rs`](../../crates/yanju-mining/src/fim/model.rs)):

```rust
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim::ItemsetModel;

let db = TransactionDb::new(vec![vec![1, 2], vec![1, 3], vec![1, 2, 3]]).unwrap();
let mut s = Solver::<TrailingStateManager>::new();
let m = ItemsetModel::frequent(&mut s, &db, 2).unwrap();
let mut found = Vec::new();
s.solve_all_with(|store| {
    found.push(m.itemset(store));
    SearchControl::Continue
});
found.sort();
assert_eq!(found, vec![vec![], vec![1], vec![1, 2], vec![1, 3], vec![2], vec![3]]);
```

Note that the native globals accept the empty itemset; `FimMiner` excludes it
unless `include_empty` is set.

## Sequence mining (`spm`)

A pattern of at most `L` items is an array `P[0..L)` of integer variables
over `{0} ∪ items`, epsilon-padded: `[a, b, 0, 0]` is `<a b>`
(`spm::decode(store, &vars)`). The globals enforce the epsilon-tail form and
`P[0] != 0`, so the empty pattern is never a solution.

| Constraint | Support | Posting helper (returns `P`) |
|---|---|---|
| `Ppic` | sequences containing the pattern as a subsequence (prefix projection) | `post_ppic(solver, max_len, minsup, &db)` |
| `Ppdc` | same, different counting strategy | `post_ppdc` |
| `PpMixed` | same, mixed strategy | `post_ppmixed` |
| `PpicT` | occurrences satisfying `TimeOptions` | `post_ppict(solver, max_len, minsup, &db, opts)?`, `post_ppict_with(.., span_bound)` |
| `PpicSup` | the support as an int variable `sup` over given `P` | `post_ppic_sup(solver, &vars, sup, &db)` |

`TimeOptions { min_span, max_span, min_gap, max_gap }` (constructor
`TimeOptions::new(min_span, max_span, min_gap, max_gap)`, OscaR order;
`Default` constrains nothing) uses the database time unit, or positions
`1..=len` when untimed: consecutive matched events satisfy
`min_gap <= Δt <= max_gap`, the whole occurrence
`min_span <= t_last - t_first <= max_span` (`min_span` only for patterns of
two items or more). `min_gap = 0` means "any later position".

Reference (unoptimised) support functions for checking: `spm::support`,
`spm::support_with_time`, `min_span_support(_in)`, and
`oscar_ppict_occurs` (a replay of OscaR's PPICt projection, which
under-counts some supports). The shared prefix-projection driver
(`spm/driver.rs`) is internal. Differences from OscaR are listed in the
module documentation of [`src/spm/mod.rs`](../../crates/yanju-mining/src/spm/mod.rs).

## Episode mining (`fem`)

Episodes are serial patterns in one long `EventSequence`, with the same
`P[0..L)` model as `spm`. Support counts occurrences **by start position**:
in `A B C A A B`, `<A B>` has support 3 (starts 0, 3 and 4).

| Constraint | Posting helper |
|---|---|
| `EpisodeSupport` | `post_episode_support(solver, max_len, minsup, &seq)` |
| `EpisodeSupportT` | `post_episode_support_t(solver, max_len, minsup, &seq, opts)` |

`episode_vars` restricts `P[0]` to the items with at least `minsup`
occurrences and the other positions to every item of the sequence (OscaR's
examples restrict all positions, which loses episodes ending with a rare
event). References: `fem::support`, `fem::support_with_time`.

## Pattern variables (`pattern`)

A pattern variable is a structured variable (`yanju_core::StructVar`) whose
domain is a set of patterns, whose decisions are refinements, and whose
occurrence state (cover, projected database) lives in the variable and is
shared by every constraint on it. These variables sit beside the
native-variable globals above, which remain the comparison baselines. Design:
[patternvar.md](../dev/design/patternvar.md); applications beyond mining:
[patternvar-beyond-mining.md](../dev/research/patternvar-beyond-mining.md).

### The `PatternVar` contract

`PatternVar<S>: StructVar<S>` ([`src/pattern/mod.rs`](../../crates/yanju-mining/src/pattern/mod.rs)):
refinements are `u32` codes; `candidates()`, `is_candidate(e)`,
`kernel_len()` (number of committed refinements, restored on backtrack),
`can_terminate()`, `termination_open()`, `support()` (support of the kernel,
an upper bound for the domain), `support_after(e, cap)` (extension support
with early stop), `support_lower_bound()`, `complete_support()`,
`forbid_terminate`, `commit(e)`, `refute(e)`, `forbid_everywhere(e)` and
`subpattern_anti_monotone()` (false for episodes). Mutators follow the
`StructVar` contract (bump the change counter, return `Failure` on an empty
domain, never run a fix-point). Decision op codes: `OP_COMMIT`,
`OP_TERMINATE`.

### Variables

| Variable | Language | Create with |
|---|---|---|
| `ItemsetPatternVar` | itemsets: required / possible / excluded items, cover of the required ones | `add_itemset_var(solver, &tdb)`; two over shared columns: `add_rule_vars` |
| `SequencePatternVar` | sequences: committed prefix, frontier, `Status` (`Possible`, `Terminated`, `Forbidden`), PPIC kernel | `add_sequence_var(solver, &sdb)` |
| `SequencePatternVar` (timed) | sequences under `TimeOptions` (PPICt kernel) | `add_timed_sequence_var(solver, &sdb, opts)?` |
| `SequencePatternVar` (episode) | serial episodes in an `EventSequence`, support by start | `add_episode_var(solver, &seq)`, `add_timed_episode_var(solver, &seq, opts)` |
| `ItemsetSequencePatternVar` | sequences of itemsets (SPADE language), refinements `s_ext(a)` = `2a`, `i_ext(a)` = `2a + 1` | `ItemsetSequencePatternVar::new(&ItemsetSeqDb, sm)`, then `solver.store_mut().add_struct_var(Box::new(v))` |

`ItemsetSeqDb::new(Vec<Vec<Vec<u32>>>)` / `try_new` / `read_spmf(path)`
(SPMF with several items per element; `@`, `#`, `%` lines skipped). Decode
solutions with `itemset_of(store, x)` and `sequence_of(store, x)`. The empty
pattern is a value of sequence and episode variables (exclude it with a
length constraint).

### Constraints and views

| Kind | Items (posting helper) |
|---|---|
| Generic | `MinSupport` (`post_min_support::<S, P>(solver, x, theta)`), `PatternSupport` support view (`add_support_var::<S, P>` returns an int variable) |
| Itemset | `ClosedItemset` (`post_closed_itemset`, `post_closed_itemset_with(.., ClosedOptions { unshared, dc_minsup })`), `ItemsetSize` (`add_size_var`), `ClassSupport` / `ClassSupports` (`add_class_support_var(solver, x, mask)?`, `add_class_support_vars`, masks from `class_mask(&tdb, label)?`), `MinAverage` (`post_min_average`), `ItemsetWeight` (`add_weight_var`), `ItemMembership` (`add_membership_vars`) |
| Sequence | `SequenceLength` (`post_sequence_length(solver, x, min, max)`), `PrefixAutomaton` with a `Dfa` (`post_prefix_automaton`; `Dfa::new(n_states, n_symbols, initial, &accepting, &transitions)?`, `Dfa::contains_subsequence`), `SymbolCount` (`post_symbol_count(solver, x, symbol, lo, hi)`), `UnitAppend` (`post_unit_append`), `MinSpanBound` (`post_min_span_bound`, timed variables), `SeqClassSupports` (`add_seq_class_support_vars(solver, x, &labels)?` returns `(p, n)`), `SequencePositions` bounded symbol view (`add_symbol_view(solver, x, len)`, to post native constraints such as `Regular` on a pattern) |
| Rules | `post_association_rule(solver, x, y, minsup, num, den)?` (returns `MiningError::InvalidParameter` when `num > 0` and `den == 0`): `NonEmpty` on both, `Disjoint`, `JointMinSupport`, `MinConfidence` (`num / den`; `num == 0` disables it) |
| Pattern sets | `post_pattern_set(solver, &tdb, k, minsup, coverage, max_overlap)` (`NonEmpty`, `MinSupport`, `LexLess`, `Coverage`, `MaxOverlap`); `post_concept_learning(solver, &tdb, k, minsup)?` returns the variables and an error variable linked by `ConceptError` (to minimise); `MinItemOrder` is also exported |

Discriminative mining on one variable: two class-support variables
(`add_class_support_vars`) plus `fim::post_zdc` on them.

### Search

`PatternBranching::<P>::new(x, selector)` is binary refinement branching
(`commit(e)` / `refute(e)`; for itemsets, require / exclude), so every
pattern is enumerated once. `Selector::{Smallest, Static(Vec<u32>),
MinExtensionSupport, MaxExtensionSupport}`. `.refute_first()` explores the
refute branch first (the native models' "value 0 first");
`.terminate_first()` branches terminate / forbid-terminate first where both
are possible. Once the pattern variable is fixed, the branching moves on to
the first unfixed integer variable.

### A minimal model

Closed, non-empty itemsets with support at least 2 (compiled and run; the
output is `[[3], [2, 5], [2, 3, 5], [1, 3], [1, 2, 3, 5]]`):

```rust
use yanju_core::{SearchControl, Solver, TrailingStateManager};
use yanju_mining::data::TransactionDb;
use yanju_mining::fim::support_order;
use yanju_mining::pattern::{
    add_itemset_var, add_size_var, itemset_of, post_closed_itemset, post_min_support,
    ItemsetPatternVar, PatternBranching, Selector,
};

type S = TrailingStateManager;
type P = ItemsetPatternVar<S>;

fn main() {
    let db = TransactionDb::new(vec![
        vec![1, 3, 4], vec![2, 3, 5], vec![1, 2, 3, 5], vec![2, 5], vec![1, 2, 3, 5],
    ])
    .unwrap();
    let mut s = Solver::<S>::new();
    let x = add_itemset_var(&mut s, &db); // the whole itemset, one variable
    post_min_support::<S, P>(&mut s, x, 2); // support >= 2
    post_closed_itemset(&mut s, x); // closed
    let size = add_size_var(&mut s, x); // |X| as an integer variable
    {
        let (sm, store) = s.parts_mut();
        let _ = store.get_int_var_mut(size).update_min(1, sm); // non-empty
    }
    s.set_branching(
        PatternBranching::<P>::new(x, Selector::Static(support_order(&db))).refute_first(),
    );
    let mut out = Vec::new();
    s.solve_all_with(|store| {
        out.push(itemset_of(store, x));
        SearchControl::Continue
    });
    println!("{out:?}");
}
```

The sequence form is the same with `add_sequence_var`, `type Q =
SequencePatternVar<S>`, `post_min_support::<S, Q>`, optionally
`post_sequence_length(&mut s, x, 1, max)`, `PatternBranching::<Q>` with
`Selector::MaxExtensionSupport`, and `sequence_of(store, x)`.

## Decomposed baselines (`decomp`)

Models built from generic `yanju-propagators` constraints only, the
declarative ("STD") baselines of the PatternVar study. They have the same
solutions as the native models
([`tests/decomp_parity.rs`](../../crates/yanju-mining/tests/decomp_parity.rs)).

| Model | Function | Notes |
|---|---|---|
| CP4IM itemsets (Guns, Nijssen, De Raedt 2011) | `post_std_itemset(solver, &tdb, &StdItemsetOptions { minsup, closed, support, class_masks })?` returns `StdItemsetModel { items, trans, support, class_supports }` | reified coverage / frequency / closedness sums; quadratic size, `std_itemset_entries(&tdb, closed)` gives the entry count |
| CPSM sequences (Negrevergne, Guns 2015) | `post_std_sequence(solver, max_len, minsup, &sdb, Option<TimeOptions>)?` returns `StdSequenceModel { pattern, embedded }` | one `EmbedReif` per sequence, `NonEmptyPattern`; `std_sequence_entries(&sdb, max_len)` |
| Concept learning (k-pattern set) | `post_std_concept_learning(solver, &tdb, k, minsup)?` returns `StdConceptModel { patterns, covered, err }` | labelled data; minimise `err` |

### Ablation switches

[`pattern::ablation`](../../crates/yanju-mining/src/pattern/ablation.rs):
`set_ablation(Ablation { coarse_events, dyn_dispatch, support_cache,
refinement_objects })` and `ablation()`. `SupportCache::{OnDemand (default),
Cached, Incremental}` selects how `ItemsetPatternVar` answers extension
support queries. Every setting enumerates the same solutions.

These settings are **process-wide** (a global atomic shared by every solver
and thread) and are read when a variable or constraint is built: they are
meant for experiment binaries that build one configuration at a time, not
for libraries or concurrent solvers. Dense vs sparse covers are switched
separately, also process-wide, with `yanju_propagators::bitset::set_dense_mode`.

## Optimal decision trees (`tree`)

Port of OscaR-ML's classification trees (Verhaeghe, Nijssen, Quimper,
Pesant, Schaus, Constraints 2020). A tree of depth `d` over a
`LabeledBinaryDb` (binary features, classes 0 / 1) is modelled by `DTree`:
one decision variable per internal node (the item it splits on, 0 = no
split) and count / error variables per node, linked by `CoverSizeSR`,
`SplitPossible`, `SplitUseful`, `Dummy`, `DummyEnd`, `Minimum2` and
`AllDiffExcept0`. The search is `yanju-search`'s AND/OR search with
DL8-style memoisation of completed sub-trees and upper-bound pruning.

One call: `learn_optimal_tree(&db, TreeConfig) -> TreeResult`
(`learn_optimal_tree_with::<S>` for another state manager).

| `TreeConfig` field | Default | Meaning |
|---|---|---|
| `depth` | 3 | maximum split levels (clamped to `MAX_DEPTH` = 16 and, if not complete, to the number of features; 0 = a single leaf) |
| `complete` | false | every leaf at exactly `depth` (can be infeasible) |
| `min_leaf` | `MinLeaf::Absolute(1)` | `Absolute(n)` or `Percent(p)` rows per leaf |
| `heuristic` | `ValueOrdering::Entropy` | feature order: `Lexico` (item id), `Entropy` (information gain at the root), `MinError` (error of the depth-1 split) |
| `cache` / `bound` | true / true | memoisation, upper-bound pruning |
| `time_limit` | None | wall-clock limit |

`TreeResult { tree: Option<DecisionTree>, error: Option<usize>, timed_out,
stats: TreeStats }`. After a time-out, `tree` is the best complete tree found
(often the root leaf). `DecisionTree` has `predict(row)`, `classify(row)`,
`error_on(&db)`, `depth()`, `n_leaves()`, `validate(&db)` (OscaR's
`Validation`), and OscaR's string syntax through `Display` / `FromStr`:
`<Class>:<Error>` or `<Feature>(<present>,<absent>)` with zero-based
features, e.g. `2(1:0,0:3)`. A `TIE` leaf predicts class 0.

```rust
use std::time::Duration;
use yanju_mining::data::Format;
use yanju_mining::tree::{learn_optimal_tree, MinLeaf, TreeConfig};

// Sparse format: 0-based feature ids, then the class.
let db = Format::Sparse
    .read_str("0 1 1\n1 0\n0 2 1\n2 0\n1 2 0\n0 1\n")
    .and_then(|d| d.into_labeled())
    .unwrap();
let cfg = TreeConfig {
    depth: 2,
    min_leaf: MinLeaf::Absolute(1),
    time_limit: Some(Duration::from_secs(60)),
    ..TreeConfig::default()
};
let r = learn_optimal_tree(&db, cfg);
let tree = r.tree.expect("a tree");
assert_eq!(tree.error_on(&db), r.error.unwrap());
println!("{tree}");
```

For a custom model, build `DTree::new(solver, &db, depth)?`, post with
`post_default(solver, threshold, complete, heuristic)?` (or the individual
`cst_*` methods), and run `DTree::search(solver, &yanju_search::AndOrConfig)`;
`TreeProblem` is the AND/OR problem adapter.

## Examples and tests

```sh
# One-call CLI (see Quick start)
cargo run -p yanju-mining --release --example mine -- fim <file> --minsup 0.4

# Pattern variables vs native variables: node counts and median times
cargo run --release -p yanju-mining --example pattern_bench -- \
    FILE FRACTION [RUNS] [frequent|closed|sequence|timed [MINSPAN MAXSPAN MINGAP MAXGAP]|episode [L [MINSPAN MAXSPAN MINGAP MAXGAP]]]
```

`pattern_bench` arguments are positional: `FRACTION` is the minimum support
as a fraction (rounded up, at least 1), `RUNS` defaults to 3 (plus one
warm-up), the mode defaults to `frequent`. `frequent` and `closed` read a
`Tdb` file; `sequence` and `timed` read an `Spmf` file (the time options
default to unconstrained); `episode` reads a `LongSequenceTime` file
(`item time` per line), `L` defaults to 5 and the four time options are used
only when all are given.

```sh
cargo test -p yanju-mining                      # all tests
cargo test -p yanju-mining --test api_miners    # one-call API
cargo test -p yanju-mining --test pattern_itemset --test pattern_sequence
cargo test -p yanju-mining --test decomp_parity
cargo test -p yanju-mining --test tree_optimal  # trees vs brute force
# Perf smoke tests, ignored by default
cargo test -p yanju-mining --release --test fim_perf -- --ignored --nocapture
```

Test families in [`tests/`](../../crates/yanju-mining/tests): OscaR's own
expectations (`fim_oscar`, `spm_oscar`, `fem_oscar`), brute-force and
proptest parity (`fim_parity`, `spm_bruteforce`, `fem_bruteforce`,
`pattern_*`, `class_supports`, `decomp_parity`), formats (`data_formats`,
`data_roundtrip`), trees (`tree_model`, `tree_optimal`, `tree_props`) and
ignored perf smoke tests (`fim_perf`, `spm_perf`, `fem_perf`, `tree_perf`).
`fim_perf` mines OscaR's mushroom data when `OSCAR_ML_FIM_DIR` points at
OscaR's `pm/data/fim` directory. `spm_oscar`'s Leviathan test reads
`$OSCAR_SPM_DATA` if set, otherwise downloads the file with `curl`, and is
skipped when that fails.
