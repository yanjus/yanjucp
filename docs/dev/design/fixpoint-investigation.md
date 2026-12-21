> Moved from `experiments/FIXPOINT-INVESTIGATION.md` on the PatternVar campaign. Paths such as `tools/`, `jobs/`, `results/`, `bin/` and `search-loop-prototypes.patch` refer to `experiments/` on the paper branch `ja/cpaior/exp`; `pvbench` is its `cp-bench` runner.

# Why the native rules model is 1.75x slower than CP4AR (2026-12-11)

Trigger: M1+ (PARTB-RESULTS, Part C). Our `nv` association-rule model and
Belaid et al.'s CP4AR jar (OscaR) explore the same tree (node ratio
0.999) but `nv` takes 1.75x the time. Question: what does our core do
differently from MaxiCP and OscaR, and is the domain representation part
of it?

Reference code read: MaxiCP (github johnaoga/maxicp @fbb09d4,
`cp/engine/core/MaxiCP.java`, `CPIntVarImpl.java`), OscaR
(bitbucket oscarlib/oscar @c0315ca, `oscar-cp/.../core/CPStore.scala`,
`variables/CPIntVarAdaptable.scala`, `CPBoolVarImpl.scala`).

Workload: `pvbench --task rules --arm nv`, chess, minsup 0.75, minconf 0.9
(1,088,117 rules, 2,176,331 nodes), login node, release build, one run
each (times move by a few %).

## 1. Propagation: the cause

| engine | how a change reaches the constraints |
|---|---|
| MaxiCP | per variable `onDomain` / `onBind` / `onBounds` stacks; a domain write calls `scheduleAll(list)`; a `scheduled` flag deduplicates; `fixPoint()` drains a priority queue |
| OscaR | per variable `onBindL2` / `onBoundsL2` / `onDomainL2` watcher lists (+ L1 delta events); a write enqueues only those; `isEnqueuable` flag; priority queues L1 then L2 |
| ours, `SimpleFixPoint` (the solver default, used by every pvbench run) | no watch lists: every propagator starts dirty, and after any `Changed` **every other propagator is dirty again** (`solver.rs` `fix_point`, `*d = j != i`) |
| ours, `yanju_propagators::PropFifo/VarFifoStamped/PropCounterLifo/PropCyclicSweep` (`sched.rs`) | watch lists, but changes are found by scanning: per revision a size snapshot of the whole scope before and a diff after; per fix-point a stamp pass over every variable (`seed` / `commit`) |
| ours, `QueueFixPoint` (prototype, d28b2d3) | watch lists fed by a write log (`get_int_var_mut` appends the id), filtered by stamps; structured variables by signature |

The rules model has n + 5 propagators (n ternary channels `z = x + y`, two
size sums over n items, the confidence row, two `CoverSize` over n
items), so `SimpleFixPoint` revises ~163 propagators per node, 159 of them
for nothing. The PV model has ~5 propagators, so the same loop costs it
little: this biases every table against models with many small
constraints (NV with channels or queries, all STD decompositions), not
against single-global NV arms.

| `--fixpoint` | nv (ms) | pv (ms) | revisions / node (nv) |
|---|---|---|---|
| simple (default) | 8494 | 1449 | 162.9 (159.3 idle) |
| ac3 | 6532 | 1551 | n/a (counters not wired in yanju-propagators) |
| ac2001 | 6659 | 1554 | |
| ac4 | 5453 | 1690 | |
| ac6 | 5350 | 1700 | |
| events (AB2 `EventFixPoint`) | 11063 | 1638 | 5.2 (signature of every scope per round) |
| queue (`QueueFixPoint`) | **3506** | 1672 | 5.2 (1.6 idle) |

Same answers and same tree under every fix-point (and the whole test
suite passes with `QueueFixPoint` as the default, `CP_QUEUE_FIXPOINT=1`:
660 / 660). Profiles: `SimpleFixPoint` 27.5% in `WeightedSum::propagate`
(idle revisions of the channels), 11% the loop, 10% trail writes of the
incremental sums' reversible counters; `CoverSize` ~26%. AC-3: 21% the
loop, 6% `Watches` (snapshot / diff over the 76-item `CoverSize` scope).

Note: `yanju-bridges` (native backend) and the decision-tree search already
default to AC-3; only pvbench runs on `SimpleFixPoint`.

## 2. Domain representation: not the cause

Our 0/1 variables are `Domain` Bitsets under `DomainStorage::Auto` (one
inline word, cached min / max / size; `is_fixed` is one load). MaxiCP uses
reversible sparse sets, OscaR a dedicated `CPBoolVarImpl` and
`CPIntVarAdaptable` (interval until the first hole, then sparse). Forcing
our Boolean domains to the sparse (`Discrete`) storage, and the covers to
dense bitsets (`--dense`), under both fix-points:

| | simple | queue |
|---|---|---|
| Bitset domains (default) | 8284 | 3486 |
| Bitset + `--dense` covers | 8305 | 3592 |
| Discrete domains | 8255 | 3556 |
| Discrete + `--dense` | 8285 | 3530 |

Within +-3%. `is_fixed` shows up in profiles (7-9%) because of how often
the loops call it, not because it is slow. Trailing a write is one
`Arc::clone` per variable per level (OscaR: one trail entry), not a
factor either.

## 3. Two O(#variables) scans per node in the search loop

Once the fix-point is a queue, the profile is led by `is_fixed` (17.5%),
called from the search loop, not from propagators:

| | ours | OscaR / MaxiCP |
|---|---|---|
| solution test | `store.all_fixed()` at **every node** (`solver.rs`, search loop): scans all integer variables until an unfixed one (~230 here) | a solution is a node where the branching has no decision left |
| static branching | `StaticOrder::next_decision` rescans the order **from index 0** at every node (documented as a deliberate stateless O(n) scan) | `BinaryStaticOrderBranching` keeps the first unbound index in a `ReversibleInt` (`depthRev`): amortised O(1) |

Prototypes (env-gated, not committed; `search-loop-prototypes.patch`):
`CP_SOLUTION_BY_BRANCHING` (solution = branching returns `None`, checked
by `all_fixed` in debug builds) and `CP_STATIC_CACHE` (StaticOrder start
cached per trail level). nv, chess 0.75 / 0.9, ms:

| | simple | queue |
|---|---|---|
| neither | 8084 | 3401 |
| solution by branching | 7861 | 3129 |
| static cache | 7913 | 3145 |
| both | 7384 | **2728** |

pv: 1414-1650 in every cell. Same answers and tree. Test suite with all
three prototypes on (`CP_QUEUE_FIXPOINT=1 CP_SOLUTION_BY_BRANCHING=1
CP_STATIC_CACHE=1`): 656 passed, 4 failed, all prototype artefacts (two
cancel-flag tests that count nodes at the moment of cancellation, which
moves because the prototype asks the branching before the limit check;
two allocation tests that see the prototype's `env::var_os` read).

## 4. Against CP4AR on the same node (CascadeLake, untimed, one run)

`pvbench-qproto` (queue prototype; search-loop prototypes off) and the
CP4AR jar on the same node, chess, minconf 0.9; search ms:

| minsup | CP4AR | nv simple | nv ac6 | nv queue | pv simple | pv queue |
|---|---|---|---|---|---|---|
| 2397 (0.75) | 5877 | 14459 (2.46x) | 10306 (1.75x) | 6782 (1.15x) | 2737 (0.47x) | 3110 |
| 2236 (0.70) | 14037 | 38288 (2.73x) | 27172 (1.94x) | 17356 (1.24x) | 7200 (0.51x) | 8149 |

Same rules and essentially the same tree (CP4AR 0.03% more nodes). With
the queue, nv is within 1.15-1.24x of CP4AR; the search-loop fixes take
another ~20% off nv locally, which would put it at or below CP4AR.

## 5. What it means for the tables

* Every timed table ran on `SimpleFixPoint`, `all_fixed()` per node and
  the O(n) `StaticOrder`. All three cost per node in proportion to the
  number of propagators / variables of the *model*, so they penalise the
  arms with many small constraints or many integer variables: NV with
  channels or queries (rules, C1/C2 query blocks), all STD
  decompositions, `nv-dup`. Single-global NV arms (`nv-fim`,
  `nv-coversize`, ClosedFim, PPIC, PPICt, EpisodeSupport) pay the two
  search-loop scans over their item / position variables but almost no
  fix-point overhead. PV arms branch on one structured variable and have
  few integer variables: unaffected by the scans, and 7-17% slower on the
  queue-based fix-points (their structured variables are checked by
  signature).
* Domain representation (Bitset vs sparse) is not a factor.

## 6. Engine fixes (ffdff23) and validation (2026-12-11)

User decision: fix the engine and rerun every Rust arm.

* `QueueFixPoint` is the solver default (write-log watch lists for integer
  and structured variables; set / sequence writes revise everyone); models
  with at most `SWEEP_MAX_PROPAGATORS` = 8 propagators are swept as
  `SimpleFixPoint` did (there the queue's bookkeeping costs more than it
  saves: forcing the queue gives disc pv 1.15-1.24x, rules pv 1.10x).
* Solution = branching returns no decision and `all_fixed()`; clock read
  every 64 nodes.
* `StaticOrder` resumes at the first unfixed index recorded for the
  deepest still-open trail frame (`StateManager::frame_token`).
* Bug found by the tests and fixed: changes of variables no scoped
  propagator watches did not wake empty-scope propagators.

Why the old design: `SimpleFixPoint` and `all_fixed()` date from the first
core commit (simplest correct loop, no scope contract, all variable kinds
without special cases); the AC-x queues came later as opt-in properties
(yanju-bridges and the tree search switched to AC-3, pvbench never did);
`StaticOrder` was deliberately stateless (correct under any backtracking
pattern; the branching trait gets an immutable state manager). No memory
argument: the queue adds O(sum of scopes) watch lists and a log drained
at every revision.

Engine check (`tools/engine_check.py`, `results/engine-check`, exclusive
CascadeLake, 388 sampled runs x {p11, p12 default, p12 queue, p12 simple}):
0 answer mismatches, 0 node-count differences; new / old: STD 0.13-0.32
(spm-timed std 0.80), rules nv 0.41-0.48, single-global NV 0.78-0.91, PV
0.96-1.00 (pv-closed-dc 0.76-0.79, fem pv 0.81), PPIC family 0.89-1.02,
spm-timed (nv-ppict and pv-timed alike) 1.04-1.06 (also with the simple
loop: search-loop / layout, not the queue). ALL 0.903.

Rerun: `jobs/p12-r1.tsv` (3499 Rust runs, every grid merged, results
`results/p12`), `bin/pvbench-p12` (ffdff23 + tools), then reps 2-5.
External arms keep their runs.

p12 rep 1 found a build-time bug the engine check could not see (it only
sampled runs of 2-60 s): `QueueFixPoint::add_propagator` deduplicated a
variable's watchers with `contains`, quadratic when thousands of
propagators share a variable. STD models (one constraint per transaction)
built for minutes, outside the search time limit, and 70 STD runs were
killed at 720 s; done spm/spm-timed STD runs built 180-240x slower than on
p11. No other arm's build time moved. Fix ff3d3dc (check the last
watcher only; fim/accidents 300000 std: build 4.0 s, done in 16.6 s,
where p11 timed out at the root after 30 s). The same rep also had 34
`spm-disc` runs with an unsubstituted `@LABELS@` (now done by
`gen_jobs.py`, 92dcd4c) and 2 Slurm step failures. p12 is discarded:
rep 1 reruns whole on `bin/pvbench-p13` (`jobs/p13-r1.tsv`, 3499 runs,
`results/p13`, array 11893294), then reps 2-5.
