// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

// Run: node crates/yanju-web/static/tests/replay.test.mjs
import assert from "node:assert/strict";
import { ReplayCursor, Timeline, normalizeEvent } from "../replay.js";
import { TreeBuilder, layout, nodeAt } from "../tree.js";

let step = 0;
const E = (type, o = {}) => ({ type, step: step++, ...o });
const push = (depth, v, val) => E("SearchPush", { depth, decision_var: v, decision_value: val });
const pop = (depth) => E("SearchPop", { depth });
const asg = (v, value) => E("VarAssigned", { var: v, value });

// normalizeEvent
assert.deepEqual(normalizeEvent({ SearchStarted: { step: 3 } }), { type: "SearchStarted", step: 3 });
assert.equal(normalizeEvent({ lagged: 4 }), null);
assert.equal(normalizeEvent({ truncated: { cap: 1 } }), null);

// cursor: depth, assignments with per-depth undo, pruning undo
{
  const c = new ReplayCursor();
  const evs = [
    asg(9, 1), // root-level: never undone
    push(1, 0, 2), asg(0, 2), E("DomainPruned", { var: 1, value: 2 }),
    E("MinUpdated", { var: 1, old_min: 0, new_min: 1 }),
    push(2, 1, 0), asg(1, 0),
  ];
  for (const e of evs) assert.equal(c.apply(e), null);
  assert.equal(c.depth, 2);
  assert.deepEqual([...c.assigned], [[9, 1], [0, 2], [1, 0]]);
  assert.equal(c.assignedDepth.get(1), 2);
  assert.equal(c.apply(pop(2)), null);
  assert.deepEqual([...c.assigned.keys()], [9, 0]);
  assert.ok(c.pruned.get(1).has(2));
  assert.equal(c.apply(pop(1)), null);
  assert.deepEqual([...c.assigned], [[9, 1]]);
  assert.equal(c.pruned.size, 0);
  assert.equal(c.bounds.size, 0);
  assert.equal(c.depth, 0);
}

// consistency errors leave the state untouched
{
  const c = new ReplayCursor();
  step = 0;
  assert.equal(c.apply(asg(0, 1)), null);
  assert.match(c.apply(asg(0, 2)), /already fixed/);
  assert.match(c.apply(E("DomainPruned", { var: 0, value: 1 })), /fixed to 1 but value pruned/);
  assert.match(c.apply(push(3, 0, 1)), /push to depth 3/);
  assert.match(c.apply(pop(1)), /pop at depth 1/);
  assert.match(c.apply({ type: "SearchPop", depth: 1, step: 0 }), /non-monotone/);
  assert.equal(c.assigned.get(0), 1);
  assert.equal(c.depth, 0);
}

// SearchStarted resets to the root (previous call ended at depth > 0)
{
  const c = new ReplayCursor();
  step = 0;
  for (const e of [asg(5, 1), push(1, 0, 0), asg(0, 0)]) c.apply(e);
  assert.equal(c.apply(E("SearchStarted")), null);
  assert.equal(c.depth, 0);
  assert.equal(c.assigned.size, 0);
  assert.equal(c.apply(push(1, 0, 0)), null);
}

// timeline: random access equals sequential replay, incl. backwards seeks
{
  step = 0;
  const evs = [E("SearchStarted")];
  for (let i = 0; i < 50; i++) {
    evs.push(push(1, 0, i), asg(0, i), E("DomainPruned", { var: 1, value: i }), pop(1));
  }
  const tl = new Timeline(evs, 7);
  for (const i of [199, 3, 100, 0, 150, 42, -1, 199]) {
    const cur = tl.seek(i);
    const ref = new ReplayCursor();
    for (let k = 0; k <= i; k++) assert.equal(ref.apply(evs[k]), null);
    assert.equal(cur.depth, ref.depth, `depth@${i}`);
    assert.deepEqual([...cur.assigned], [...ref.assigned], `assigned@${i}`);
    assert.equal(cur.step, ref.step);
  }
  // inconsistent event is reported, replay stops there
  const bad = [E("SearchStarted"), pop(1), asg(0, 0)];
  bad[2].step = 99;
  const t2 = new Timeline(bad);
  t2.seek(2);
  assert.equal(t2.error.index, 1);
}

// tree: failures, solutions, groups, cap, layout, nodeAt
{
  step = 0;
  const evs = [
    E("SearchStarted"),
    push(1, 0, 0), push(2, 1, 0), pop(2), // leaf failure
    push(2, 1, 1), E("SolutionFound", { objective: null }), pop(2), // solution leaf
    pop(1),
    E("SearchEnded", { status: "Sat" }),
    E("SearchStarted"), push(1, 0, 1), pop(1), E("SearchEnded", { status: "Unsat" }),
  ];
  const tb = new TreeBuilder();
  evs.forEach((e, i) => tb.add(e, i));
  assert.equal(tb.groups.length, 2);
  const g = tb.groups[0];
  assert.equal(g.status, "Sat");
  assert.equal(g.nodes, 3);
  assert.equal(g.solutions, 1);
  assert.equal(g.failures, 1);
  const [a] = g.root.children;
  assert.equal(a.children.length, 2);
  assert.ok(a.children[0].failed && !a.children[0].solution);
  assert.ok(a.children[1].solution && !a.children[1].failed);
  assert.equal(nodeAt(g, 2), a.children[0]);
  assert.equal(nodeAt(g, 4), a.children[1]);
  assert.equal(nodeAt(g, 3), a); // after pop of child
  const l = layout(g.root);
  assert.equal(l.width, 2);
  assert.equal(l.pos.get(a).x, 0.5);
  a.collapsed = true;
  assert.equal(layout(g.root).width, 1);

  // cap: hidden nodes keep the stack consistent
  step = 0;
  const tb2 = new TreeBuilder(2);
  const deep = [E("SearchStarted")];
  for (let d = 1; d <= 5; d++) deep.push(push(d, d, 0));
  for (let d = 5; d >= 1; d--) deep.push(pop(d));
  deep.push(E("SearchEnded", { status: "Unsat" }));
  deep.forEach((e, i) => tb2.add(e, i));
  assert.equal(tb2.nodeCount, 2);
  assert.equal(tb2.dropped, 3);
  assert.equal(tb2.stack.length, 1);
  assert.equal(tb2.groups[0].status, "Unsat");
}

// removal pushes (refutations): no fixed-value mismatch, labelled in path and tree
{
  step = 0;
  const c = new ReplayCursor();
  const rm = (depth, v, val) => E("SearchPushRemove", { depth, decision_var: v, decision_value: val });
  assert.equal(c.apply(push(1, 0, 2)), null);
  assert.equal(c.apply(asg(0, 2)), null);
  assert.equal(c.apply(pop(1)), null);
  assert.equal(c.apply(rm(1, 0, 2)), null);
  assert.deepEqual(c.path, [{ depth: 1, var: 0, value: 2, remove: true }]);
  // var 5 fixed to 1, removal of 1 is not a replay mismatch (the node fails)
  const c2 = new ReplayCursor();
  assert.equal(c2.apply(asg(5, 1)), null);
  assert.equal(c2.apply(rm(1, 5, 1)), null);

  step = 0;
  const tb = new TreeBuilder(100);
  const evs = [E("SearchStarted"), push(1, 0, 2), pop(1), rm(1, 0, 2), pop(1), E("SearchEnded", { status: "Unsat" })];
  evs.forEach((e, i) => tb.add(e, i));
  const kids = tb.groups[0].root.children;
  assert.equal(kids.length, 2);
  assert.equal(kids[0].decision.remove, false);
  assert.equal(kids[1].decision.remove, true);
}

console.log("replay.test.mjs: all tests passed");
