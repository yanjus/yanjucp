// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

// Pure helpers (no DOM): incremental search-tree builder, per-solve grouping
// and a tidy-ish layout. Events are the normalised objects of replay.js.

export const MAX_NODES = 5000;
const HIDDEN = Symbol("hidden");

export class TreeBuilder {
  constructor(maxNodes = MAX_NODES) {
    this.maxNodes = maxNodes;
    this.groups = []; // one per SearchStarted (plus an implicit one)
    this.stack = [];
    this.nodeCount = 0;
    this.dropped = 0; // pushes not materialised because of the cap
  }

  _group(startStep, idx, implicit = false) {
    const root = this._mk(null, null, "root", startStep, idx);
    const g = {
      id: this.groups.length, root, startStep, endStep: null, status: null, implicit,
      startIdx: idx, endIdx: null, nodes: 0, solutions: 0, failures: 0, runs: [],
    };
    this.groups.push(g);
    this.stack = [root];
    return g;
  }

  _mk(parent, decision, label, step, idx) {
    return {
      parent, decision, label, step, startIdx: idx, endIdx: Infinity, children: [],
      solution: false, failed: false, collapsed: false, depth: parent ? parent.depth + 1 : 0,
    };
  }

  get current() {
    return this.groups[this.groups.length - 1];
  }

  add(ev, idx) {
    if (ev.type === "SearchStarted") {
      this._group(ev.step, idx);
      return;
    }
    if (!this.groups.length) {
      if (!["SearchPush", "SearchPushRemove", "SearchPop", "SolutionFound"].includes(ev.type)) return;
      this._group(ev.step, idx, true);
    }
    const g = this.current;
    g.endIdx = idx;
    const top = this.stack[this.stack.length - 1];
    switch (ev.type) {
      case "SearchPush":
      case "SearchPushRemove": {
        if (top === HIDDEN || this.nodeCount >= this.maxNodes) {
          this.dropped += 1;
          this.stack.push(HIDDEN);
          break;
        }
        const n = this._mk(top, { var: ev.decision_var, value: ev.decision_value, remove: ev.type === "SearchPushRemove" }, null, ev.step, idx);
        top.children.push(n);
        this.stack.push(n);
        this.nodeCount += 1;
        g.nodes += 1;
        break;
      }
      case "SearchPop": {
        if (this.stack.length <= 1) break;
        const n = this.stack.pop();
        if (n !== HIDDEN) {
          n.endIdx = idx;
          if (!n.children.length && !n.solution) {
            n.failed = true;
            g.failures += 1;
          }
        }
        break;
      }
      case "SolutionFound":
        g.solutions += 1;
        if (top !== HIDDEN) top.solution = true;
        break;
      case "PropagationFinished":
        if (ev.result === "Failure" && top !== HIDDEN && top !== undefined) top.failed = true;
        break;
      case "SearchEnded":
        g.endStep = ev.step;
        g.status = ev.status;
        break;
      default:
        break;
    }
  }
}

/** Node whose push..pop interval contains event index `i` (deepest), within group `g`. */
export function nodeAt(g, i) {
  let n = g.root;
  for (;;) {
    let next = null;
    for (const c of n.children) {
      if (c.startIdx <= i && i < c.endIdx) { next = c; break; }
    }
    if (!next) return n;
    n = next;
  }
}

/**
 * Layout: x = leaf slot (parents centred), y = depth. Collapsed nodes count as
 * leaves. Returns {nodes:[{n,x,y}], width, height, edges:[[a,b]]} in slot units.
 */
export function layout(root) {
  const pos = new Map();
  const order = [];
  const st = [[root, 0]];
  while (st.length) {
    const top = st[st.length - 1];
    const [n, ci] = top;
    const kids = n.collapsed ? [] : n.children;
    if (ci < kids.length) {
      top[1] += 1;
      st.push([kids[ci], 0]);
    } else {
      st.pop();
      order.push(n);
    }
  }
  let slot = 0;
  let maxDepth = 0;
  for (const n of order) {
    const kids = n.collapsed ? [] : n.children;
    let x;
    if (!kids.length) x = slot++;
    else x = (pos.get(kids[0]).x + pos.get(kids[kids.length - 1]).x) / 2;
    pos.set(n, { x, y: n.depth });
    if (n.depth > maxDepth) maxDepth = n.depth;
  }
  const nodes = [];
  const edges = [];
  for (const n of order) {
    const p = pos.get(n);
    nodes.push({ n, x: p.x, y: p.y });
    if (n.parent && pos.has(n.parent)) edges.push([n.parent, n]);
  }
  return { nodes, edges, pos, width: Math.max(slot, 1), height: maxDepth + 1 };
}
