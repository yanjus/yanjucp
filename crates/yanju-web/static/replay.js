// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

// Pure helpers (no DOM): client-side replay cursor mirroring yanju-trace's
// `ReplayCursor`, plus a timeline with checkpoints for fast scrubbing.
// Events are normalised objects: { type: "SearchPush", step, ...fields }.

/** Normalise a serde externally-tagged frame `{"Variant": {...}}`; null if not an event. */
export function normalizeEvent(frame) {
  if (!frame || typeof frame !== "object") return null;
  const keys = Object.keys(frame);
  if (keys.length !== 1) return null;
  const type = keys[0];
  const body = frame[type];
  if (!body || typeof body !== "object" || typeof body.step !== "number") return null;
  return { type, ...body };
}

export class ReplayCursor {
  constructor() {
    this.reset();
    this.lastStep = null;
  }

  reset() {
    this.depth = 0;
    this.step = null;
    this.assigned = new Map(); // var -> value
    this.assignedDepth = new Map(); // var -> depth
    this.undo = []; // undo[d-1] = log entries made at depth d
    this.path = []; // decisions [{depth,var,value}] for depths 1..depth
    this.pruned = new Map(); // var -> Set(values) (extra info, undone on pop)
    this.bounds = new Map(); // var -> {min?, max?}
  }

  clone() {
    const c = new ReplayCursor();
    c.depth = this.depth;
    c.step = this.step;
    c.lastStep = this.lastStep;
    c.assigned = new Map(this.assigned);
    c.assignedDepth = new Map(this.assignedDepth);
    c.undo = this.undo.map((l) => l.slice());
    c.path = this.path.slice();
    c.pruned = new Map([...this.pruned].map(([k, s]) => [k, new Set(s)]));
    c.bounds = new Map([...this.bounds].map(([k, b]) => [k, { ...b }]));
    return c;
  }

  _log(entry) {
    if (this.undo.length) this.undo[this.undo.length - 1].push(entry);
  }

  /** Apply one event; returns null on success or an error string (state untouched). */
  apply(ev) {
    if (this.lastStep !== null && ev.step <= this.lastStep) {
      return `non-monotone step ${ev.step} after ${this.lastStep}`;
    }
    const fixed = (v) => this.assigned.get(v);
    switch (ev.type) {
      case "SearchPush":
      case "SearchPushRemove": {
        if (ev.depth !== this.depth + 1) return `push to depth ${ev.depth} from depth ${this.depth}`;
        const remove = ev.type === "SearchPushRemove";
        const old = fixed(ev.decision_var);
        // A removal never contradicts the state (the node just fails).
        if (!remove && old !== undefined && old !== ev.decision_value) {
          return `decision x${ev.decision_var}=${ev.decision_value} but var is fixed to ${old}`;
        }
        this.depth = ev.depth;
        this.undo.push([]);
        this.path.push({ depth: ev.depth, var: ev.decision_var, value: ev.decision_value, remove });
        break;
      }
      case "SearchPop": {
        if (this.depth === 0 || ev.depth !== this.depth) {
          return `pop at depth ${ev.depth} but state depth is ${this.depth}`;
        }
        this.depth -= 1;
        this.path.pop();
        const log = this.undo.pop() || [];
        for (let i = log.length - 1; i >= 0; i--) this._undoEntry(log[i]);
        break;
      }
      case "SearchStarted":
        this.reset();
        break;
      case "VarAssigned": {
        const old = fixed(ev.var);
        if (old !== undefined && old !== ev.value) {
          return `x${ev.var} already fixed to ${old}, event assigns ${ev.value}`;
        }
        if (old === undefined) {
          this.assigned.set(ev.var, ev.value);
          this.assignedDepth.set(ev.var, this.depth);
          this._log({ t: "assign", var: ev.var });
        }
        break;
      }
      case "DomainPruned": {
        if (fixed(ev.var) === ev.value) return `x${ev.var} fixed to ${ev.value} but value pruned`;
        let s = this.pruned.get(ev.var);
        if (!s) this.pruned.set(ev.var, (s = new Set()));
        if (!s.has(ev.value)) {
          s.add(ev.value);
          this._log({ t: "prune", var: ev.var, value: ev.value });
        }
        break;
      }
      case "MinUpdated": {
        const f = fixed(ev.var);
        if (f !== undefined && f < ev.new_min) return `x${ev.var} fixed below new min ${ev.new_min}`;
        this._bound(ev.var, "min", ev.new_min);
        break;
      }
      case "MaxUpdated": {
        const f = fixed(ev.var);
        if (f !== undefined && f > ev.new_max) return `x${ev.var} fixed above new max ${ev.new_max}`;
        this._bound(ev.var, "max", ev.new_max);
        break;
      }
      default:
        break;
    }
    this.step = ev.step;
    this.lastStep = ev.step;
    return null;
  }

  _bound(v, side, val) {
    let b = this.bounds.get(v);
    if (!b) this.bounds.set(v, (b = {}));
    this._log({ t: "bound", var: v, side, old: b[side] });
    b[side] = val;
  }

  _undoEntry(e) {
    if (e.t === "assign") {
      this.assigned.delete(e.var);
      this.assignedDepth.delete(e.var);
    } else if (e.t === "prune") {
      const s = this.pruned.get(e.var);
      if (s) {
        s.delete(e.value);
        if (!s.size) this.pruned.delete(e.var);
      }
    } else if (e.t === "bound") {
      const b = this.bounds.get(e.var);
      if (b) {
        if (e.old === undefined) delete b[e.side];
        else b[e.side] = e.old;
        if (b.min === undefined && b.max === undefined) this.bounds.delete(e.var);
      }
    }
  }
}

/**
 * Random-access replay over an append-only event list. `seek(i)` returns the
 * cursor after applying events[0..=i] (i = -1: empty state). Stops at the first
 * inconsistent event and reports it in `error` ({index, message}).
 */
export class Timeline {
  constructor(events, every = 2000) {
    this.events = events;
    this.every = every;
    this.checkpoints = new Map(); // idx -> cursor after applying events[idx]
    this.cur = new ReplayCursor();
    this.idx = -1;
    this.error = null;
  }

  seek(i) {
    i = Math.min(i, this.events.length - 1);
    if (i < this.idx || (this.error && this.error.index <= i && i < this.idx)) {
      let best = -1;
      for (const k of this.checkpoints.keys()) if (k <= i && k > best) best = k;
      this.cur = best >= 0 ? this.checkpoints.get(best).clone() : new ReplayCursor();
      this.idx = best;
      this.error = null;
    }
    while (this.idx < i && !this.error) {
      const ev = this.events[this.idx + 1];
      const msg = this.cur.apply(ev);
      if (msg) {
        this.error = { index: this.idx + 1, message: msg };
        break;
      }
      this.idx += 1;
      if (this.idx % this.every === this.every - 1 && !this.checkpoints.has(this.idx)) {
        this.checkpoints.set(this.idx, this.cur.clone());
      }
    }
    return this.cur;
  }
}
