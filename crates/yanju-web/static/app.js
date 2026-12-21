// YAnJu CP Solver (Yet ANother JUstified) - yanju-web
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: Apache-2.0

// YAnJu CP single-page UI: editor (7a), builder (7b), debugger (7c).
// Vanilla ES modules, no network dependencies beyond this server.
import { ReplayCursor, Timeline, normalizeEvent } from "/replay.js";
import { TreeBuilder, MAX_NODES, layout, nodeAt } from "/tree.js";

const $ = (id) => document.getElementById(id);
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k instanceof Node ? k : String(k));
  return e;
}
const clear = (n) => { while (n.firstChild) n.firstChild.remove(); };
const JSON_HDR = { "Content-Type": "application/json" };

// ---------------------------------------------------------------- tabs
const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(t, focus) {
  for (const x of tabs) {
    const on = x === t;
    x.setAttribute("aria-selected", on);
    x.tabIndex = on ? 0 : -1;
    $(x.getAttribute("aria-controls")).hidden = !on;
  }
  if (focus) t.focus();
  if (t.id === "tab-debugger") scheduleRender(true);
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => selectTab(t));
  t.addEventListener("keydown", (e) => {
    const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (d) { selectTab(tabs[(i + d + tabs.length) % tabs.length], true); e.preventDefault(); }
  });
});

// ---------------------------------------------------------------- JSON formatting
/** Pretty JSON for a CpModel: one line per var/constraint, otherwise 2-space indent. */
function fmtModel(m) {
  const j = JSON.stringify;
  if (!m || !Array.isArray(m.vars) || !Array.isArray(m.constraints)) return j(m, null, 2);
  const list = (a) => (a.length ? "[\n" + a.map((x) => "    " + j(x)).join(",\n") + "\n  ]" : "[]");
  const rest = Object.entries(m).filter(([k]) => k !== "vars" && k !== "constraints");
  const parts = [`  "vars": ${list(m.vars)}`, `  "constraints": ${list(m.constraints)}`];
  for (const [k, v] of rest) parts.push(`  ${j(k)}: ${j(v)}`);
  return "{\n" + parts.join(",\n") + "\n}\n";
}

// ---------------------------------------------------------------- templates
const mkVars = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const TEMPLATES = {
  "n-queens (n)": (n) => {
    const vars = mkVars(n, (i) => ({ name: `q${i}`, min: 0, max: n - 1 }));
    const cons = [{ kind: "AllDifferent", vars: mkVars(n, (i) => i), params: [] }];
    for (let i = 0; i < n; i++) {
      vars.push({ name: `d${i}`, min: -n, max: 2 * n }, { name: `e${i}`, min: 0, max: 3 * n });
      cons.push({ kind: "Linear", vars: [i, n + 2 * i], params: [1, -1, -i] }); // d_i = q_i + i
      cons.push({ kind: "Linear", vars: [i, n + 2 * i + 1], params: [1, -1, i - n] }); // e_i = q_i - i + n
    }
    cons.push({ kind: "AllDifferent", vars: mkVars(n, (i) => n + 2 * i), params: [] });
    cons.push({ kind: "AllDifferent", vars: mkVars(n, (i) => n + 2 * i + 1), params: [] });
    return { vars, constraints: cons, objective: null, search: { branching: mkVars(n, (i) => i), heuristic: "FirstFail" } };
  },
  "pigeonhole (n pigeons, n-1 holes: UNSAT)": (n) => ({
    vars: mkVars(n, (i) => ({ name: `p${i}`, min: 0, max: Math.max(n - 2, 0) })),
    constraints: [{ kind: "AllDifferent", vars: mkVars(n, (i) => i), params: [] }],
    objective: null,
    search: { branching: [], heuristic: "FirstFail" },
  }),
  "scheduling (Cumulative, minimise sum of starts)": () => ({
    vars: [
      ...mkVars(5, (i) => ({ name: `s${i}`, min: 0, max: 10 })),
      { name: "total", min: 0, max: 50 },
    ],
    constraints: [
      // capacity 3, durations 3,2,2,3,1, demands 2,2,1,2,3
      { kind: "Cumulative", vars: [0, 1, 2, 3, 4], params: [3, 3, 2, 2, 3, 1, 2, 2, 1, 2, 3] },
      { kind: "Linear", vars: [0, 1, 2, 3, 4, 5], params: [1, 1, 1, 1, 1, -1, 0] }, // total = sum s_i
    ],
    objective: { var: 5, minimize: true },
    search: { branching: [], heuristic: "FirstFail" },
  }),
  "magic square 3x3 (AllDifferent + Linear sums)": () => {
    const rows = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
    return {
      vars: mkVars(9, (i) => ({ name: `c${Math.floor(i / 3)}${i % 3}`, min: 1, max: 9 })),
      constraints: [
        { kind: "AllDifferent", vars: mkVars(9, (i) => i), params: [] },
        ...rows.map((r) => ({ kind: "Linear", vars: r, params: [1, 1, 1, 15] })),
      ],
      objective: null,
      search: { branching: [], heuristic: "DomDeg" },
    };
  },
  "table (allowed tuples, maximise z)": () => ({
    vars: [{ name: "x", min: 0, max: 3 }, { name: "y", min: 0, max: 3 }, { name: "z", min: 0, max: 3 }],
    constraints: [{ kind: "Table", vars: [0, 1, 2], params: [0, 1, 2, 1, 2, 3, 2, 0, 1, 3, 3, 0] }],
    objective: { var: 2, minimize: false },
    search: { branching: [], heuristic: "InputOrder" },
  }),
};

const src = $("src");
const tplSel = $("tpl");
for (const k of Object.keys(TEMPLATES)) tplSel.append(el("option", { value: k }, k));
$("tpl-load").addEventListener("click", () => {
  const f = TEMPLATES[tplSel.value];
  if (!f) return;
  const n = Math.max(1, Math.min(200, parseInt($("tpl-n").value, 10) || 8));
  setSource(fmtModel(f(n)));
});
$("fmt").addEventListener("click", () => {
  try { setSource(fmtModel(JSON.parse(src.value))); } catch { /* validation shows the error */ }
});

// ---------------------------------------------------------------- editor
const gutter = $("gutter");
let lines = 0;
function updateGutter() {
  const n = src.value.split("\n").length;
  if (n !== lines) {
    gutter.textContent = Array.from({ length: n }, (_, i) => i + 1).join("\n");
    lines = n;
  }
  gutter.scrollTop = src.scrollTop;
}
function setSource(text) {
  src.value = text;
  updateGutter();
  scheduleValidate(0);
}
src.addEventListener("scroll", () => { gutter.scrollTop = src.scrollTop; });
let escPressed = false;
src.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { escPressed = true; return; }
  if (e.key !== "Tab" || e.ctrlKey || e.metaKey || e.altKey) { escPressed = false; return; }
  if (escPressed) { escPressed = false; return; } // let focus leave
  e.preventDefault();
  const v = src.value;
  const [a, b] = [src.selectionStart, src.selectionEnd];
  const ls = v.lastIndexOf("\n", a - 1) + 1;
  if (a === b && !e.shiftKey) { src.setRangeText("  ", a, b, "end"); }
  else {
    const block = v.slice(ls, b).split("\n");
    const out = block.map((l) => (e.shiftKey ? l.replace(/^ {1,2}/, "") : "  " + l));
    src.setRangeText(out.join("\n"), ls, b, "select");
    src.setSelectionRange(ls, ls + out.join("\n").length);
  }
  onEdit();
});
function onEdit() { updateGutter(); scheduleValidate(400); }
src.addEventListener("input", onEdit);

// live validation
const vbox = $("validation");
let vTimer = 0;
let vAbort = null;
function showValidation(cls, text) { vbox.className = "msg " + cls; vbox.textContent = text; }
function scheduleValidate(ms) { clearTimeout(vTimer); vTimer = setTimeout(validate, ms); }
function jsonErrorWhere(e, text) {
  const m = /position (\d+)/.exec(e.message);
  if (m) {
    const pre = text.slice(0, +m[1]);
    const line = pre.split("\n").length;
    return ` (line ${line}, column ${pre.length - pre.lastIndexOf("\n")})`;
  }
  return "";
}
async function validate() {
  const text = src.value;
  if (!text.trim()) { showValidation("", "Empty model."); return null; }
  let model;
  try { model = JSON.parse(text); }
  catch (e) { showValidation("err", `JSON: ${e.message}${jsonErrorWhere(e, text)}`); return null; }
  if (vAbort) vAbort.abort();
  vAbort = new AbortController();
  try {
    const r = await fetch("/api/validate", { method: "POST", headers: JSON_HDR, body: JSON.stringify({ model }), signal: vAbort.signal });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok) showValidation("ok", `Valid model: ${model.vars.length} vars, ${model.constraints.length} constraints.`);
    else showValidation("err", j.error || `HTTP ${r.status}`);
    return r.ok ? model : null;
  } catch (e) {
    if (e.name !== "AbortError") showValidation("warn", `validation unavailable: ${e.message}`);
    return null;
  }
}

// ---------------------------------------------------------------- run + results
const runs = []; // {first, last, n, names}
let lastNames = [];
$("run").addEventListener("click", run);
function intOrNull(id) { const v = $(id).value.trim(); return v === "" ? null : Math.max(0, parseInt(v, 10)); }
async function run() {
  const res = $("results");
  let model;
  try { model = JSON.parse(src.value); } catch (e) { return showResultError("Invalid JSON: " + e.message); }
  const config = { time_limit_ms: intOrNull("c-time") || 10000, all_solutions: $("c-all").checked };
  const nodes = intOrNull("c-nodes");
  if (nodes != null) config.node_limit = nodes;
  if ($("c-all").checked) config.max_solutions = intOrNull("c-max") || 1000;
  if ($("c-trace").checked) {
    config.trace = { domain_events: $("c-dom").checked };
    const s = intOrNull("c-snap");
    if (s) config.trace.snapshot_interval = s;
  }
  const btn = $("run");
  btn.disabled = true;
  clear(res);
  res.append(el("p", { class: "hint" }, "Running..."));
  try {
    const r = await fetch("/api/solve", { method: "POST", headers: JSON_HDR, body: JSON.stringify({ model, config }) });
    const j = await r.json().catch(() => ({ error: `HTTP ${r.status} (non-JSON response)` }));
    if (!r.ok) return showResultError(`${r.status}: ${j.error}`);
    lastNames = (model.vars || []).map((v) => v.name);
    if (j.trace) { runs.push({ ...j.trace, n: runs.length + 1 }); scheduleRender(true); }
    renderResults(j);
  } catch (e) {
    showResultError(e.message);
  } finally {
    btn.disabled = false;
  }
}
function showResultError(msg) {
  const res = $("results");
  clear(res);
  res.append(el("div", { class: "card" }, el("div", { class: "msg err", role: "alert" }, msg)));
}
function renderResults(j) {
  const res = $("results");
  clear(res);
  const stats = Object.entries(j.stats || {});
  const head = el("div", {},
    el("span", { class: `badge ${j.status}` }, j.status), " ",
    j.objective != null ? el("span", {}, `objective = ${j.objective} `) : "",
    j.optimal ? el("span", { class: "badge Sat" }, "optimal") : "",
    j.truncated ? el("span", { class: "msg warn" }, ` truncated at ${j.max_solutions} solutions`) : "",
    j.trace ? el("span", { class: "hint" }, ` trace steps ${j.trace.first_step}..${j.trace.last_step}`) : "");
  const dl = el("dl", { class: "stats" }, stats.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v))));
  const sols = j.solutions || [];
  let table = el("p", { class: "hint" }, "No solutions.");
  if (sols.length) {
    const names = sols[0].map((_, i) => lastNames[i] ?? `x${i}`);
    const tbody = el("tbody");
    const more = el("button", { type: "button" }, "Show more");
    let count = 0;
    const renderRows = () => {
      for (const s of sols.slice(count, count + 200)) { count++; tbody.append(el("tr", {}, el("th", {}, count), s.map((v) => el("td", {}, v)))); }
      more.hidden = count >= sols.length;
    };
    more.addEventListener("click", renderRows);
    renderRows();
    table = el("div", {}, el("div", { class: "hint" }, `${sols.length} solution(s)`),
      el("div", { class: "tbl" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "#"), names.map((n) => el("th", {}, n)))), tbody)), more);
  }
  res.append(el("div", { class: "card" }, el("h2", {}, "Result"), head, dl, table));
}

// ---------------------------------------------------------------- builder (7b)
let KINDS = { kinds: [], heuristics: [], consistency: [], engines: [] };
const B = { vars: [], cons: [], objMode: "none", objVar: 0, heur: "", cons2: "", branching: [] };
const draft = { kind: "", vars: [], params: [], raw: "", editing: null };
let readParams = () => [];
const vname = (i) => B.vars[i]?.name ?? `?${i}`;

function fillSelect(sel, items, keep = true) {
  const old = sel.value;
  clear(sel);
  for (const [v, t] of items) sel.append(el("option", { value: v }, t));
  if (keep && items.some(([v]) => String(v) === old)) sel.value = old;
}
const varOptions = (first) => [...(first ? [["", first]] : []), ...B.vars.map((v, i) => [i, `${i}: ${v.name}`])];

function chipPicker(chipsEl, selEl, list, onChange) {
  const render = () => {
    clear(chipsEl);
    list.forEach((vi, pos) => chipsEl.append(el("span", { class: "chip" }, vname(vi),
      el("button", { type: "button", "aria-label": `remove ${vname(vi)}`, onclick: () => { list.splice(pos, 1); render(); onChange(); } }, "x"))));
    fillSelect(selEl, varOptions("add..."), false);
  };
  selEl.addEventListener("change", () => {
    if (selEl.value !== "") { list.push(+selEl.value); render(); onChange(); }
  });
  return render;
}

function renderVars() {
  const box = $("b-vars");
  clear(box);
  B.vars.forEach((v, i) => {
    const upd = (k, num) => (e) => { v[k] = num ? parseInt(e.target.value, 10) : e.target.value; renderDerived(); };
    box.append(el("div", { class: "rowitem" }, el("span", { class: "mono" }, i),
      el("input", { value: v.name, "aria-label": `name of variable ${i}`, onchange: upd("name") }),
      el("input", { type: "number", class: "num", value: v.min, "aria-label": `min of ${v.name}`, onchange: upd("min", true) }),
      el("input", { type: "number", class: "num", value: v.max, "aria-label": `max of ${v.name}`, onchange: upd("max", true) }),
      el("button", { type: "button", onclick: () => deleteVar(i) }, "Delete")));
  });
  renderDerived();
}
function renderDerived() {
  const keepObj = $("bo-var").value;
  fillSelect($("bo-var"), varOptions(), false);
  if (keepObj !== "" && +keepObj < B.vars.length) $("bo-var").value = keepObj;
  scopeRender(); branchRender(); renderCons(); renderParams();
}
function deleteVar(i) {
  const dropped = B.cons.filter((c) => c.vars.includes(i)).length;
  B.cons = B.cons.filter((c) => !c.vars.includes(i));
  const shift = (a) => a.filter((x) => x !== i).map((x) => (x > i ? x - 1 : x));
  B.cons.forEach((c) => { c.vars = c.vars.map((x) => (x > i ? x - 1 : x)); });
  B.branching.splice(0, B.branching.length, ...shift(B.branching));
  draft.vars.splice(0, draft.vars.length, ...shift(draft.vars));
  draft.editing = null;
  B.vars.splice(i, 1);
  renderVars();
  $("b-msg").textContent = dropped ? `Removed ${dropped} constraint(s) that used the variable.` : "";
}
$("bv-add").addEventListener("click", () => {
  const name = $("bv-name").value.trim() || `x${B.vars.length}`;
  const [min, max] = [parseInt($("bv-min").value, 10), parseInt($("bv-max").value, 10)];
  const err = $("bv-err");
  if (!Number.isFinite(min) || !Number.isFinite(max) || min > max) { err.textContent = "min and max must be integers with min <= max"; return; }
  if (B.vars.some((v) => v.name === name)) { err.textContent = `name "${name}" already used`; return; }
  err.textContent = "";
  B.vars.push({ name, min, max });
  $("bv-name").value = "";
  renderVars();
});

const kindInfo = () => KINDS.kinds.find((k) => k.kind === draft.kind);
const scopeRender = chipPicker($("bc-chips"), $("bc-addvar"), draft.vars, () => { captureParams(); renderParams(); });
const branchRender = chipPicker($("bb-chips"), $("bb-add"), B.branching, () => {});
$("bc-all").addEventListener("click", () => { captureParams(); draft.vars.splice(0, draft.vars.length, ...B.vars.map((_, i) => i)); scopeRender(); renderParams(); });
$("bc-clear").addEventListener("click", () => { captureParams(); draft.vars.splice(0); scopeRender(); renderParams(); });
$("bc-kind").addEventListener("change", (e) => { draft.kind = e.target.value; draft.params = []; draft.raw = ""; renderParams(); });

function captureParams() { try { draft.params = readParams(); } catch { /* keep previous */ } }
function numInput(v, label) { return el("input", { type: "number", class: "num", value: v, "aria-label": label }); }
function renderParams() {
  const box = $("bc-params");
  clear(box);
  const info = kindInfo();
  $("bc-doc").textContent = info ? `${info.vars_doc} Params: ${info.params_doc}` : "";
  if (!info) return;
  const p = draft.params;
  const n = draft.vars.length;
  if (info.form === "linear") {
    const ins = draft.vars.map((vi, k) => numInput(p.length === n + 1 ? p[k] : 1, `coefficient of ${vname(vi)}`));
    const rhs = numInput(p.length === n + 1 ? p[n] : 0, "right-hand side");
    box.append(el("div", { class: "pgrid" }, draft.vars.flatMap((vi, k) => [el("span", {}, "coef"), ins[k], el("span", { class: "mono" }, vname(vi))]),
      el("span", {}, "rhs ="), rhs, el("span", {})));
    readParams = () => [...ins, rhs].map((i) => +i.value);
  } else if (info.form === "cumulative") {
    const ok = p.length === 1 + 2 * n;
    const cap = numInput(ok ? p[0] : 1, "capacity");
    const dur = draft.vars.map((vi, k) => numInput(ok ? p[1 + k] : 1, `duration of ${vname(vi)}`));
    const dem = draft.vars.map((vi, k) => numInput(ok ? p[1 + n + k] : 1, `demand of ${vname(vi)}`));
    box.append(el("div", {}, "capacity ", cap),
      el("div", { class: "pgrid" }, el("span", {}, "task"), el("span", {}, "duration"), el("span", {}, "demand"),
        draft.vars.flatMap((vi, k) => [el("span", { class: "mono" }, vname(vi)), dur[k], dem[k]])));
    readParams = () => [cap, ...dur, ...dem].map((i) => +i.value);
  } else if (info.form === "durations") {
    const dur = draft.vars.map((vi, k) => numInput(p.length === n ? p[k] : 1, `duration of ${vname(vi)}`));
    box.append(el("div", { class: "pgrid" }, draft.vars.flatMap((vi, k) => [el("span", { class: "mono" }, vname(vi)), dur[k], el("span", {}, "duration")])));
    readParams = () => dur.map((i) => +i.value);
  } else if (info.form === "ints") {
    const t = el("input", { value: draft.raw || p.join(", "), placeholder: info.params_example || "1, 2, 3", "aria-label": "params (comma separated integers)" });
    t.size = 48;
    box.append(el("label", {}, "Params ", t));
    readParams = () => {
      draft.raw = t.value;
      const nums = t.value.split(/[\s,]+/).filter(Boolean).map(Number);
      if (nums.some((x) => !Number.isInteger(x))) throw new Error("params must be integers separated by commas");
      return nums;
    };
  } else {
    readParams = () => [];
  }
}
$("bc-save").addEventListener("click", () => {
  const err = $("bc-err");
  try {
    if (!draft.kind) throw new Error("choose a kind");
    if (!draft.vars.length) throw new Error("scope is empty: add at least one variable");
    const c = { kind: draft.kind, vars: draft.vars.slice(), params: readParams() };
    if (draft.editing != null) B.cons[draft.editing] = c; else B.cons.push(c);
    err.textContent = "";
    draft.editing = null; draft.params = []; draft.raw = "";
    draft.vars.splice(0);
    $("bc-save").textContent = "Add constraint";
    $("bc-cancel").hidden = true;
    renderDerived();
  } catch (e) { err.textContent = e.message; }
});
$("bc-cancel").addEventListener("click", () => {
  draft.editing = null; draft.vars.splice(0); draft.params = []; draft.raw = "";
  $("bc-save").textContent = "Add constraint"; $("bc-cancel").hidden = true; renderDerived();
});
function renderCons() {
  const box = $("b-cons");
  clear(box);
  B.cons.forEach((c, i) => {
    const txt = `${c.kind}(${c.vars.map(vname).join(", ")})${c.params.length ? " [" + (c.params.length > 12 ? c.params.slice(0, 12).join(", ") + ", ..." : c.params.join(", ")) + "]" : ""}`;
    box.append(el("div", { class: "rowitem" }, el("span", { class: "grow mono", title: txt }, txt),
      el("button", { type: "button", onclick: () => {
        draft.kind = c.kind; draft.vars.splice(0, draft.vars.length, ...c.vars); draft.params = c.params.slice(); draft.raw = "";
        draft.editing = i; $("bc-kind").value = c.kind; $("bc-save").textContent = "Update constraint"; $("bc-cancel").hidden = false;
        scopeRender(); renderParams();
      } }, "Edit"),
      el("button", { type: "button", onclick: () => { B.cons.splice(i, 1); if (draft.editing === i) draft.editing = null; renderCons(); } }, "Delete")));
  });
  if (!B.cons.length) box.append(el("p", { class: "hint" }, "No constraints yet."));
}
$("b-reset").addEventListener("click", () => {
  location.reload();
});
$("b-gen").addEventListener("click", () => {
  const msg = $("b-msg");
  if (!B.vars.length) { msg.textContent = "Add at least one variable."; return; }
  const mode = $("bo-mode").value;
  if (mode !== "none" && $("bo-var").value === "") { msg.textContent = "Choose an objective variable."; return; }
  const model = {
    vars: B.vars.map((v) => ({ ...v })),
    constraints: B.cons.map((c) => ({ ...c })),
    objective: mode === "none" ? null : { var: +$("bo-var").value, minimize: mode === "min" },
    search: { branching: B.branching.slice(), heuristic: $("bs-heur").value || null },
  };
  if ($("bs-cons").value) model.search.consistency = $("bs-cons").value;
  if ($("bs-eng").value) model.search.engine = $("bs-eng").value;
  if (src.value.trim() && !confirm("Replace the editor contents with the generated JSON?")) return;
  setSource(fmtModel(model));
  msg.textContent = "Generated into the editor (one-way).";
  selectTab($("tab-editor"), true);
});
async function loadKinds() {
  try {
    const r = await fetch("/api/kinds");
    KINDS = await r.json();
  } catch { $("b-msg").textContent = "Could not load /api/kinds: builder limited."; }
  fillSelect($("bc-kind"), KINDS.kinds.map((k) => [k.kind, k.kind]));
  draft.kind = $("bc-kind").value;
  fillSelect($("bs-heur"), [["", "(default)"], ...KINDS.heuristics.map((h) => [h, h])]);
  fillSelect($("bs-cons"), [["", "(default: AC2001)"], ...KINDS.consistency.map((h) => [h, h])]);
  fillSelect($("bs-eng"), [["", "(default: Queue)"], ...KINDS.engines.map((h) => [h, h])]);
  renderVars();
}

// ---------------------------------------------------------------- debugger (7c)
const MAX_EVENTS = 400000;
const ROW = 20;
const D = {
  events: [], tb: new TreeBuilder(MAX_NODES), lastStep: -1, sel: -1, follow: true, group: null,
  fidx: [], fdone: 0, fkey: "", types: new Set(), capped: false, focus: null, treeKey: "", dirty: false,
  notices: new Set(), lag: { events: 0, gaps: 0, el: null },
};
D.tl = new Timeline(D.events);

function notice(msg) {
  if (D.notices.has(msg)) return;
  D.notices.add(msg);
  $("d-notices").append(el("div", { class: "notice", role: "status" }, msg));
}
// One aggregated line for every unrecoverable gap (separate notices would
// flood the page when the server has no trace file to refill from).
function lagNotice(n) {
  D.lag.events += n;
  D.lag.gaps += 1;
  const msg = `Lagged: ${D.lag.events} event(s) in ${D.lag.gaps} gap(s) were missed and could not be recovered (no server trace file, or it is full or failed). The tree and replay may be incomplete.`;
  if (!D.lag.el) {
    D.lag.el = el("div", { class: "notice", role: "status" }, msg);
    $("d-notices").append(D.lag.el);
  } else D.lag.el.textContent = msg;
}
function addEvent(ev) {
  if (ev.step <= D.lastStep) return false; // dedupe across reconnect / snapshot
  if (D.events.length >= MAX_EVENTS) {
    if (!D.capped) { D.capped = true; notice(`Client stored ${MAX_EVENTS} events; further events are not recorded. Use Clear.`); }
    return false;
  }
  D.lastStep = ev.step;
  const i = D.events.push(ev) - 1;
  D.tb.add(ev, i);
  if (!D.types.has(ev.type)) {
    D.types.add(ev.type);
    fillSelect($("l-type"), [["", "all"], ...[...D.types].sort().map((t) => [t, t])]);
  }
  return true;
}
function handleFrame(text) {
  let f;
  try { f = JSON.parse(text); } catch { return; }
  if (f.lagged !== undefined) lagNotice(f.lagged);
  else if (f.truncated) notice(`Catch-up truncated (cap ${f.truncated.cap}): steps ${f.truncated.skipped_from_step}..${f.truncated.skipped_to_step} skipped. Replay may be inconsistent after the gap.`);
  else if (f.catchup_error) notice(`Catch-up error: ${f.catchup_error}`);
  else if (f.snapshot_spill) {
    const s = f.snapshot_spill;
    if (s.exhausted) notice(`Snapshot spill file full or failed (${s.disk_bytes} bytes on disk${s.error ? ": " + s.error : ""}): the oldest replay snapshots are now evicted.`);
    else notice(`Replay snapshots exceeded the memory budget (${s.memory_budget} bytes): the oldest are spilled to disk on the server.`);
  }
  else if (f.trace_file_full) notice(`Trace file full (${f.trace_file_full.max_bytes} bytes) at step ${f.trace_file_full.at_step}: reconnect catch-up cannot supply later steps; live streaming continues.`);
  else {
    const ev = normalizeEvent(f);
    if (ev && addEvent(ev)) scheduleRender(false);
  }
}

// websocket with auto-reconnect
let ws = null;
let backoff = 500;
let reconnectTimer = 0;
const status = $("ws-status");
function setStatus(on, text) { status.className = "pill " + (on ? "on" : "off"); status.textContent = "trace: " + text; }
function connect(since) {
  clearTimeout(reconnectTimer);
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/trace/stream` + (since != null ? `?since=${since}` : "");
  const s = new WebSocket(url);
  ws = s;
  s.onopen = () => { backoff = 500; setStatus(true, "live"); };
  s.onmessage = (m) => handleFrame(m.data);
  s.onclose = () => {
    if (ws !== s) return;
    setStatus(false, "disconnected, retrying");
    reconnectTimer = setTimeout(() => connect(D.lastStep >= 0 ? D.lastStep : null), backoff);
    backoff = Math.min(backoff * 2, 10000);
  };
  s.onerror = () => s.close();
}
function clearDebugger() {
  D.events.length = 0;
  Object.assign(D, { tb: new TreeBuilder(MAX_NODES), lastStep: -1, sel: -1, follow: true, group: null, fidx: [], fdone: 0, fkey: "", capped: false, focus: null, treeKey: "" });
  D.tl = new Timeline(D.events);
  D.notices.clear();
  D.lag = { events: 0, gaps: 0, el: null };
  clear($("d-notices"));
  scheduleRender(true);
}
$("d-clear").addEventListener("click", clearDebugger);
// The server's ring buffer (`/trace/snapshot`), normalised, unknown frames dropped.
async function fetchSnapshot() {
  const arr = await (await fetch("/trace/snapshot")).json();
  return arr.map(normalizeEvent).filter(Boolean);
}
$("d-reconnect").addEventListener("click", async () => {
  clearDebugger();
  const old = ws; ws = null;
  if (old) old.close();
  try { // `since=0` replays steps > 0 only: take step 0 from the ring buffer
    const first = (await fetchSnapshot()).find((e) => e.step === 0);
    if (first) addEvent(first);
  } catch { /* offline: connect anyway */ }
  connect(0);
});
$("d-snapshot").addEventListener("click", async () => {
  try {
    for (const ev of await fetchSnapshot()) addEvent(ev);
    scheduleRender(true);
  } catch (e) { notice("snapshot failed: " + e.message); }
});

// ---- description helpers
const dname = (i) => lastNames[i] ?? `x${i}`;
function describe(ev) {
  switch (ev.type) {
    case "DomainPruned": return `${dname(ev.var)} != ${ev.value}`;
    case "VarAssigned": return `${dname(ev.var)} = ${ev.value}`;
    case "MinUpdated": return `${dname(ev.var)} min ${ev.old_min} -> ${ev.new_min}`;
    case "MaxUpdated": return `${dname(ev.var)} max ${ev.old_max} -> ${ev.new_max}`;
    case "PropagationStarted": return ev.propagator_name;
    case "PropagationFinished": return `${ev.propagator_name} ${ev.result}`;
    case "SearchPush": return `depth ${ev.depth}: ${dname(ev.decision_var)} = ${ev.decision_value}`;
    case "SearchPushRemove": return `depth ${ev.depth}: ${dname(ev.decision_var)} != ${ev.decision_value}`;
    case "SearchPop": return `depth ${ev.depth}`;
    case "SolutionFound": return ev.objective != null ? `objective ${ev.objective}` : "";
    case "SnapshotTaken": return `#${ev.snapshot_id} depth ${ev.depth}`;
    case "SnapshotSkipped": return `depth ${ev.depth}: ${ev.reason}`;
    case "SearchEnded": return ev.status;
    default: return "";
  }
}
const evVar = (ev) => ev.var ?? ev.decision_var;
const rowClass = (ev) => (ev.type === "SolutionFound" ? "k-sol" : ev.type === "PropagationFinished" && ev.result === "Failure" ? "k-fail" : "");

// ---- render scheduling
let renderTimer = 0;
let forceTree = false;
function scheduleRender(tree) {
  forceTree ||= tree;
  if (renderTimer) return;
  renderTimer = setTimeout(() => { renderTimer = 0; const t = forceTree; forceTree = false; renderDebugger(t); }, 120);
}
function dbgVisible() { return !$("panel-debugger").hidden; }

function groupRange() {
  const g = D.group != null ? D.tb.groups[D.group] : null;
  if (!g) return [0, Math.max(D.events.length - 1, 0)];
  return [g.startIdx, g.endIdx ?? g.startIdx];
}
function currentGroup() {
  return D.group != null ? D.tb.groups[D.group] : D.tb.groups[D.tb.groups.length - 1];
}
function renderDebugger(treeToo) {
  const n = D.events.length;
  $("d-count").textContent = `${n} events` + (D.tb.dropped ? `, ${D.tb.dropped} tree nodes beyond the ${MAX_NODES} cap not drawn` : "");
  if (!dbgVisible()) return;
  const [lo, hi] = groupRange();
  const range = $("s-range");
  range.min = lo; range.max = hi;
  if (D.follow || D.sel < lo || D.sel > hi) D.sel = D.follow ? hi : Math.min(Math.max(D.sel, lo), hi);
  if (n === 0) D.sel = -1;
  range.value = Math.max(D.sel, 0);
  renderGroups();
  renderInfo();
  renderTree(treeToo);
  renderLog();
}
function select(i, fromUser = true) {
  const [lo, hi] = groupRange();
  D.sel = Math.min(Math.max(i, lo), hi);
  D.follow = D.sel >= hi && D.group == null;
  if (fromUser) scrollLogTo(D.sel);
  renderDebugger(false);
}
$("s-range").addEventListener("input", (e) => select(+e.target.value));
const step = (d) => () => select((D.sel < 0 ? 0 : D.sel) + d);
$("s-prev").addEventListener("click", step(-1)); $("s-next").addEventListener("click", step(1));
$("s-b100").addEventListener("click", step(-100)); $("s-f100").addEventListener("click", step(100));
$("s-first").addEventListener("click", () => select(groupRange()[0]));
$("s-last").addEventListener("click", () => select(groupRange()[1]));

function renderGroups() {
  const ul = $("d-groups");
  clear(ul);
  const mk = (id, text) => el("li", { role: "option", tabindex: "0", "aria-selected": D.group === id, onclick: () => pickGroup(id),
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickGroup(id); } } }, text);
  ul.append(mk(null, `All events (${D.events.length})`));
  const runOf = (g) => runs.find((r) => g.startStep >= r.first_step && g.startStep <= r.last_step);
  for (const g of D.tb.groups) {
    const r = runOf(g);
    ul.append(mk(g.id, `${r ? `run #${r.n} ` : ""}solve ${g.id + 1}${g.implicit ? " (joined mid-search)" : ""} - step ${g.startStep}${g.endStep != null ? ".." + g.endStep : ".."} ${g.status ?? "running"}, ${g.nodes} nodes, ${g.solutions} sol, ${g.failures} fail`));
  }
  ul.setAttribute("role", "listbox");
}
function pickGroup(id) {
  D.group = id; D.follow = id == null; D.focus = null; D.treeKey = "";
  if (id != null) D.sel = D.tb.groups[id].startIdx;
  renderDebugger(true);
}

function renderInfo() {
  const box = $("s-info");
  clear(box);
  if (D.sel < 0 || !D.events.length) { box.append(el("p", { class: "hint" }, "No events yet. Run a model with Trace enabled.")); return; }
  const cur = D.tl.seek(D.sel);
  const ev = D.events[D.sel];
  box.append(el("p", {}, el("b", {}, `#${D.sel} step ${ev.step} ${ev.type}`), " ", describe(ev)));
  if (D.tl.error && D.tl.error.index <= D.sel) {
    box.append(el("p", { class: "msg warn" }, `Replay inconsistent at event ${D.tl.error.index}: ${D.tl.error.message} (joined mid-search or gap in the stream); state below is as of event ${D.tl.idx}.`));
  }
  const path = cur.path.map((p) => `${dname(p.var)}${p.remove ? "≠" : "="}${p.value}`).join(" > ") || "(root)";
  box.append(el("p", {}, `depth ${cur.depth}: `, el("span", { class: "mono" }, path)));
  const vf = $("l-var").value === "" ? null : +$("l-var").value;
  const asg = [...cur.assigned].filter(([v]) => vf == null || v === vf).sort((a, b) => a[0] - b[0]);
  const prn = [...new Set([...cur.pruned.keys(), ...cur.bounds.keys()])].filter((v) => vf == null || v === vf).sort((a, b) => a - b);
  const cap = (a, k) => a.slice(0, k);
  const t1 = el("table", {}, el("thead", {}, el("tr", {}, ["var", "value", "depth"].map((h) => el("th", {}, h)))),
    el("tbody", {}, cap(asg, 200).map(([v, val]) => el("tr", {}, el("td", {}, dname(v)), el("td", {}, val), el("td", {}, cur.assignedDepth.get(v))))));
  const t2 = el("table", {}, el("thead", {}, el("tr", {}, ["var", "bounds", "pruned"].map((h) => el("th", {}, h)))),
    el("tbody", {}, cap(prn, 100).map((v) => {
      const b = cur.bounds.get(v) || {};
      const p = [...(cur.pruned.get(v) || [])].sort((a, c) => a - c);
      return el("tr", {}, el("td", {}, dname(v)), el("td", {}, `${b.min ?? "-"}..${b.max ?? "-"}`), el("td", {}, p.length > 12 ? p.slice(0, 12).join(",") + `, +${p.length - 12}` : p.join(",")));
    })));
  box.append(el("div", { class: "grid2" },
    el("div", {}, el("b", {}, `Assignments (${asg.length}${asg.length > 200 ? ", first 200" : ""})`), el("div", { class: "tbl" }, t1)),
    el("div", {}, el("b", {}, `Domain pruning at this step (${prn.length}${prn.length > 100 ? ", first 100" : ""} vars)`), el("div", { class: "tbl" }, t2))));
}

// ---- tree
const XS = 34, YS = 46, PAD = 24;
const SVGNS = "http://www.w3.org/2000/svg";
const sv = (tag, attrs = {}) => { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
let treeNodeEls = new Map();
function nodeLabel(n) { return n.decision ? `${dname(n.decision.var)}${n.decision.remove ? "≠" : "="}${n.decision.value}` : "root"; }
function renderTree(force) {
  const g = currentGroup();
  const wrap = $("t-wrap");
  const note = $("t-note");
  if (!g) { clear(wrap); note.textContent = ""; return; }
  const key = `${g.id}:${g.nodes}:${g.failures}:${g.solutions}:${D.tb.dropped}:${g.endIdx}`;
  if (force || key !== D.treeKey) {
    D.treeKey = key;
    const L = layout(g.root);
    const svg = sv("svg", { width: L.width * XS + PAD * 2, height: L.height * YS + PAD * 2, role: "img", "aria-label": "search tree" });
    const gE = sv("g", { transform: `translate(${PAD},${PAD})` });
    const at = (n) => L.pos.get(n);
    for (const [a, b] of L.edges) {
      const [pa, pb] = [at(a), at(b)];
      gE.append(sv("path", { class: "edge", d: `M${pa.x * XS},${pa.y * YS} L${pb.x * XS},${pb.y * YS}` }));
    }
    treeNodeEls = new Map();
    for (const { n, x, y } of L.nodes) {
      const cls = ["tn", n.solution ? "sol" : n.failed ? "fail" : "", n.collapsed ? "col" : ""].join(" ");
      const ge = sv("g", { class: cls, transform: `translate(${x * XS},${y * YS})` });
      const t = sv("title"); t.textContent = `${nodeLabel(n)} (step ${n.step})${n.collapsed ? " [collapsed]" : ""}`;
      ge.append(t, sv("circle", { r: 7 }));
      if (L.nodes.length < 1500 || n.collapsed) {
        const tx = sv("text", { y: 20, "text-anchor": "middle" });
        tx.textContent = nodeLabel(n) + (n.collapsed ? ` +${countDesc(n)}` : "");
        ge.append(tx);
      }
      ge.addEventListener("click", (e) => (e.shiftKey ? toggle(n) : jumpTo(n)));
      treeNodeEls.set(n, ge);
      gE.append(ge);
    }
    svg.append(gE);
    wrap.replaceChildren(svg);
    note.textContent = `(${g.nodes} nodes${D.tb.dropped ? `, capped at ${MAX_NODES}` : ""}, ${g.failures} failures, ${g.solutions} solutions)`;
  }
  // highlight scrub position + keyboard focus
  const curNode = D.sel >= 0 && D.sel >= g.startIdx && D.sel <= (g.endIdx ?? g.startIdx) ? nodeAt(g, D.sel) : null;
  for (const [n, e] of treeNodeEls) {
    e.classList.toggle("cur", n === curNode);
    e.classList.toggle("foc", n === D.focus);
  }
  const ce = curNode && treeNodeEls.get(curNode);
  if (ce && D.follow === false && wrap.dataset.lastcur !== String(D.sel)) {
    const r = ce.getBoundingClientRect(), w = wrap.getBoundingClientRect();
    if (r.left < w.left || r.right > w.right || r.top < w.top || r.bottom > w.bottom) ce.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  wrap.dataset.lastcur = String(D.sel);
  wrap.setAttribute("aria-label", D.focus ? `search tree, focused node ${nodeLabel(D.focus)}` : "search tree");
}
function countDesc(n) { let c = 0; const st = [...n.children]; while (st.length) { const x = st.pop(); c++; st.push(...x.children); } return c; }
function jumpTo(n) { D.focus = n; D.follow = false; select(Math.min(n.startIdx, groupRange()[1])); }
function toggle(n) { if (n.children.length) { n.collapsed = !n.collapsed; renderDebugger(true); } }
$("t-wrap").addEventListener("keydown", (e) => {
  const g = currentGroup();
  if (!g) return;
  let f = D.focus || g.root;
  const sib = (d) => { const s = f.parent?.children; return s ? s[s.indexOf(f) + d] : null; };
  const nx = { ArrowUp: f.parent, ArrowDown: f.collapsed ? null : f.children[0], ArrowLeft: sib(-1), ArrowRight: sib(1) }[e.key];
  if (e.key === "Enter") jumpTo(f);
  else if (e.key === " ") toggle(f);
  else if (nx !== undefined) { if (nx) { D.focus = nx; renderTree(false); treeNodeEls.get(nx)?.scrollIntoView({ block: "nearest", inline: "nearest" }); } }
  else return;
  e.preventDefault();
});

// ---- log (virtualised)
function logKey() { return `${$("l-type").value}|${$("l-var").value}`; }
function updateFilter() {
  const key = logKey();
  if (key !== D.fkey) { D.fkey = key; D.fidx = []; D.fdone = 0; }
  const t = $("l-type").value;
  const v = $("l-var").value === "" ? null : +$("l-var").value;
  for (; D.fdone < D.events.length; D.fdone++) {
    const ev = D.events[D.fdone];
    if ((!t || ev.type === t) && (v == null || evVar(ev) === v)) D.fidx.push(D.fdone);
  }
}
function lowerBound(a, x) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }
function scrollLogTo(i) {
  updateFilter();
  const view = $("l-view");
  const pos = lowerBound(D.fidx, i) * ROW;
  if (pos < view.scrollTop || pos > view.scrollTop + view.clientHeight - ROW) view.scrollTop = Math.max(0, pos - view.clientHeight / 2);
}
function renderLog() {
  updateFilter();
  const view = $("l-view");
  const total = D.fidx.length;
  $("l-space").style.height = total * ROW + "px";
  $("l-count").textContent = `${total} shown`;
  if ($("l-tail").checked && D.follow) view.scrollTop = view.scrollHeight;
  const first = Math.max(0, Math.floor(view.scrollTop / ROW) - 5);
  const cnt = Math.ceil(view.clientHeight / ROW) + 10;
  const rows = $("l-rows");
  rows.style.top = first * ROW + "px";
  clear(rows);
  for (let k = first; k < Math.min(total, first + cnt); k++) {
    const i = D.fidx[k];
    const ev = D.events[i];
    rows.append(el("div", { class: `lrow mono ${rowClass(ev)}${i === D.sel ? " cur" : ""}`, "data-i": i },
      `${String(ev.step).padStart(7)}  ${ev.type.padEnd(20)} ${describe(ev)}`));
  }
}
$("l-view").addEventListener("scroll", renderLog);
$("l-rows").addEventListener("click", (e) => { const r = e.target.closest(".lrow"); if (r) select(+r.dataset.i, false); });
$("l-view").addEventListener("keydown", (e) => {
  const d = { ArrowDown: 1, ArrowUp: -1, PageDown: 20, PageUp: -20 }[e.key];
  if (!d) return;
  updateFilter();
  const p = Math.min(Math.max(lowerBound(D.fidx, D.sel) + d, 0), D.fidx.length - 1);
  if (D.fidx[p] != null) { select(D.fidx[p]); e.preventDefault(); }
});
for (const id of ["l-type", "l-var"]) $(id).addEventListener("change", () => scheduleRender(false));
$("l-var").addEventListener("input", () => scheduleRender(false));

// ---------------------------------------------------------------- boot
updateGutter();
setSource(fmtModel(TEMPLATES["n-queens (n)"](6)));
tplSel.value = "n-queens (n)";
loadKinds();
connect(null);
