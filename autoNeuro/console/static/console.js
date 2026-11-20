/* AutoNeuro console, v3. Talks to server.py; keeps a draft run config in memory and in localStorage.
   A task's colour comes from its position on the first axis of the space (motor orange, rest grey, visual blue). */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "style" && typeof v === "object") Object.assign(n.style, v);
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids) if (c !== null && c !== undefined && c !== false) n.append(c);
  return n;
};
const svgEl = (tag, attrs = {}, ...kids) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  for (const c of kids) n.append(c);
  return n;
};
const text = (x, y, s, attrs = {}) => { const t = svgEl("text", { x, y, ...attrs }); t.textContent = s; return t; };
const fmt = (x, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : "—");
const signed = (x, d = 2) => { if (!Number.isFinite(x)) return "—"; const s = x.toFixed(d); return /^-?0(\.0+)?$/.test(s) ? s.replace("-", "") : (x > 0 ? "+" : "") + s; };
const GLYPHS = ["circle", "square", "triangle", "diamond", "plus", "ring"];
const MAX_GLYPHS = 6;      // up to this many tasks their names are drawn on the charts; above it, names on hover. Identity is colour from position, at any count

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// state
const S = {
  state: null, space: null, spaceDirty: false, selected: null, axisMin: -1, axisMax: 1,
  draft: null, page: "design", live: true, results: null, taskFilter: "", taskSort: "x", logOpen: false,
  draftDirty: false,   // the run draft differs from the last saved/loaded config
};

function defaultDraft(st) {
  const d = st.defaults;
  return {
    space: S.space ? S.space.path : "../spaces/default_1d.yaml",
    agent: { name: "gp", params: { acquisition: "ei" } },
    metric: { name: "two_regions_glm_diff", params: {} },
    run: { total_task_blocks: d.blocks || 20, burn_in: [] },
    modality: { name: "fmri", acquisition_source: "simulated", tr_in_seconds: d.tr || 1, n_dummy_seconds: d.dummy_s || 4,
                offline_data_dir: d.offline_data_dir || "Data/testData", port_number: d.port || 18000 },
    presentation: { screen_number: d.screen || 0, keypress_code: 54 },
    _name: "my_run.yaml",
  };
}
function loadDraft(st) {
  try { const j = JSON.parse(localStorage.getItem("an-draft") || "null"); if (j && j.agent) { j.metric.params = j.metric.params || {}; j.agent.params = j.agent.params || {}; return j; } } catch (e) {}
  return defaultDraft(st);
}
function saveDraft() { try { localStorage.setItem("an-draft", JSON.stringify(S.draft)); } catch (e) {} S.draftDirty = true; }
function renderDirty() { const el = $("#run-dirty"); if (el) el.textContent = S.draftDirty ? "· unsaved" : ""; }

// boot
async function boot() {
  S.state = await api("/api/state");
  const names = S.state.spaces;
  const want = (S.state.defaults.space_file || "").split("/").pop();
  const first = names.includes(want) ? want : names[0];
  if (first) await loadSpace(first);
  S.draft = loadDraft(S.state);
  const want2 = spaceNameOfPath(S.draft.space);
  if (S.state.spaces.includes(want2) && (!S.space || S.space.name !== want2)) await loadSpace(want2);   // the space the remembered draft runs on
  else if (S.space && !S.state.spaces.includes(want2)) S.draft.space = S.space.path;
  if (!S.draft.run.burn_in.length && S.space) S.draft.run.burn_in = S.space.tasks.map(t => t.task);
  renderAll();
  for (const b of $$(".modes button")) b.addEventListener("click", () => showPage(b.dataset.page));
  try { const p = localStorage.getItem("an-page"); if (p) showPage(p === "replay" ? "mon" : (p === "tasks" || p === "agent") ? "design" : p); } catch (e) {}
  setInterval(tickClock, 1000); tickClock();
  setInterval(pollRun, 2000);
  setInterval(() => { if (S.page === "mon" && S.live) pollResults(); }, 2000);
}
// "../spaces/x.yaml" -> "x.yaml"
function spaceNameOfPath(p) {
  const m = String(p || "").match(/tasks\/([^/]+)\/spaces\/([^/]+\.yaml)$/);
  return m ? `${m[1]}/${m[2]}` : String(p || "").split("/").pop();
}
function showPage(id) {
  S.page = id;
  for (const p of $$(".page")) p.classList.toggle("on", p.id === "p-" + id);
  for (const b of $$(".modes button")) { if (b.dataset.page === id) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current"); }
  try { localStorage.setItem("an-page", id); } catch (e) {}
  if (id === "mon") pollResults();
  if (id === "run") pollRun();
}
function tickClock() { $("#st-clock").textContent = new Date().toTimeString().slice(0, 8); }
function renderAll() { renderStatus(); renderTasks(); renderSpace(); renderAgentPage(); renderRunPage(); renderResultsSelect(); }

// colour from position
function colAt(x, lo = S.axisMin, hi = S.axisMax) {
  if (!Number.isFinite(x)) return "var(--line-2)";
  const mid = (lo + hi) / 2, half = (hi - lo) / 2 || 1;
  const u = Math.max(-1, Math.min(1, (x - mid) / half));
  return u < 0 ? `color-mix(in srgb, var(--motor) ${Math.round(-u * 100)}%, var(--rest))` : `color-mix(in srgb, var(--visual) ${Math.round(u * 100)}%, var(--rest))`;
}
const placed = id => S.space && S.space.tasks.find(t => t.task === id);
const taskIndex = id => (S.space ? S.space.tasks.findIndex(t => t.task === id) : -1);
function colOf(id, space = S.space) {
  const t = space && space.tasks.find(t => t.task === id);
  if (!t) return "var(--line-2)";
  const xs = space.tasks.map(t => t.at[0]), lo = Math.min(...xs), hi = Math.max(...xs);
  return lo === hi ? "var(--rest)" : colAt(t.at[0], lo, hi);      // low end of axis 1 orange, middle grey, high end blue
}
const useGlyphs = () => false;   // one rule for any number of tasks: colour from position, no shapes

// a glyph (SVG) for task i: used only for small spaces
function glyphMark(g, kind, x, y, s, fill) {
  if (kind === "circle") g.append(svgEl("circle", { cx: x, cy: y, r: s, fill }));
  else if (kind === "square") g.append(svgEl("rect", { x: x - s, y: y - s, width: 2 * s, height: 2 * s, fill }));
  else if (kind === "triangle") g.append(svgEl("polygon", { points: `${x},${y - s * 1.1} ${x + s * 1.1},${y + s * 0.9} ${x - s * 1.1},${y + s * 0.9}`, fill }));
  else if (kind === "diamond") g.append(svgEl("rect", { x: x - s * 0.8, y: y - s * 0.8, width: 1.6 * s, height: 1.6 * s, fill, transform: `rotate(45 ${x} ${y})` }));
  else if (kind === "plus") { const a = s * 1.15, b = s * 0.42; g.append(svgEl("polygon", { points: `${x - b},${y - a} ${x + b},${y - a} ${x + b},${y - b} ${x + a},${y - b} ${x + a},${y + b} ${x + b},${y + b} ${x + b},${y + a} ${x - b},${y + a} ${x - b},${y + b} ${x - a},${y + b} ${x - a},${y - b} ${x - b},${y - b}`, fill })); }
  else g.append(svgEl("circle", { cx: x, cy: y, r: s * 0.8, fill: "none", stroke: fill, "stroke-width": Math.max(1.5, s * 0.45) }));     // ring
}
function markFor(g, id, x, y, s, space = S.space) {
  const fill = colOf(id, space);
  const i = space ? space.tasks.findIndex(t => t.task === id) : -1;
  if (useGlyphs(space) && i >= 0) glyphMark(g, GLYPHS[i % GLYPHS.length], x, y, s, fill);
  else g.append(svgEl("circle", { cx: x, cy: y, r: s, fill }));
}
function glyphIcon(id, space = S.space) {
  const s = svgEl("svg", { width: 12, height: 12, viewBox: "0 0 12 12", style: "vertical-align:-1px;margin-right:5px" });
  markFor(s, id, 6, 6, 4.2, space); return s;
}
function swatch(id) { const i = el("i", { class: "sw-c" }); i.style.setProperty("--tc", colOf(id)); return i; }

// generic controls
// a slider with a number box; onchange(v) with a finite number, or null when cleared
function sliderNum({ value, min, max, step = 1, unit = "", id, onchange, allowNull = false, placeholder = "—" }) {
  const wrap = el("div", { class: "ctl sn" });
  const sl = el("div", { class: "slider" });
  const range = el("input", { type: "range", min, max, step, id: id ? id + "-r" : null, "aria-label": id || "slider" });
  const fill = el("div", { class: "fill" }), thumb = el("div", { class: "thumb" });
  sl.append(el("div", { class: "track" }), fill, thumb, range,
    el("span", { class: "tick", style: { left: "0%" }, text: String(min) }), el("span", { class: "tick", style: { left: "100%" }, text: String(max) }));
  const box = el("span", { class: "num" }); const inp = el("input", { value: value === null || value === undefined ? "" : String(value), id, placeholder, "aria-label": id || "value" });
  box.append(inp); if (unit) box.append(el("span", { text: unit }));
  const paint = v => { const pct = Number.isFinite(v) ? Math.max(0, Math.min(100, (v - min) / (max - min) * 100)) : 0; fill.style.width = pct + "%"; thumb.style.left = pct + "%"; range.value = Number.isFinite(v) ? v : min; };
  paint(value === null || value === undefined ? NaN : +value);
  range.addEventListener("input", () => { const v = +range.value; inp.value = String(v); paint(v); });
  range.addEventListener("change", () => onchange(+range.value));
  inp.addEventListener("change", () => { const t = inp.value.trim(); if (t === "" && allowNull) { paint(NaN); onchange(null); return; } const v = +t; if (Number.isFinite(v)) { paint(v); onchange(v); } else inp.value = value ?? ""; });
  wrap.append(sl, box);
  return wrap;
}
function numBox({ value, unit = "", width, onchange, placeholder = "—", left = false }) {
  const box = el("span", { class: "num" }); const inp = el("input", { class: left ? "l" : "", value: value === null || value === undefined ? "" : String(value), placeholder });
  if (width) inp.style.width = width;
  inp.addEventListener("change", () => { const t = inp.value.trim(); onchange(t === "" ? null : (isNaN(+t) ? t : +t)); });
  box.append(inp); if (unit) box.append(el("span", { text: unit }));
  return box;
}
// segmented control; items: [{v, label, group}] where group is a non-selectable header
function seg(items, cur, onpick) {
  const s = el("span", { class: "seg", role: "radiogroup" });
  for (const it of items) {
    if (it.group) { s.append(el("span", { class: "grp", text: it.group })); continue; }
    s.append(el("span", { class: String(cur) === String(it.v) ? "on" : "", text: it.label ?? String(it.v), role: "radio", tabindex: 0, "aria-checked": String(cur) === String(it.v) ? "true" : "false",
      onclick: () => onpick(it.v), onkeydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onpick(it.v); } } }));
  }
  return s;
}
function sw(on, onchange, label) { return el("button", { class: "sw" + (on ? " on" : ""), role: "switch", "aria-checked": on ? "true" : "false", "aria-label": label || "toggle", onclick: () => onchange(!on) }); }
function selectBox(options, cur, onchange, width) {
  const s = el("select", { class: "v" }); if (width) s.style.width = width;
  for (const o of options) s.append(el("option", { value: o.v, text: o.label ?? o.v, selected: String(o.v) === String(cur) }));
  s.addEventListener("change", e => onchange(e.target.value)); return s;
}
function pRow(label, name, ctl, hint) {
  const k = el("div", { class: "k" }, label); if (name) k.append(el("small", { text: name }));
  const row = el("div", { class: "p" }, k, ctl);
  if (hint) row.append(el("div", { class: "hint" + (hint.bad ? " bad" : ""), text: hint.text ?? hint }));
  return row;
}

// status strip
function renderStatus() {
  const d = S.draft;
  $("#st-src").textContent = d.modality.acquisition_source;
  $("#st-tr").textContent = fmt(+d.modality.tr_in_seconds, 3);
  $("#st-space").textContent = S.space ? S.space.name.replace(/\.yaml$/, "") : "—";
  $("#st-agent").textContent = d.agent.name + (d.agent.params.acquisition ? " · " + d.agent.params.acquisition : d.agent.params.policy ? " · " + d.agent.params.policy : "");
  $("#st-metric").textContent = d.metric.name;
  $("#st-gad").textContent = d.modality.acquisition_source === "online" ? "port " + d.modality.port_number : "—";
  $("#led-gad").className = "led " + (d.modality.acquisition_source === "online" ? "" : "off");
}

// tasks page
function renderTasks() {
  $("#tasks-count").textContent = `${S.state.tasks.length}` + (S.space ? ` · ${S.space.tasks.length} placed` : "");
  const box = $("#task-list"); box.innerHTML = "";
  const nd = S.space ? S.space.dimensions.length : 1;
  const f = S.taskFilter.toLowerCase();
  let tasks = S.state.tasks.filter(t => !f || t.id.toLowerCase().includes(f) || (t.type || "").toLowerCase().includes(f));
  if (S.taskSort === "x") tasks = [...tasks].sort((a, b) => { const pa = placed(a.id), pb = placed(b.id); if (!pa && !pb) return a.id.localeCompare(b.id); if (!pa) return 1; if (!pb) return -1; return pb.at[0] - pa.at[0]; });
  else tasks = [...tasks].sort((a, b) => a.id.localeCompare(b.id));
  for (const t of tasks) {
    const p = placed(t.id);
    const row = el("div", { class: "trow" + (S.selected === t.id ? " on" : "") + (p ? "" : " un"), onclick: () => select(t.id) });
    const sw = el("i"); sw.style.setProperty("--tc", p ? colOf(t.id) : "var(--line-2)");
    const n = el("span", { class: "n" });
    if (p) for (let k = 0; k < nd; k++) n.append(el("input", { value: fmt(p.at[k]), "aria-label": `${t.id} axis ${k + 1}`, onclick: e => e.stopPropagation(),
      onchange: e => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) { p.at[k] = v; markDirty(); renderSpace(); renderTasks(); } else e.target.value = fmt(p.at[k]); } }));
    else n.append(el("button", { class: "btn", text: "place", onclick: e => { e.stopPropagation(); place(t.id); } }));
    row.append(sw, el("span", {}, el("div", { class: "id", text: t.id }), el("div", { class: "sub", text: `${t.type} · ${t.n_stimuli} × ${t.duration} s` + (t.response_kind === "targets" ? ` · ${t.n_targets} target${t.n_targets === 1 ? "" : "s"}` : t.response_kind === "rate" ? ` · tapping${t.expected_rate ? " " + t.expected_rate + " Hz" : ""}` : "") })), n);
    box.append(row);
  }
  if (!tasks.length) box.append(el("div", { class: "dim", style: { padding: "14px 16px" }, text: "no task matches" }));
  renderDetail();
}
function select(id) { S.selected = id; renderTasks(); renderSpace(); }
function place(id) {
  if (!S.space) return;
  const nd = S.space.dimensions.length;
  S.space.tasks.push({ task: id, at: Array(nd).fill((S.axisMin + S.axisMax) / 2) });
  S.selected = id; markDirty(); renderTasks(); renderSpace();
}
function unplace(id) { S.space.tasks = S.space.tasks.filter(t => t.task !== id); markDirty(); renderTasks(); renderSpace(); }
function markDirty() { S.spaceDirty = true; $("#space-dirty").textContent = "· unsaved"; }
function renderDetail() {
  const box = $("#task-detail"); box.innerHTML = "";
  const t = S.state.tasks.find(x => x.id === S.selected);
  const kv = (k, v, cls = "v") => el("div", {}, el("div", { class: "k", text: k }), el("div", { class: cls, text: v }));
  if (!t) { box.append(kv("id", "—"), kv("stimulus", "—"), kv("dur / isi / instr", "—"), kv("instructions", "—")); return; }
  const p = placed(t.id);
  box.append(kv("id", t.id), kv("stimulus", `${t.stimulus} · ${t.duration} s` + (t.n_stimuli > 1 ? ` ×${t.n_stimuli}` : "")), kv("dur / isi / instr", `${t.duration} / ${t.isi} / ${t.instructions_duration} s`));
  const last = el("div", {}, el("div", { class: "k", text: "instructions" }));
  const v = el("div", { class: "v s", text: t.instructions || "—" });
  v.append(el("button", { class: "btn", text: p ? "unplace" : "place", onclick: () => p ? unplace(t.id) : place(t.id) }));
  last.append(v); box.append(last);
}

// space editor
async function loadSpace(name) {
  S.space = await api(`/api/space?name=${encodeURIComponent(name)}`);
  S.spaceDirty = false; $("#space-dirty").textContent = "";
  const xs = S.space.tasks.map(t => t.at[0]);
  if (xs.length) { S.axisMin = Math.min(-1, ...xs); S.axisMax = Math.max(1, ...xs); }
  $("#ax-min").value = fmt(S.axisMin, 1); $("#ax-max").value = fmt(S.axisMax, 1);
  $("#space-name").value = name.split("/").pop();
}
function renderSpace() {
  const sel = $("#space-select"); sel.innerHTML = "";
  for (const n of S.state.spaces) sel.append(el("option", { value: n, text: n, selected: S.space && S.space.name === n }));
  if (!S.space) return;
  const nd = S.space.dimensions.length;
  for (const s of $$("#axes-seg span")) s.classList.toggle("on", +s.dataset.n === nd);
  const an = $("#axis-names"); an.innerHTML = "";
  S.space.dimensions.forEach((d, k) => {
    an.append(el("span", { class: "k", text: `axis ${k + 1}` }));
    an.append(el("input", { class: "v", value: d, onchange: e => { S.space.dimensions[k] = e.target.value.trim() || d; markDirty(); renderTasks(); renderSpace(); } }));
  });
  drawScope(); renderTray();
}
function renderTray() {
  const tray = $("#tray"); tray.innerHTML = "";
  const un = S.state.tasks.filter(t => !placed(t.id));
  tray.append(el("span", { text: "unplaced" }));
  if (!un.length) tray.append(el("span", { class: "dim", text: "none" }));
  for (const t of un) { tray.append(el("b", { text: t.id })); tray.append(el("button", { class: "btn", text: "place", onclick: () => place(t.id) })); }
}
function drawScope() {
  const box = $("#scope"); box.innerHTML = "";
  const nd = S.space.dimensions.length;
  const W = 640, pad = 36, planeH = 300, stripH = 110;
  const H = nd === 1 ? 150 : nd === 2 ? planeH + 30 : planeH + 30 + stripH;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${S.space.tasks.length} tasks on ${nd} ${nd === 1 ? "axis" : "axes"}` });
  const mn = S.axisMin, mx = S.axisMax;
  const toX = v => pad + (v - mn) / (mx - mn) * (W - 2 * pad);
  const fromX = x => mn + (x - pad) / (W - 2 * pad) * (mx - mn);
  const clamp = v => Math.min(mx, Math.max(mn, Math.round(v * 1000) / 1000));
  const y1 = nd === 1 ? 90 : planeH - pad;
  const toY = v => (planeH - pad) - (v - mn) / (mx - mn) * (planeH - 2 * pad);
  const fromY = y => mn + ((planeH - pad) - y) / (planeH - 2 * pad) * (mx - mn);
  const axisLine = (y, label) => {
    svg.append(svgEl("line", { x1: pad, x2: W - pad, y1: y, y2: y, stroke: "var(--line-2)" }));
    for (let i = 0; i <= 4; i++) { const v = mn + (mx - mn) * i / 4, x = toX(v); svg.append(svgEl("line", { x1: x, x2: x, y1: y - 4, y2: y + 5, stroke: "var(--line-2)" })); svg.append(text(x, y + 18, fmt(v, 2), { "text-anchor": "middle" })); }
    svg.append(text(W - pad, y + 32, label, { "text-anchor": "end", class: "lab" }));
  };
  axisLine(y1, S.space.dimensions[0]);
  if (nd >= 2) {
    svg.append(svgEl("line", { x1: pad, x2: pad, y1: pad, y2: planeH - pad, stroke: "var(--line-2)" }));
    for (let i = 0; i <= 4; i++) { const v = mn + (mx - mn) * i / 4, y = toY(v); svg.append(svgEl("line", { x1: pad - 5, x2: pad + 4, y1: y, y2: y, stroke: "var(--line-2)" })); svg.append(text(pad - 8, y + 3.5, fmt(v, 1), { "text-anchor": "end" })); }
    svg.append(text(pad + 6, pad - 10, S.space.dimensions[1], { class: "lab" }));
  }
  const y3 = planeH + 30 + 50;
  if (nd === 3) axisLine(y3, S.space.dimensions[2]);
  const many = S.space.tasks.length > MAX_GLYPHS;
  const rowsFor = k => {
    const order = [...S.space.tasks].sort((a, b) => (a.at[k] ?? 0) - (b.at[k] ?? 0));
    const rows = new Map(); let prevX = -1e9, row = -1, head = null, dup = 0;
    for (const t of order) {
      const x = toX(t.at[k] ?? 0);
      if (head && Math.abs(x - prevX) < 1e-6) { rows.set(t.task, null); dup++; rows.set(head, { row: rows.get(head).row, more: dup }); continue; }
      row = (x - prevX < 160) ? (row + 1) % 3 : 0; rows.set(t.task, { row, more: 0 }); prevX = x; head = t.task; dup = 0;
    }
    return rows;
  };
  const rowOf = rowsFor(0), rowOf3 = nd === 3 ? rowsFor(2) : null;
  const selT = S.space.tasks.find(t => t.task === S.selected);
  if (selT) {
    const x = toX(selT.at[0]);
    svg.append(svgEl("line", { x1: x, x2: x, y1: nd === 1 ? 18 : pad, y2: nd === 1 ? y1 : planeH - pad, stroke: "var(--sig)", "stroke-dasharray": nd === 1 ? "" : "2 2" }));
    svg.append(text(x + 5, nd === 1 ? 16 : pad + 12, selT.task + " · " + selT.at.map(v => fmt(v)).join(", "), { style: "fill:var(--sig)" }));
  }
  const drawMarker = (t, x, y, lab, onMove) => {
    const isSel = t.task === S.selected;
    const g = svgEl("g", { class: "pt", transform: `translate(${x},${y})` });
    g.append(svgEl("title", {}, t.task));
    const fill = colOf(t.task);
    const i = taskIndex(t.task);
    g.append(svgEl("circle", { r: isSel ? 7 : many ? 5 : 6.5, fill }));
    if (isSel) g.append(svgEl("circle", { r: 10.5, fill: "none", stroke: "var(--sig)", "stroke-width": 1.5 }));
    if (lab && !many) {
      const labelY = -14 - 16 * lab.row;
      const lb = svgEl("text", { class: "lb" + (isSel ? " sel" : ""), x: 0, y: labelY, "text-anchor": x > W - 90 ? "end" : x < 90 ? "start" : "middle" });
      lb.textContent = t.task + (lab.more ? ` +${lab.more}` : ""); g.append(lb);
    }
    g.append(svgEl("rect", { x: -14, y: -24, width: 28, height: 36, fill: "transparent" }));
    g.addEventListener("pointerdown", ev => {
      ev.preventDefault();
      if (S.selected !== t.task) select(t.task);
      const move = e => {
        const live = $("#scope svg"); if (!live) return;
        const r = live.getBoundingClientRect();
        onMove((e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height);
        markDirty(); drawScope(); renderTasks();
      };
      const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
      window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
    });
    svg.append(g);
  };
  S.space.tasks.forEach(t => {
    const x = toX(t.at[0]), y = nd === 1 ? y1 : toY(t.at[1] ?? 0);
    drawMarker(t, x, y, rowOf.get(t.task), (nx, ny) => { t.at[0] = clamp(fromX(nx)); if (nd >= 2) t.at[1] = clamp(fromY(ny)); });
    if (nd === 3) drawMarker(t, toX(t.at[2] ?? 0), y3, rowOf3.get(t.task), (nx) => { t.at[2] = clamp(fromX(nx)); });
  });
  if (many) svg.append(text(pad, H - 6, `${S.space.tasks.length} tasks · hover for the id · click to select`, { class: "lab" }));
  box.append(svg);
}
function setAxes(n) {
  const cur = S.space.dimensions.length; if (n === cur) return;
  const names = S.space.dimensions.slice(0, n); while (names.length < n) names.push(`axis_${names.length + 1}`);
  S.space.dimensions = names;
  for (const t of S.space.tasks) { t.at = t.at.slice(0, n); while (t.at.length < n) t.at.push(0); }
  markDirty(); renderTasks(); renderSpace();
}
function distribute() {
  const ts = S.space.tasks; if (!ts.length) return;
  ts.forEach((t, i) => { t.at[0] = ts.length === 1 ? (S.axisMin + S.axisMax) / 2 : S.axisMin + (S.axisMax - S.axisMin) * i / (ts.length - 1); });
  markDirty(); renderTasks(); renderSpace();
}
async function saveSpace() {
  const name = $("#space-name").value.trim(); $("#space-err").textContent = "";
  try {
    await api("/api/space", { name, dimensions: S.space.dimensions, tasks: S.space.tasks });
    S.state.spaces = (await api("/api/state")).spaces;
    S.space.name = name; S.space.path = `../spaces/${name}`; S.spaceDirty = false; $("#space-dirty").textContent = "";
    S.draft.space = `../spaces/${name}`; saveDraft();
    renderSpace(); renderStatus(); renderRunPage(); logLine(`saved spaces/${name}`);
  } catch (e) { $("#space-err").textContent = e.message; }
}

// agent page
const LABELS = { acquisition: "acquisition", kappa0: "exploration weight", kappa_heuristic: "weight schedule", xi: "improvement margin", noise: "observation noise",
  window: "last N blocks only", forget: "forgetting", time_scale: "drift time scale", len_scale_bounds: "length-scale bounds",
  policy: "policy", c: "exploration constant", prior_sd: "prior SD", noise_sd: "noise SD", min_visits: "minimum visits", sequence: "sequence",
  scale: "statistic", prewhiten: "noise model", lag_volumes: "skip first volumes", n_eigen: "eigenvalues kept", region: "region", regions: "regions", weights: "weights", parts: "parts" };
const label = k => LABELS[k] || k;
const GLM_METRICS = ["two_regions_glm_diff", "region_contrast"];
// slider ranges for numeric parameters; anything not listed gets a number box only
const RANGES = { fill: [-1, 1, 0.05], kappa0: [0, 200, 1], xi: [0, 0.1, 0.001], window: [1, 50, 1], forget: [0, 0.5, 0.01], time_scale: [1, 100, 1],
  c: [0, 5, 0.05], prior_sd: [0.1, 20, 0.1], noise_sd: [0.05, 5, 0.05], min_visits: [1, 5, 1], lag_volumes: [0, 10, 1], n_eigen: [1, 10, 1] };
const OPTIONAL = { window: "all blocks", time_scale: "assume nothing changes", noise_sd: "estimated from the data", n_eigen: "all eigenvalues" };   // null = off, with its meaning
const HINTS = {
  "measure:accuracy": "(hits + correct rejections) / stimuli", "measure:hit_rate": "hits / targets",
  "measure:d_prime": "z(hit rate) − z(false-alarm rate), log-linear corrected", "measure:speed": "minus the mean reaction time of hits, so faster is higher",
  "measure:rate": "presses per second, for tapping tasks", "measure:rate_match": "minus the distance from the task's expected tapping rate, so closer is higher",
  fill: "value for a block this measure cannot score: rest, a checkerboard, or a task of the other kind",
  acquisition: "ucb: μ + κ·σ · ei: expected improvement over the best block · variance: argmax σ · ivr: argmax Σᵢ cov(i,j)² / (σⱼ² + noise)",
  "noise:fitted": "one white-noise level fitted to the data", "noise:given": "each block's own SE from the metric (scale: beta)",
  "len_scale_bounds:fixed": "the default bounds", "len_scale_bounds:auto": "from the spacing of the tasks",
  "kappa_heuristic:inv_log_decay": "κ falls as blocks accrue", "kappa_heuristic:constant": "κ stays put",
  forget: "noise × (1 + forget)^age · 0 = off", time_scale: "when on, the block index enters as a second GP input with this length scale",
  "policy:ucb1": "mean + c·√(2 ln n / nᵢ)", "policy:thompson": "one draw from each arm's normal posterior; highest draw wins",
  min_visits: "every arm is shown this many times before the policy may abandon it; 1 = the classic rule",
  "scale:z": "z = beta / SE; unit noise every block", "scale:beta": "beta with its standard error, which noise: given consumes",
  "prewhiten:none": "ordinary least squares", "prewhiten:ar1": "Cochrane-Orcutt AR(1) whitening before the fit",
  lag_volumes: "volumes to skip at the start of the block (haemodynamic rise)",
};
function renderAgentPage() {
  const A = S.state.agents, M = S.state.metrics, d = S.draft;
  const al = $("#agent-list"); al.innerHTML = "";
  for (const [n, a] of Object.entries(A)) al.append(el("div", { class: "row" + (d.agent.name === n ? " on" : ""), onclick: () => { if (d.agent.name !== n) { d.agent = { name: n, params: {} }; saveDraft(); } renderAgentPage(); renderStatus(); renderRunPage(); } },
    el("span", { class: "id", text: n }), el("span", { class: "s", text: a.summary })));
  const ml = $("#metric-list"); ml.innerHTML = "";
  const nStandalone = Object.values(M).filter(m => m.standalone).length;
  const nreg = maskRegions();
  for (const [n, m] of Object.entries(M)) {
    const req = m.requires_regions || { min: 1, max: null };
    const need = (req.max === req.min ? `${req.min}` : req.max ? `${req.min}–${req.max}` : `≥${req.min}`) + ` region${req.min === 1 && !req.max ? "" : "s"}` + (m.accepts_voxels ? " or voxel-wise" : "");
    const fit = metricFits(n, maskOf(d)), unmet = !fit.ok;
    const off = !m.standalone && nStandalone < 2;
    const row = el("div", { class: "row" + (d.metric.name === n ? " on" : "") + (off ? " off" : ""), onclick: () => { if (off) return; d.metric = { name: n, params: {} }; saveDraft(); renderAgentPage(); renderStatus(); renderRunPage(); } },
      el("span", { class: "id", text: n }), el("span", { class: "s", text: m.summary }));
    row.append(el("span", { class: "req" + (unmet ? " bad" : ""), text: off ? `needs ≥2 metrics configured · ${nStandalone} exist` : `mask: ${need}` + (unmet ? ` · ${fit.short}` : "") }));
    ml.append(row);
  }
  if (M[d.metric.name] && !M[d.metric.name].standalone && nStandalone < 2) { d.metric = { name: Object.keys(M).find(k => M[k].standalone), params: {} }; saveDraft(); renderStatus(); renderRunPage(); }
  // --- agent parameters
  $("#agent-title").textContent = d.agent.name; $("#agent-desc").textContent = A[d.agent.name] ? A[d.agent.name].summary : "";
  const box = $("#agent-params"); box.innerHTML = "";
  const spec = A[d.agent.name] ? A[d.agent.name].params : [];
  if (!spec.length) box.append(pRow("parameters", null, el("div", { class: "ctl dim", text: "none" })));
  const rerender = () => { saveDraft(); renderAgentPage(); renderStatus(); renderRunPage(); };
  for (const p of spec) {
    const cur = d.agent.params[p.name] ?? p.default;
    if (p.name === "acquisition") {
      box.append(pRow(label(p.name), p.name, el("div", { class: "ctl" }, seg([{ group: "maximise" }, { v: "ucb" }, { v: "ei" }, { group: "map" }, { v: "variance" }, { v: "ivr" }], cur, v => { d.agent.params.acquisition = v; rerender(); })), HINTS.acquisition));
      continue;
    }
    if (p.choices) {
      box.append(pRow(label(p.name), p.name, el("div", { class: "ctl" }, seg(p.choices.map(v => ({ v })), cur, v => { d.agent.params[p.name] = v; rerender(); })), HINTS[p.name + ":" + cur] || HINTS[p.name] || ""));
      continue;
    }
    if (p.name === "sequence") { box.append(pRow(label(p.name), p.name, el("div", { class: "ctl dim", text: "the burn-in list, then the space order" }))); continue; }
    box.append(numericRow(p.name, cur, v => { d.agent.params[p.name] = v; saveDraft(); renderRunPage(); }, p.default));
  }
  // --- metric parameters
  $("#metric-title").textContent = d.metric.name; $("#metric-desc").textContent = M[d.metric.name] ? M[d.metric.name].summary : "";
  const mb = $("#metric-params"); mb.innerHTML = "";
  d.metric.params = d.metric.params || {};
  const mspec = M[d.metric.name] ? M[d.metric.name].params || [] : [];
  const names = regionNames();
  // mask: a select over Data/mask plus none
  const maskSel = selectBox(S.state.masks.map(m => ({ v: m.file, label: maskLabel(m) })), maskOf(d), v => { d.modality.mask = v; saveDraft(); renderAgentPage(); renderRunPage(); }, "340px");
  const mi = maskInfo(), fit = metricFits(d.metric.name, maskOf(d));
  const maskCtl = el("div", { class: "ctl" }, maskSel);
  if (mi && mi.file === "none") {
    const vs = +(d.modality.voxel_size_mm ?? S.state.defaults.voxel_size_mm ?? 4);
    const sn = sliderNum({ value: vs, min: 2, max: 6, step: 2, unit: "mm", id: "voxel-size", onchange: v => { d.modality.voxel_size_mm = Math.max(2, Math.round(v / 2) * 2); saveDraft(); renderAgentPage(); } });
    sn.querySelector(".slider").style.flex = "0 1 140px"; maskCtl.append(sn);
  }
  maskCtl.append(el("span", { class: "dim small", text: maskSize(mi, d) }));
  const maskHint = !fit.ok ? { text: fit.text, bad: true }
    : mi && mi.kind === "voxels" ? (mi.file === "none" ? "Every brain voxel, block-averaged to this size. Entropy uses the DySCo method (eigenvalues of the small window × window matrix), so tens of thousands of voxels cost little." : "Every voxel inside the mask, at the native resolution.")
    : names ? `regions ${names.map((n, i) => `${i} = ${n}`).join(", ")}` : "no region names (no .tsv next to the mask); regions by index, 0 = label 1";
  mb.append(pRow("mask", "modality.mask", maskCtl, maskHint));
  if (d.metric.name === "two_regions_glm_diff" && fit.ok) {
    const a = names ? names[0] : "region 0", b = names ? names[1] : "region 1";
    const chips = el("div", { class: "chips" }, el("span", { class: "chip" }, el("span", { class: "lb", text: "a" }), a), el("span", { class: "chip" }, el("span", { class: "lb", text: "b" }), b),
      el("span", { class: "chip", title: "swap a and b (becomes region_contrast with weights b: +1, a: −1)", onclick: () => { d.metric = { name: "region_contrast", params: { weights: { [names ? names[1] : 1]: 1, [names ? names[0] : 0]: -1 }, scale: d.metric.params.scale || "z", prewhiten: d.metric.params.prewhiten || "none" } }; rerender(); } }, el("span", { class: "lb", text: "⇄" })));
    mb.append(pRow("regions", "a − b", el("div", { class: "ctl" }, chips), `value = z(${a}) − z(${b}) per block, from a GLM over the run so far`));
  }
  if (GLM_METRICS.includes(d.metric.name)) {
    const cur = d.run.block_regressor || "standardised";
    mb.append(pRow("block model", "run.block_regressor", el("div", { class: "ctl" }, seg([{ v: "level", label: "block level" }, { v: "standardised", label: "within-block shape" }], cur,
      v => { if (v === "standardised") delete d.run.block_regressor; else d.run.block_regressor = v; rerender(); })),
      cur === "level" ? "Each block is modelled as a sustained response, so the value measures how strongly the region responded during the block. Recommended."
                      : "Each block's predicted response is rescaled to average zero, so the value tracks change within the block rather than the response itself. Reproduces the February 2026 runs exactly."));
  }
  for (const p of mspec) {
    if (p.name === "parts") {
      const txt = (d.metric.params.parts || []).map(x => `${x.name}:${x.weight ?? 1}`).join(", ");
      mb.append(pRow(label(p.name), p.name, el("div", { class: "ctl" }, el("input", { class: "v grow", value: txt, placeholder: "two_regions_glm_diff:1, dysco_entropy:0.5",
        onchange: e => { d.metric.params.parts = e.target.value.split(",").map(s => s.trim()).filter(Boolean).map(s => { const [n, w] = s.split(":"); return { name: n.trim(), weight: w === undefined ? 1 : +w }; }); saveDraft(); } })), "metric:weight pairs; each part takes its own defaults"));
    } else if (p.choices) {
      const cur = d.metric.params[p.name] ?? p.default;
      mb.append(pRow(label(p.name), p.name, el("div", { class: "ctl" }, seg(p.choices.map(v => ({ v })), cur, v => { d.metric.params[p.name] = v; rerender(); })), HINTS[p.name + ":" + cur] || ""));
    } else if (p.name === "weights") {
      const cur = d.metric.params.weights || p.default || {};
      const chips = el("div", { class: "chips" });
      const keys = names || Object.keys(cur);
      for (const k of keys) {
        const w = cur[k] ?? cur[String(names ? names.indexOf(k) : k)];
        const chip = el("span", { class: "chip" + (w !== undefined && w !== 0 ? " on" : "") }, el("span", { class: "lb", text: String(k) }));
        const inp = el("input", { value: w === undefined ? "" : String(w), placeholder: "0", "aria-label": `weight of ${k}`, onclick: e => e.stopPropagation(),
          onchange: e => { const v = e.target.value.trim(); const o = { ...(d.metric.params.weights || {}) }; delete o[String(names ? names.indexOf(k) : k)]; if (v === "" || +v === 0) delete o[k]; else o[k] = +v; d.metric.params.weights = o; saveDraft(); renderAgentPage(); renderRunPage(); } });
        chip.append(inp); chips.append(chip);
      }
      mb.append(pRow(label(p.name), p.name, el("div", { class: "ctl" }, chips), "value = Σ weight × z(region); blank = 0"));
    } else if ((p.name === "regions" || p.name === "region") && mi && mi.kind === "voxels") {
      mb.append(pRow(label(p.name), p.name, el("div", { class: "ctl dim small", text: "all voxels (voxel-wise mask)" })));
    } else if (p.name === "regions" || p.name === "region") {
      const multi = p.name === "regions";
      const cur = d.metric.params[p.name] ?? p.default;
      const sel = multi ? new Set([].concat(cur ?? []).map(String)) : new Set(cur === null || cur === undefined ? [] : [String(cur)]);
      const chips = el("div", { class: "chips" });
      const keys = names || Array.from({ length: nreg || 2 }, (_, i) => i);
      keys.forEach((k, i) => {
        const key = names ? k : String(i);
        const on = sel.has(key) || sel.has(String(i));
        chips.append(el("span", { class: "chip" + (on ? " on" : ""), text: String(k), onclick: () => {
          if (multi) { if (on) sel.delete(key), sel.delete(String(i)); else sel.add(key); const arr = [...sel].map(s => isNaN(+s) ? s : +s); d.metric.params.regions = arr.length ? arr : null; }
          else d.metric.params.region = names ? key : i;
          saveDraft(); renderAgentPage(); renderRunPage(); } }));
      });
      mb.append(pRow(label(p.name), p.name, el("div", { class: "ctl" }, chips), multi ? "none selected = all regions" : ""));
    } else {
      mb.append(numericRow(p.name, d.metric.params[p.name] ?? p.default, v => { d.metric.params[p.name] = v; saveDraft(); renderRunPage(); }, p.default));
    }
  }
  if ((d.run.logged_metrics || []).length) mb.append(pRow("logged metrics", "run.logged_metrics", el("div", { class: "ctl dim", text: d.run.logged_metrics.join(", ") })));
}
// numeric parameter row
function numericRow(name, cur, set, def) {
  const range = RANGES[name], optional = name in OPTIONAL;
  const on = !(cur === null || cur === undefined || cur === "");
  const ctl = el("div", { class: "ctl" });
  if (optional) ctl.append(sw(on, v => set(v ? (def ?? (range ? range[0] : 1)) : null), label(name)));
  if (!optional || on) {
    if (range) ctl.append(sliderNum({ value: on ? +cur : null, min: range[0], max: range[1], step: range[2], id: "par-" + name, onchange: set, unit: name === "window" || name === "time_scale" ? "blocks" : "" }));
    else ctl.append(numBox({ value: on ? cur : null, onchange: set }));
  } else ctl.append(el("span", { class: "dim small", text: "off · " + OPTIONAL[name] }));
  return pRow(label(name), name, ctl, HINTS[name] || "");
}
// voxel-wise masks only suit metrics that accept voxels
function metricFits(metric, mask) {
  const m = S.state.metrics[metric], mi = S.state.masks.find(x => x.file === mask);
  if (metric === "behaviour") {
    const ids = S.space ? S.space.tasks.map(t => t.task) : [], resp = S.state.tasks.filter(t => ids.includes(t.id) && t.responses).length;
    if (!resp) return { ok: false, short: "no task in this space asks for responses", text: "behaviour scores button presses against targets, and no task in this space marks targets (target: true in its manifest). Choose a space with response tasks, such as example_2/nback.yaml." };
    return { ok: true, note: `${resp} of ${ids.length} tasks in this space ask for responses; the rest score ${0}` };
  }
  if (!m || !mi || mi.kind === "unknown") return { ok: true };
  const req = m.requires_regions || { min: 1, max: null };
  if (mi.kind === "voxels") {
    if (m.accepts_voxels) return { ok: true };
    return { ok: false, short: "this mask is voxel-wise", text: `${metric} compares named regions, and mask ${mask} is voxel-wise (no regions). Choose a parcellation such as visual_motor_parcellation, or a metric that works on voxels (dysco_entropy). Start will refuse this combination.` };
  }
  const n = mi.n_labels;
  if (n !== null && (n < req.min || (req.max !== null && n > req.max))) return { ok: false, short: `this mask has ${n}`, text: unmetText(metric, req, n, mask) };
  return { ok: true };
}
const maskLabel = m => m.file === "none" ? "none · every brain voxel" : m.file + (m.kind === "parcellation" ? ` · ${m.regions ? m.regions.join(", ") : m.n_labels + " regions"}` : m.kind === "voxels" ? " · voxel-wise" : "");
function maskSize(mi, d) {
  if (!mi) return "";
  if (mi.file === "none") { const vs = +(d.modality.voxel_size_mm ?? S.state.defaults.voxel_size_mm ?? 4); return `≈ ${({ 2: "300,000", 4: "38,000", 6: "11,000" })[vs] || "?"} voxels on an MNI head; the run log gives the exact count`; }
  if (mi.kind === "voxels") return mi.n_voxels ? `${mi.n_voxels.toLocaleString()} voxels` : "";
  return mi.n_labels ? `${mi.n_labels} regions` : "";
}
function unmetText(metric, req, n, mask) {
  const need = req.max === req.min ? `${req.min}` : `at least ${req.min}`;
  const alt = metric === "dysco_entropy" ? " With two regions entropy is only a function of their correlation; use mask none or a binary mask for voxel-wise entropy, or a parcellation with more regions." : "";
  return `${metric} needs ${need} regions; this mask provides ${n}.${alt} Start will refuse this combination.`;
}
function resetDefaults() {
  S.draft.agent = { name: "gp", params: { acquisition: "ucb" } };
  S.draft.metric = { name: "two_regions_glm_diff", params: {} };
  saveDraft(); renderAgentPage(); renderStatus(); renderRunPage();
}
const maskOf = d => d.modality.mask || S.state.defaults.mask || "none";
const maskInfo = () => S.state.masks.find(m => m.file === maskOf(S.draft));
const regionNames = () => { const mk = maskInfo(); return mk && mk.regions ? mk.regions : null; };
const maskRegions = () => { const mk = maskInfo(); return mk ? mk.n_labels : null; };

// run page
function renderRunPage() {
  const d = S.draft, df = S.state.defaults;
  for (const s of $$("#src-seg span")) s.classList.toggle("on", s.dataset.v === d.modality.acquisition_source);
  const kv = $("#src-kv"); kv.innerHTML = "";
  const src = d.modality.acquisition_source;
  if (src === "online") {
    kv.append(pRow("gadgetron port", "port_number", el("div", { class: "ctl" }, numBox({ value: d.modality.port_number ?? df.port, onchange: v => { d.modality.port_number = v; saveDraft(); renderStatus(); } })), `volume ${(df.image_dimensions || []).join("×")} · slice reindex`));
    kv.lastChild.classList.add("narrow");
  } else if (src === "offline") {
    const r = pRow("volumes from", "offline_data_dir", el("div", { class: "ctl" }, el("input", { class: "v grow", value: d.modality.offline_data_dir ?? df.offline_data_dir, onchange: e => { d.modality.offline_data_dir = e.target.value; saveDraft(); } })), "one NIfTI per volume, streamed one per TR");
    r.classList.add("narrow"); kv.append(r);
  } else {
    const tbl = el("table", { class: "mini" }, el("tr", {}, el("th", { text: "task" }), el("th", { class: "num", text: "a" }), el("th", { class: "num", text: "b" })));
    const fx = d.modality.simulated_effects || df.simulated_effects || {};
    for (const [k, v] of Object.entries(fx)) tbl.append(el("tr", {}, el("td", { text: k }), el("td", { class: "num", text: String(v[0]) }), el("td", { class: "num", text: String(v[1]) })));
    const r = el("div", { class: "p narrow" }, el("div", { class: "k" }, "brain", el("small", { text: "MNI152 2 mm" })), el("div", { class: "ctl" }, tbl), el("div", { class: "hint", text: `signal added per task, fraction of mean intensity · voxel noise 1% · region noise ${df.simulated_noise_fraction ?? 0.01}` }));
    kv.append(r);
  }
  const mk = $("#mod-kv"); mk.innerHTML = "";
  const ms = selectBox(S.state.masks.map(m => ({ v: m.file, label: m.file })), maskOf(d), v => { d.modality.mask = v; saveDraft(); renderAgentPage(); renderRunPage(); }, "100%");
  ms.title = maskOf(d);
  const rs = selectBox(S.state.references.map(r => ({ v: r })), d.modality.reference_image || df.reference_image || S.state.references[0], v => { d.modality.reference_image = v; saveDraft(); }, "100%");
  const r1 = el("div", { class: "p narrow" }, el("div", { class: "k", text: "mask" }), el("div", { class: "ctl" }, ms)); mk.append(r1);
  const r2 = el("div", { class: "p narrow" }, el("div", { class: "k", text: "reference" }), el("div", { class: "ctl" }, rs), el("div", { class: "hint", text: "the image the mask is drawn on; a participant's own structural goes in Data/standardImage" })); mk.append(r2);
  const cs = $("#config-select"); cs.innerHTML = ""; cs.append(el("option", { value: "", text: "(new)" }));
  for (const n of S.state.configs) cs.append(el("option", { value: n, text: n }));
  $("#config-name").value = d._name || "my_run.yaml";
  $("#cfg-screen").value = d.presentation.screen_number;
  $("#r-stim").value = d.run.stimulus_duration ?? ""; $("#r-isi").value = d.run.isi ?? ""; $("#r-instr").value = d.run.instructions_duration ?? "";
  $("#r-tr").value = d.modality.tr_in_seconds; $("#r-dummy").value = d.modality.n_dummy_seconds; $("#r-blocks").value = d.run.total_task_blocks;
  renderSum(); renderBurnin(); renderMotionRule(); renderWarmStart(); renderRunButtons(); renderDirty();
}
function blockSeconds() {
  // the longest task in the space being run — an honest upper bound on block length
  const d = S.draft;
  const ids = S.space && S.space.tasks.length ? S.space.tasks.map(t => t.task) : null;
  const ts = ids ? ids.map(id => S.state.tasks.find(x => x.id === id)).filter(Boolean) : [];
  if (!ts.length) ts.push(S.state.tasks[0]); if (!ts[0]) return null;
  const secs = t => { const sd = d.run.stimulus_duration ?? t.duration, isi = d.run.isi ?? t.isi, ins = d.run.instructions_duration ?? t.instructions_duration; return ins + t.n_stimuli * (sd + isi); };
  return Math.max(...ts.map(secs));
}
function renderSum() {
  const d = S.draft, block = blockSeconds(), box = $("#r-sum"); box.innerHTML = "";
  if (block === null) return;
  const tr = +d.modality.tr_in_seconds || 1, nb = +d.run.total_task_blocks || 0, bi = Math.min(d.run.burn_in.length, nb);
  const total = nb * block + (+d.modality.n_dummy_seconds || 0), vols = Math.ceil(total / tr);
  const mm = Math.floor(total / 60), ss = Math.round(total % 60);
  box.append(el("b", { text: `${nb} × ${block} s ≈ ${mm} min ${ss} s` }), ` + ${d.modality.n_dummy_seconds} s dummies · burn-in ${bi} · agent ${Math.max(0, nb - bi)} · ${vols} volumes`);
}
function renderBurnin() {
  const box = $("#burnin"); box.innerHTML = "";
  const d = S.draft, ids = S.space ? S.space.tasks.map(t => t.task) : [];
  d.run.burn_in = d.run.burn_in.filter(x => ids.includes(x));
  $("#burnin-k").textContent = `drag to reorder · ${d.run.burn_in.length} of ${d.run.total_task_blocks} blocks`;
  let dragFrom = null;
  const move = (from, to) => { if (from === to || from === null) return; const a = d.run.burn_in.splice(from, 1)[0]; d.run.burn_in.splice(to, 0, a); saveDraft(); renderBurnin(); renderSum(); };
  d.run.burn_in.forEach((x, i) => {
    const b = el("span", { class: "blk", draggable: "true", tabindex: 0, title: `${x} · ← → to move, delete to remove` });
    b.style.setProperty("--tc", colOf(x));
    b.append(el("span", { class: "bar" }), el("span", { class: "grip" }), el("span", { class: "n", text: String(i + 1) }), el("span", { class: "id", text: x }),
      el("button", { class: "x", text: "×", title: "remove", onclick: () => { d.run.burn_in.splice(i, 1); saveDraft(); renderBurnin(); renderSum(); } }));
    b.addEventListener("dragstart", e => { dragFrom = i; b.classList.add("drag"); e.dataTransfer.effectAllowed = "move"; try { e.dataTransfer.setData("text/plain", x); } catch (err) {} });
    b.addEventListener("dragend", () => { b.classList.remove("drag"); $$("#burnin .blk").forEach(z => z.classList.remove("over")); });
    b.addEventListener("dragover", e => { e.preventDefault(); e.dataTransfer.dropEffect = "move"; b.classList.add("over"); });
    b.addEventListener("dragleave", () => b.classList.remove("over"));
    b.addEventListener("drop", e => { e.preventDefault(); move(dragFrom, i); dragFrom = null; });
    b.addEventListener("keydown", e => {
      if (e.key === "ArrowLeft" && i > 0) { e.preventDefault(); move(i, i - 1); $$("#burnin .blk")[i - 1].focus(); }
      else if (e.key === "ArrowRight" && i < d.run.burn_in.length - 1) { e.preventDefault(); move(i, i + 1); $$("#burnin .blk")[i + 1].focus(); }
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); d.run.burn_in.splice(i, 1); saveDraft(); renderBurnin(); renderSum(); }
    });
    box.append(b);
  });
  // add by typing an id (datalist of the space's tasks)
  const list = el("datalist", { id: "burnin-ids" }); for (const id of ids) list.append(el("option", { value: id }));
  const inp = el("input", { list: "burnin-ids", placeholder: "+ type a task id", "aria-label": "add a burn-in block" });
  const add = () => { const v = inp.value.trim(); if (ids.includes(v)) { d.run.burn_in.push(v); saveDraft(); renderBurnin(); renderSum(); $("#burnin .ghost input").focus(); } };
  inp.addEventListener("change", add); inp.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); add(); } });
  box.append(el("span", { class: "blk ghost" }, inp, list));
}
function renderMotionRule() {
  const d = S.draft, box = $("#motion-rule"); box.innerHTML = "";
  d.run.motion_action = d.run.motion_action || "drop"; d.run.motion_measure = d.run.motion_measure || "fd_max";
  const on = d.run.motion_threshold_mm !== null && d.run.motion_threshold_mm !== undefined;
  box.append(sw(on, v => { d.run.motion_threshold_mm = v ? 0.5 : null; saveDraft(); renderMotionRule(); }, "motion rule"));
  if (!on) { box.append(el("span", { class: "dim small", text: "off · motion is measured and plotted either way" })); return; }
  box.append(seg([{ v: "drop" }, { v: "downweight" }], d.run.motion_action, v => { d.run.motion_action = v; saveDraft(); renderMotionRule(); }));
  box.append(seg([{ v: "fd_max" }, { v: "fd_mean" }], d.run.motion_measure, v => { d.run.motion_measure = v; saveDraft(); renderMotionRule(); }));
  box.append(el("span", { class: "dim small", text: ">" }));
  const sn = sliderNum({ value: d.run.motion_threshold_mm, min: 0, max: 3, step: 0.05, unit: "mm", id: "motion-thr", onchange: v => { d.run.motion_threshold_mm = v || 0.5; saveDraft(); } });
  sn.querySelector(".slider").style.flex = "0 1 160px"; box.append(sn);
  box.append(el("span", { class: "dim small", text: d.run.motion_action === "drop" ? "the block leaves the agent's history" : "the block's noise is scaled by motion ÷ threshold" }));
}
function renderWarmStart() {
  const d = S.draft, box = $("#warm-start"); box.innerHTML = "";
  const on = !!d.run.warm_start_folder;
  box.append(sw(on, v => { if (v) d.run.warm_start_folder = S.state.results[0] || null; else delete d.run.warm_start_folder; saveDraft(); renderWarmStart(); }, "warm start"));
  if (!on) { box.append(el("span", { class: "dim small", text: "off · a previous run of the same participant seeds the agent" })); return; }
  box.append(selectBox(S.state.results.map(r => ({ v: r })), d.run.warm_start_folder, v => { d.run.warm_start_folder = v; saveDraft(); }, "280px"));
  box.append(el("span", { class: "dim small", text: "trusted less by ×" }), numBox({ value: d.run.warm_start_noise_scale ?? 2, unit: "noise", onchange: v => { d.run.warm_start_noise_scale = v || 2; saveDraft(); } }));
}
function readRunForm() {
  const d = S.draft, num = id => { const v = $(id).value.trim(); return v === "" ? undefined : +v; };
  d.run.stimulus_duration = num("#r-stim"); d.run.isi = num("#r-isi"); d.run.instructions_duration = num("#r-instr");
  for (const k of ["stimulus_duration", "isi", "instructions_duration"]) if (d.run[k] === undefined || Number.isNaN(d.run[k])) delete d.run[k];
  d.modality.tr_in_seconds = num("#r-tr") || 1; d.modality.n_dummy_seconds = num("#r-dummy") ?? 4; d.run.total_task_blocks = num("#r-blocks") || 20;
  d.presentation.screen_number = num("#cfg-screen") ?? 0;
  d._name = $("#config-name").value.trim() || "my_run.yaml";
  saveDraft(); renderSum(); renderBurnin(); renderStatus();
}
async function saveConfig() {
  readRunForm(); $("#run-err").textContent = "";
  const { _name, ...cfg } = JSON.parse(JSON.stringify(S.draft));
  if (cfg.run.motion_threshold_mm === null || cfg.run.motion_threshold_mm === undefined) delete cfg.run.motion_threshold_mm;
  for (const k of Object.keys(cfg.agent.params)) if (cfg.agent.params[k] === null) delete cfg.agent.params[k];
  for (const k of Object.keys(cfg.metric.params || {})) if (cfg.metric.params[k] === null) delete cfg.metric.params[k];
  try {
    await api("/api/config", { name: _name, config: cfg });
    S.state.configs = (await api("/api/state")).configs; S.draftDirty = false; renderRunPage(); logLine(`saved configs/${_name}`);
    return _name;
  } catch (e) { $("#run-err").textContent = e.message; return null; }
}
async function startRun() {
  const name = await saveConfig(); if (!name) return;
  try { await api("/api/run/start", { config: name }); logLine(`started ${name}`); pollRun(); showPage("mon"); S.live = true; renderLive(); }
  catch (e) { $("#run-err").textContent = e.message; }
}
async function stopRun() { try { await api("/api/run/stop", {}); logLine("stopped"); pollRun(); } catch (e) { $("#run-err").textContent = e.message; } }
let lastRunState = null, lastRunFolder = null;
async function pollRun() {
  let r; try { r = await api("/api/run?n=200"); } catch (e) { return; }
  const st = $("#st-state"); st.textContent = r.state; st.className = "c state" + (r.state === "RUNNING" ? " run" : r.state === "FAILED" ? " bad" : "");
  $("#term").textContent = (r.log || []).join("\n");
  if (S.page === "run" && S.logOpen) $("#term").scrollTop = $("#term").scrollHeight;
  renderRunButtons(r.state);
  $("#run-note").textContent = (r.folder ? `results/${r.folder}` : "results/") + (r.state === "RUNNING" && r.config ? ` · running ${r.config}` : "");
  if (lastRunState === "RUNNING" && r.state !== "RUNNING") { S.state.results = (await api("/api/state")).results; renderResultsSelect(); logLine(`run ${r.state.toLowerCase()}${r.folder ? " · log kept in results/" + r.folder : ""}`); }
  if (r.folder && r.folder !== lastRunFolder) {
    S.state.results = (await api("/api/state")).results; renderResultsSelect();
    if (S.live) { $("#results-select").value = r.folder; if (S.page === "mon") pollResults(); }
    lastRunFolder = r.folder;
  }
  lastRunState = r.state;
}
async function copyLog() {
  try { const { text } = await api("/api/run/log"); await navigator.clipboard.writeText(text); logLine(`copied ${text.split("\n").length} log lines`); }
  catch (e) { logLine("copy failed: " + e.message); }
}
async function saveLog() { try { const r = await api("/api/run/log/save", {}); logLine(`saved ${r.saved}`); } catch (e) { $("#run-err").textContent = e.message; } }
function renderRunButtons(state) { const running = state === "RUNNING"; $("#b-start").disabled = running; $("#b-stop").disabled = !running; }

// monitor
function renderResultsSelect() {
  const sel = $("#results-select"); const cur = sel.value; sel.innerHTML = "";
  for (const n of S.state.results) sel.append(el("option", { value: n, text: n }));
  if (cur && S.state.results.includes(cur)) sel.value = cur;
}
function renderLive() { for (const s of $$("#live-seg span")) s.classList.toggle("on", (s.dataset.v === "live") === S.live); }
const median = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const runBurnIn = r => (r.run_config ? r.run_config.burn_in.length : S.draft.run.burn_in.length);
const hms = s => { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60), ss = s % 60; return `${String(m).padStart(2, "0")}:${String(ss).padStart(2, "0")}`; };
const clock = t => new Date(t * 1000).toTimeString().slice(0, 5);

async function pollResults() {
  if (S.mon.mode !== "live") return;   // replay mode owns the block index; the live poller must not touch it
  const folder = $("#results-select").value; if (!folder) { $("#readouts").innerHTML = ""; return; }
  let r; try { r = await api(`/api/results?folder=${encodeURIComponent(folder)}`); } catch (e) { $("#mon-note").textContent = e.message; return; }
  if (S.results && S.results.folder === r.folder && r.n_volumes < S.results.n_volumes) r = S.results;   // a pickle mid-write reads short; keep the last reading
  S.results = r;
  const sp = r.space || S.space;
  const rc = r.run_config, agentName = rc ? ((rc.agent || {}).name || rc.agent) : null, metricName = rc ? ((rc.metric || {}).name || rc.metric) : null;
  $("#mon-note").textContent = `${agentName ? agentName + " · " + metricName + " · " : ""}${r.sequence.length} blocks · ${r.n_volumes} vols · ${new Date().toTimeString().slice(0, 8)}`;
  const ro = $("#readouts"); ro.innerHTML = "";
  const tile = (k, v, s, cls) => el("div", { class: "tile" }, el("div", { class: "k", text: k }), v, el("div", { class: "s" + (cls ? " " + cls : ""), text: s }));
  const V = (main, small) => { const d = el("div", { class: "v" }, main); if (small) d.append(el("small", { text: small })); return d; };
  const nb = rc ? rc.total_task_blocks : null, bi = runBurnIn(r), nblk = r.sequence.length;
  const mbk = r.motion_blocks, flagged = mbk ? mbk.blocks.filter(b => b.flagged).map(b => b.block) : [];
  // block
  ro.append(tile("block", V(String(nblk), nb ? ` / ${nb}` : ""), `burn-in ${Math.min(bi, nblk)} · agent ${Math.max(0, nblk - bi)}`));
  // now showing
  const cur = r.sequence[nblk - 1], next = r.latest ? r.latest.next : null;
  const nowV = el("div", { class: "v txt" }); if (cur) { nowV.append(swatch(cur), document.createTextNode(cur)); } else nowV.textContent = "—";
  const blockS = r.block_seconds, tr = (rc && rc.tr) || +S.draft.modality.tr_in_seconds || 1;
  ro.append(tile("now", nowV, next && nblk > bi ? `next ${next}` : nblk <= bi && r.running ? `burn-in ${nblk} of ${bi}` : r.running ? "" : "finished"));
  // time
  const elapsed = r.started ? (r.running ? Date.now() / 1000 - r.started : (blockS ? nblk * blockS : null)) : null;
  const left = (r.running && blockS && nb) ? Math.max(0, (nb - nblk) * blockS) : null;
  ro.append(tile("elapsed / left", V(elapsed !== null ? hms(elapsed) : "—"), left !== null ? `≈ ${hms(left)} · ends ${clock(Date.now() / 1000 + left)}` : (r.started ? `started ${clock(r.started)}` : "")));
  // volumes
  const expected = (nb && blockS) ? Math.ceil((nb * blockS + ((rc && rc.n_dummy_seconds) || 0)) / tr) : null;
  ro.append(tile("volumes", V(String(r.n_volumes)), `TR ${fmt(tr, 1)} s` + (r.init_seconds ? ` · init ${r.init_seconds.toFixed(1)} s` : "")));
  // preprocessing
  const tmed = r.timing.length ? median(r.timing.map(x => x[1])) : null;
  ro.append(tile("preproc / TR", V(tmed !== null ? tmed.toFixed(2) : "—", " s"), tmed !== null ? `${(tmed / tr).toFixed(2)} × TR` : "no volumes yet", tmed !== null ? (tmed < tr ? "ok" : "wn") : ""));
  // motion
  const peak = (r.motion || []).length ? Math.max(...r.motion.map(m => m[1])) : null;
  const thr = mbk && mbk.threshold_mm !== null && mbk.threshold_mm !== undefined ? mbk.threshold_mm : null;
  ro.append(tile(`motion ${mbk ? mbk.measure : "fd"}`, V(peak !== null ? peak.toFixed(2) : "—", " mm"), (thr !== null ? `rule ${thr} mm · ` : "no rule · ") + `${flagged.length} block${flagged.length === 1 ? "" : "s"} ${mbk && mbk.action === "downweight" ? "down-weighted" : "dropped"}`, flagged.length ? "wn" : ""));
  if (r.running && rc) {           // while a run is live the strip shows what is running, not the draft
    const ap = (rc.agent && rc.agent.params) || {};
    $("#st-agent").textContent = agentName + (ap.acquisition ? " · " + ap.acquisition : ap.policy ? " · " + ap.policy : "");
    $("#st-metric").textContent = metricName;
    if (rc.space) $("#st-space").textContent = spaceNameOfPath(rc.space).replace(/\.yaml$/, "");
  }
  // responses: the last scored block
  const resp = r.responses || {}, rb = Object.keys(resp).map(Number).sort((a, b) => a - b), last = rb.length ? resp[rb[rb.length - 1]] : null;
  if (last) {
    const k = last.kind || (last.n_targets ? "targets" : "passive"), parts = [`block ${rb[rb.length - 1]}`];
    let v, warn = "";
    if (k === "targets") { v = V(`${last.hits}/${last.n_targets}`, " hits"); parts.push(`${last.false_alarms} FA`); if (last.mean_rt != null) parts.push(`RT ${last.mean_rt.toFixed(2)} s`); if (last.hits < last.n_targets / 2) warn = "wn"; }
    else if (k === "rate") { v = V(last.rate != null ? last.rate.toFixed(1) : "—", " taps/s"); if (last.expected_rate) parts.push(`asked ${last.expected_rate}`); parts.push(`${last.n_presses} presses`); }
    else { v = V(String(last.unexpected_presses || 0), " presses"); parts.push("none asked"); if (last.unexpected_presses) warn = "wn"; }
    ro.append(tile("responses", v, parts.join(" · "), warn));
  } else if (r.space && S.state.tasks.some(t => t.responses && r.space.tasks.some(z => z.task === t.id))) {
    ro.append(tile("responses", V("—"), "no presses scored yet"));
  }
  // follow the newest block unless the human scrubbed back to inspect an earlier one
  const nseq = r.sequence.length;
  if (S.mon.index === null || S.mon.index >= nseq) S.mon.index = nseq;
  renderTransport();
  renderMonitorCharts(r);
}

// task per block
function drawTaskChart(r, sp, o = {}) {
  const box = $(o.box || "#ch-tasks");
  const ft = $(o.ft || "#ch-tasks-ft");
  const note = $(o.note || "#ch-tasks-note");
  box.innerHTML = "";
  ft.innerHTML = "";
  if (!r.sequence.length) { box.append(el("div", { class: "empty", text: "no blocks yet" })); note.textContent = ""; return; }
  const per = 25, gap = 3, h = 24, w = 17, rows = Math.ceil(r.sequence.length / per);
  const base = o.baseline || null;
  const baseRows = base ? Math.ceil(Math.min(base.length, r.sequence.length) / per) : 0;
  const W = 560, H = 12 + (rows + baseRows) * (h + 18) + 2, bi = runBurnIn(r);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const flaggedSet = new Set(r.motion_blocks ? r.motion_blocks.blocks.filter(x => x.flagged).map(x => x.block) : []);
  const healths = o.flags || r.healths || null;
  r.sequence.forEach((t, i) => {
    const row = Math.floor(i / per), c = i % per, x = 22 + c * (w + gap), y = 12 + row * (h + 18);
    const g = svgEl("g"); g.append(svgEl("title", {}, `${i + 1} · ${t}`));
    g.append(svgEl("rect", { x, y, width: w, height: h, rx: 3, fill: i < bi ? "var(--line-2)" : colOf(t, sp) }));
    if (useGlyphs(sp)) { const k = sp.tasks.findIndex(z => z.task === t); if (k >= 0) glyphMark(g, GLYPHS[k % GLYPHS.length], x + w / 2, y + h / 2, 3, i < bi ? "var(--ink-3)" : "var(--bg)"); }
    if (flaggedSet.has(i + 1)) g.append(svgEl("line", { x1: x + 3, x2: x + w - 3, y1: y + h - 4, y2: y + 4, stroke: "var(--ink)", "stroke-width": 1.5 }));
    if (healths && healths[i] === "degenerate") { g.append(svgEl("circle", { cx: x + w / 2, cy: y + h / 2, r: 4, fill: "none", stroke: "#c0392b", "stroke-width": 1.6 })); g.append(svgEl("title", {}, `${i + 1} · ${t} · degenerate fit`)); }
    else if (healths && healths[i] === "watch") { g.append(svgEl("circle", { cx: x + w / 2, cy: y + h / 2, r: 4, fill: "none", stroke: "#b7791f", "stroke-width": 1.6 })); g.append(svgEl("title", {}, `${i + 1} · ${t} · fit watch`)); }
    if ((i + 1) % 5 === 0 || i === 0) g.append(text(x + w / 2, y + h + 12, String(i + 1), { "text-anchor": "middle" }));
    svg.append(g);
  });
  if (base) {
    const baseY0 = 12 + rows * (h + 18) + 4;
    svg.append(text(2, baseY0 - 6, "baseline", { "text-anchor": "start", class: "lab" }));
    base.slice(0, r.sequence.length).forEach((t, i) => {
      const row = Math.floor(i / per), c = i % per, x = 22 + c * (w + gap), y = baseY0 + row * (h + 18);
      const g = svgEl("g"); g.append(svgEl("title", {}, `baseline ${i + 1} · ${t}`));
      g.append(svgEl("rect", { x, y, width: w, height: h, rx: 3, fill: "none", stroke: "var(--line-2)", "stroke-dasharray": "3 2" }));
      svg.append(g);
    });
  }
  box.append(svg);
  note.textContent = "colour = position on " + (sp ? sp.dimensions[0] : "axis 1") + (base ? " · dashed band = baseline episode" : "");
  if (sp && sp.tasks.length <= MAX_GLYPHS) for (const t of [...sp.tasks].sort((a, b) => a.at[0] - b.at[0])) ft.append(el("span", {}, glyphIcon(t.task, sp), t.task));
  if (!sp || sp.tasks.length > MAX_GLYPHS) { const lo = sp ? Math.min(...sp.tasks.map(t => t.at[0])) : -1, hi = sp ? Math.max(...sp.tasks.map(t => t.at[0])) : 1; ft.append(el("span", {}, `${fmt(lo, 1)}`, el("span", { class: "cbar" }), `${fmt(hi, 1)} · hover a block for its id`)); }
  ft.append(el("span", { class: "dim", text: "grey = burn-in · struck = motion · ring = fit watch/degenerate" }));
}

// metric per block
function drawMetricChart(r, sp, o = {}) {
  const box = $(o.box || "#ch-metric");
  const note = $(o.note || "#ch-metric-note");
  box.innerHTML = "";
  if (!r.metrics.length) { box.append(el("div", { class: "empty", text: "no metric yet" })); return; }
  const W = 560, H = 170, L = 36, R = 340, top = 14, bot = 130, bi = runBurnIn(r), n = r.metrics.length;
  const lim = Math.max(1, Math.ceil(Math.max(...r.metrics.map(Math.abs))));
  const y = v => bot - (v + lim) / (2 * lim) * (bot - top), x = i => L + (R - L) * (n === 1 ? 0.5 : i / (n - 1));
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  for (const v of [-lim, 0, lim]) { svg.append(svgEl("line", { x1: L, x2: R, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--line-2)" : "var(--line)", "stroke-dasharray": v === 0 ? "" : "2 3" })); svg.append(text(L - 5, y(v) + 3, (v > 0 ? "+" : "") + v, { "text-anchor": "end" })); }
  if (o.baseline && o.baseline.length) {
    const pts = o.baseline.slice(0, n).map((v, i) => `${x(i)},${y(v)}`);
    svg.append(svgEl("polyline", { points: pts.join(" "), fill: "none", stroke: "var(--line-2)", "stroke-width": 1.2, "stroke-dasharray": "3 3" }));
    svg.append(text(R - 2, top - 2, "dashed = baseline episode", { "text-anchor": "end", class: "lab" }));
  }
  r.metrics.forEach((v, i) => { const t = r.sequence[i]; const g = svgEl("g"); g.append(svgEl("title", {}, `${i + 1} · ${t} · ${signed(v)}`)); if (i < bi) g.append(svgEl("circle", { cx: x(i), cy: y(v), r: 3, fill: "var(--ink-3)" })); else markFor(g, t, x(i), y(v), 3.6, sp); svg.append(g); });
  svg.append(text(x(0), bot + 13, "1", { "text-anchor": "middle" })); if (n > 1) svg.append(text(x(n - 1), bot + 13, String(n), { "text-anchor": "middle" }));
  // strip
  const by = Object.entries(r.by_task || {}).filter(([, v]) => v.n > 0).sort((a, b) => b[1].n - a[1].n);
  const show = by.slice(0, 6), rest = by.slice(6);
  const sx = 470, sw = 56, cx = sx + sw / 2, xs = v => cx + Math.max(-1, Math.min(1, v / lim)) * (sw / 2);
  svg.append(text(sx - 12, top - 2, show.length < by.length ? "mean so far · top 6" : "mean so far", { "text-anchor": "end", class: "lab" }));
  svg.append(svgEl("line", { x1: xs(0), x2: xs(0), y1: top + 6, y2: bot, stroke: "var(--line-2)" }));
  show.forEach(([t, v], i) => {
    const yy = top + 16 + i * 19;
    const g = svgEl("g"); g.append(svgEl("title", {}, `${t} · mean ${signed(v.mean)} · n ${v.n}`));
    g.append(svgEl("rect", { x: Math.min(xs(0), xs(v.mean)), y: yy - 5, width: Math.max(1, Math.abs(xs(v.mean) - xs(0))), height: 10, rx: 2, fill: colOf(t, sp) }));
    g.append(text(sx + sw + 6, yy + 3, "×" + v.n)); g.append(text(sx - 12, yy + 3, t.length > 17 ? t.slice(0, 16) + "…" : t, { "text-anchor": "end" }));
    svg.append(g);
  });
  if (rest.length) { const yy = top + 16 + show.length * 19; svg.append(text(sx - 12, yy + 3, "other", { "text-anchor": "end" })); svg.append(text(sx + sw + 6, yy + 3, "×" + rest.reduce((a, [, v]) => a + v.n, 0))); }
  box.append(svg);
  note.textContent = metricLabel(r);
}
function metricLabel(r) {
  const rc = r.run_config, m = rc ? ((rc.metric || {}).name || rc.metric) : S.draft.metric.name;
  // the run's own mask when it recorded one, else the default mask; never the current draft
  const mfile = (rc && rc.mask) || S.state.defaults.mask || "none";
  const mk = S.state.masks.find(x => x.file === mfile), names = mk && mk.regions && mk.regions.length >= 2 ? mk.regions : null;
  if (m === "two_regions_glm_diff") return names ? `z(${names[0]}) − z(${names[1]})` : "z(a) − z(b)";
  if (m === "behaviour") { const ms = ((rc && rc.metric && rc.metric.params) || {}).measure || "accuracy"; return `behaviour · ${ms === "d_prime" ? "d′" : ms.replace("_", " ")}`; }
  return m || "";
}

// the space with the agent's estimate
function drawSpaceChart(r, sp, o = {}) {
  const box = $(o.box || "#ch-post");
  const note = $(o.note || "#ch-post-note");
  box.innerHTML = "";
  const L0 = r.latest;
  if (!sp || !sp.tasks.length) { box.append(el("div", { class: "empty", text: "no space for this run" })); note.textContent = ""; return; }
  const ids = sp.tasks.map(t => t.task), coords = sp.tasks.map(t => t.at[0]);
  const visits = {}; r.sequence.forEach(t => { visits[t] = (visits[t] || 0) + 1; });
  const kind = L0 ? L0.kind : "none";
  const mu = L0 && L0.mu && L0.mu.length === ids.length ? L0.mu : null, sd = L0 && L0.sigma && L0.sigma.length === ids.length ? L0.sigma : null;
  const W = 560, H = 176, L = 64, R = 510, top = 22, bot = 118;
  const c0 = Math.min(...coords), c1 = Math.max(...coords), padc = ((c1 - c0) || 2) * 0.04;
  const lo = c0 - padc, hi = c1 + padc;
  const x = c => L + (R - L) * (c - lo) / ((hi - lo) || 1);
  // one line per level of axis 2
  const c2 = sp.dimensions.length > 1 ? sp.tasks.map(t => t.at[1]) : null;
  const levels = c2 ? [...new Set(c2.map(v => Math.round(v * 1000) / 1000))].sort((a, b) => a - b) : [null];
  const grouped = !!c2 && levels.length <= 4;
  const groupOf = i => grouped ? levels.indexOf(Math.round(c2[i] * 1000) / 1000) : 0;
  const DASH = ["", "5 3", "2 2", "6 2 1 2"];
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  let y = () => (top + bot) / 2;
  const vals = mu ? mu.filter(v => v !== null) : [];
  if (vals.length) {
    const sds = sd ? sd.map(v => v || 0) : mu.map(() => 0);
    const vlo = Math.min(...mu.map((m, i) => (m === null ? Infinity : m - sds[i]))), vhi = Math.max(...mu.map((m, i) => (m === null ? -Infinity : m + sds[i])));
    const span = (vhi - vlo) || 1, pad = span * 0.1;
    y = v => bot - (v - (vlo - pad)) / (span + 2 * pad) * (bot - top);
    const ticks = niceTicks(vlo - pad, vhi + pad, 4);
    for (const v of ticks) { svg.append(svgEl("line", { x1: L, x2: R, y1: y(v), y2: y(v), stroke: Math.abs(v) < 1e-9 ? "var(--line-2)" : "var(--line)", "stroke-dasharray": Math.abs(v) < 1e-9 ? "" : "2 3" })); svg.append(text(L - 5, y(v) + 3, signed(v, ticks.every(t => Number.isInteger(t)) ? 0 : 1), { "text-anchor": "end" })); }
    if (kind === "gp") {
      (grouped ? levels : [null]).forEach((lev, gi) => {
        const order = ids.map((_, i) => i).filter(i => (!grouped || groupOf(i) === gi) && mu[i] !== null).sort((a, b) => coords[a] - coords[b]);
        if (!order.length) return;
        const up = order.map(i => `${x(coords[i])} ${y(mu[i] + sds[i])}`), dn = [...order].reverse().map(i => `${x(coords[i])} ${y(mu[i] - sds[i])}`);
        svg.append(svgEl("path", { d: "M" + up.join(" L ") + " L" + dn.join(" L ") + " Z", fill: "var(--sig-dim)", opacity: grouped ? .45 : .8 }));
        svg.append(svgEl("polyline", { points: order.map(i => `${x(coords[i])},${y(mu[i])}`).join(" "), fill: "none", stroke: "var(--sig)", "stroke-width": 1.3, "stroke-dasharray": DASH[gi % DASH.length] }));
      });
    }
  } else svg.append(svgEl("line", { x1: L, x2: R, y1: y(0), y2: y(0), stroke: "var(--line-2)" }));
  const best = vals.length ? ids[mu.indexOf(Math.max(...vals))] : null;
  ids.forEach((id, i) => {
    const xx = x(coords[i]), m = mu ? mu[i] : null, yy = m === null || m === undefined ? y(0) : y(m);
    const g = svgEl("g"); g.append(svgEl("title", {}, `${id} · x ${fmt(coords[i], 2)}` + (m !== null && m !== undefined ? ` · μ ${signed(m)}` + (sd && sd[i] ? ` σ ${sd[i].toFixed(2)}` : "") : "") + ` · visits ${visits[id] || 0}`));
    if (sd && sd[i] && m !== null) { g.append(svgEl("line", { x1: xx, x2: xx, y1: y(m + sd[i]), y2: y(m - sd[i]), stroke: "var(--ink-2)", "stroke-width": 1.2 })); }
    if (!visits[id]) g.append(svgEl("circle", { cx: xx, cy: yy, r: 4, fill: "var(--g1)", stroke: colOf(id, sp), "stroke-width": 1.5 }));
    else markFor(g, id, xx, yy, 5, sp);
    if (visits[id] >= 2 || (visits[id] && ids.length <= MAX_GLYPHS)) g.append(text(xx + 9, yy + 4, "×" + visits[id], { "text-anchor": "start" }));
    if (id === best) g.append(svgEl("circle", { cx: xx, cy: yy, r: 9, fill: "none", stroke: "var(--ink)", "stroke-width": 1.2 }));
    if (L0 && id === L0.next) { svg.append(svgEl("line", { x1: xx, x2: xx, y1: top - 2, y2: bot, stroke: "var(--sig)", "stroke-dasharray": "2 2" })); g.append(text(xx + (xx > W - 200 ? -4 : 4), top - 8, "next · " + id, { "text-anchor": xx > W - 200 ? "end" : "start", class: "strong" })); }
    if (ids.length <= MAX_GLYPHS) g.append(text(xx, bot + 14, id.length > 14 ? id.slice(0, 13) + "…" : id, { "text-anchor": "middle", class: "lab" }));
    svg.append(g);
  });
  for (const v of niceTicks(lo, hi, 4)) svg.append(text(x(v), bot + (ids.length <= MAX_GLYPHS ? 27 : 14), fmt(v, 1), { "text-anchor": "middle" }));
  svg.append(text((L + R) / 2, bot + (ids.length <= MAX_GLYPHS ? 42 : 30), sp.dimensions[0] + (sp.dimensions.length > 1 ? ` · axis 1 of ${sp.dimensions.length}` : ""), { "text-anchor": "middle", class: "lab" }));
  const levelNote = grouped ? ` One line per ${sp.dimensions[1]} (solid ${fmt(levels[0], 1)}, dashed ${fmt(levels[1], 1)}${levels.length > 2 ? ", …" : ""}).` : (sp.dimensions.length > 1 ? ` Axis 1 only; ${sp.dimensions.length - 1} more axes are not drawn.` : "");
  const legend0 = !L0 ? "Each task at its position in the space. Hollow = not shown yet. The agent has not made a decision yet."
    : kind === "gp" ? "Each task at its position; height = the agent's estimate of its metric. Vertical bar = ±1 SD. Line and shaded band = the GP's prediction between tasks. Ring = highest estimate. ×n = times shown. Hollow = not shown yet."
    : kind === "bandit" ? "Each task at its position; height = the bandit's estimate of its metric (each task estimated on its own, no line between them). Vertical bar = ±1 SD. Ring = highest estimate. ×n = times shown."
    : "Each task at its position. This agent keeps no estimate, so only the times shown (×n).";
  const legend = legend0 + levelNote;
  box.append(svg);
  box.append(el("div", { class: "ft", text: legend }));
  note.textContent = L0 ? `after block ${L0.block}` + (kind === "none" ? " · no model" : "") : "no agent decision yet";
}
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, raw = span / n, pow = Math.pow(10, Math.floor(Math.log10(raw))), step = [1, 2, 2.5, 5, 10].map(m => m * pow).find(s => s >= raw) || pow;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v * 1e6) / 1e6); return out;
}
function renderDecision(r, o = {}) {
  const box = $(o.box || "#decision"); box.innerHTML = "";
  const L0 = r.latest, sp = r.space || S.space; if (!L0 || !sp) return;
  const ids = sp.tasks.map(t => t.task);
  box.append(`block ${L0.block} → `, el("b", { text: L0.next || "—" }));
  if (L0.reason) { box.append(` · ${L0.reason}`); return; }
  const acqName = (L0.acquisition || "").toString().toLowerCase();
  if (L0.kind === "bandit" && L0.sample && L0.sample.length === ids.length) {
    const draws = ids.map((id, i) => [id, L0.sample[i]]).filter(([, v]) => v !== null).sort((a, b) => b[1] - a[1]);
    box.append(` · thompson draws: `); draws.forEach(([id, v], i) => { box.append(i === 0 ? el("b", { text: `${id} ${signed(v)}` }) : `, ${id} ${signed(v)}`); });
    if (L0.noise_sd) box.append(` · noise_sd ${(+L0.noise_sd).toFixed(2)}`);
  } else if (L0.kind === "bandit" && L0.acq && L0.acq.length === ids.length) {
    const sc = ids.map((id, i) => [id, L0.acq[i]]).filter(([, v]) => v !== null).sort((a, b) => b[1] - a[1]);
    box.append(` · ucb1 scores: `); sc.forEach(([id, v], i) => box.append(i === 0 ? el("b", { text: `${id} ${signed(v)}` }) : `, ${id} ${signed(v)}`));
  } else if (L0.kind === "gp" && L0.acq && L0.acq.length === ids.length) {
    const i = ids.indexOf(L0.next);
    box.append(` · ${acqName || "acquisition"} ${i >= 0 && L0.acq[i] !== null ? L0.acq[i].toFixed(3) : "—"}` + (i >= 0 && L0.mu ? ` · μ ${signed(L0.mu[i])}` + (L0.sigma ? ` σ ${(+L0.sigma[i]).toFixed(2)}` : "") : ""));
    if (L0.length_scale) box.append(` · length scale ${(+L0.length_scale).toFixed(2)}`); if (L0.noise_level) box.append(` · noise ${(+L0.noise_level).toFixed(2)}`);
  }
  if (L0.health && L0.health.level !== "ok") {
    const col = L0.health.level === "degenerate" ? "#c0392b" : "#b7791f";
    const h = el("span", { class: "strong", style: { color: col, "margin-left": "8px" },
                           text: `⚠ fit ${L0.health.level}` });
    h.title = (L0.health.flags || []).join(" · ");
    box.append(h);
  }
}
function drawTiming(r) {
  const box = $("#ch-time"); box.innerHTML = "";
  if (!r.timing.length && !(r.motion || []).length) { box.append(el("div", { class: "empty", text: "no volumes yet" })); $("#ch-time-note").textContent = ""; return; }
  const W = 560, H = 170, L = 36, R = 540, tr = (r.run_config && r.run_config.tr) || +S.draft.modality.tr_in_seconds || 1;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const vols = [...r.timing.map(x => x[0]), ...(r.motion || []).map(x => x[0])].filter(v => v >= 0);
  const v0 = Math.min(...vols), v1 = Math.max(...vols);
  const x = v => L + (R - L) * (v1 === v0 ? 0 : (v - v0) / (v1 - v0));
  const tvals = r.timing.map(t => t[1]), ttop = Math.max(1.5 * tr, ...tvals, 0.1);
  const ty = v => 68 - v / ttop * 50;
  svg.append(text(L, 12, "preproc s", { class: "lab" }));
  svg.append(svgEl("line", { x1: L, x2: R, y1: ty(tr), y2: ty(tr), stroke: "var(--line-2)", "stroke-dasharray": "3 3" }), text(R, ty(tr) - 3, `TR ${tr.toFixed(1)}`, { "text-anchor": "end" }));
  svg.append(svgEl("line", { x1: L, x2: R, y1: ty(0), y2: ty(0), stroke: "var(--line)" }), text(L - 5, ty(0) + 3, "0", { "text-anchor": "end" }));
  if (r.timing.length) svg.append(svgEl("polyline", { points: r.timing.map(t => `${x(t[0])},${ty(Math.min(t[1], ttop))}`).join(" "), fill: "none", stroke: "var(--sig)", "stroke-width": 1.4 }));
  const mot = r.motion || [], mvals = mot.map(m => m[1]);
  const thr = r.motion_blocks && r.motion_blocks.threshold_mm !== null && r.motion_blocks.threshold_mm !== undefined ? r.motion_blocks.threshold_mm : (S.draft.run.motion_threshold_mm ?? null);
  const mtop = Math.max(thr ? 2 * thr : 0, ...mvals, 0.5);
  const my = v => 150 - v / mtop * 50;
  svg.append(text(L, 94, "fd mm", { class: "lab" }));
  if (thr) svg.append(svgEl("line", { x1: L, x2: R, y1: my(thr), y2: my(thr), stroke: "var(--amber)", "stroke-dasharray": "3 3" }), text(R, my(thr) - 3, `rule ${thr}`, { "text-anchor": "end" }));
  svg.append(svgEl("line", { x1: L, x2: R, y1: my(0), y2: my(0), stroke: "var(--line)" }), text(L - 5, my(0) + 3, "0", { "text-anchor": "end" }));
  if (mot.length) svg.append(svgEl("polyline", { points: mot.filter(m => m[0] >= 0).map(m => `${x(m[0])},${my(Math.min(m[1], mtop))}`).join(" "), fill: "none", stroke: "var(--amber)", "stroke-width": 1.4 }));
  svg.append(text(L, 165, `vol ${v0}`), text(R, 165, String(v1), { "text-anchor": "end" }));
  box.append(svg);
  const peak = mvals.length ? Math.max(...mvals) : null;
  $("#ch-time-note").textContent = (tvals.length ? `preproc median ${median(tvals).toFixed(2)} s` : "") + (peak !== null ? ` · motion peak ${peak.toFixed(2)} mm` : "");
}

// responses per block, scaled to what the task asked for (hits/targets or rate/expected rate)
function drawResponses(r, sp) {
  const panel = $("#resp-panel"), box = $("#ch-resp"), ft = $("#ch-resp-ft");
  const resp = r.responses || {};
  const blocks = Object.keys(resp).map(Number).sort((a, b) => a - b);
  const space = r.space || sp;
  const respTasks = space ? S.state.tasks.filter(t => t.responses && space.tasks.some(z => z.task === t.id)).length : 0;
  panel.hidden = !blocks.some(b => resp[b].kind && resp[b].kind !== "passive") && !respTasks; if (panel.hidden) return;
  box.innerHTML = ""; ft.innerHTML = "";
  if (!blocks.length) { box.append(el("div", { class: "empty", text: "no presses scored yet" })); $("#ch-resp-note").textContent = ""; return; }
  const kindOf = s => s.kind || (s.n_targets ? "targets" : "passive");
  const fastest = Math.max(0.001, ...blocks.map(b => resp[b].rate || 0));
  const val = s => {                 // [filled, outlined-on-top] as fractions of what was asked
    const k = kindOf(s);
    if (k === "targets") return s.n_targets ? [s.hits / s.n_targets, (s.false_alarms || 0) / s.n_targets] : [0, 0];
    if (k === "rate") return [s.rate == null ? 0 : s.expected_rate ? s.rate / s.expected_rate : s.rate / fastest, 0];
    return [0, 0];
  };
  const n = Math.max(r.sequence.length, blocks[blocks.length - 1]);
  const top = Math.max(1.25, ...blocks.map(b => { const v = val(resp[b]); return v[0] + v[1]; }));
  const W = 1140, H = 130, L = 44, R = 1120, base = 106, hgt = 88, step = (R - L) / Math.max(n, 1), bw = Math.max(4, Math.min(18, step * 0.5));   // full-width panel: twice the width of the half-width charts, same text size
  const x = b => L + step * (b - 0.5), y = v => base - Math.min(v, top) / top * hgt;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  svg.append(svgEl("line", { x1: L, x2: R, y1: y(0), y2: y(0), stroke: "var(--line-2)" }), text(L - 5, y(0) + 3, "0", { "text-anchor": "end" }));
  svg.append(svgEl("line", { x1: L, x2: R, y1: y(1), y2: y(1), stroke: "var(--line)", "stroke-dasharray": "2 3" }), text(L - 5, y(1) + 3, "asked", { "text-anchor": "end" }));
  for (const b of blocks) {
    const s = resp[b], k = kindOf(s), g = svgEl("g"), task = r.sequence[b - 1], [f, o] = val(s);
    const tip = k === "targets" ? `hits ${s.hits}/${s.n_targets} · ${s.false_alarms} press${s.false_alarms === 1 ? "" : "es"} with no target` + (s.mean_rt != null ? ` · RT ${s.mean_rt.toFixed(2)} s` : "") + (s.d_prime != null ? ` · d′ ${s.d_prime.toFixed(2)}` : "")
      : k === "rate" ? `${s.rate != null ? s.rate.toFixed(2) : "—"} taps/s` + (s.expected_rate ? ` against ${s.expected_rate} asked` : "") + ` · ${s.n_presses} presses`
      : s.unexpected_presses ? `${s.unexpected_presses} press${s.unexpected_presses === 1 ? "" : "es"} in a task that asks for none` : "no response asked · no presses";
    g.append(svgEl("title", {}, `block ${b} · ${task || s.task_id || ""} · ${tip}`));
    const fill = task ? colOf(task, space) : "var(--sig)";
    if (f > 0) g.append(svgEl("rect", { x: x(b) - bw / 2, y: y(f), width: bw, height: y(0) - y(f), rx: 2, fill }));
    if (o > 0) g.append(svgEl("rect", { x: x(b) - bw / 2 + 0.75, y: y(f + o) + 0.75, width: bw - 1.5, height: Math.max(1, y(f) - y(f + o) - 1.5), rx: 2, fill: "none", stroke: "var(--amber)", "stroke-width": 1.5 }));
    if (k === "rate" && !s.expected_rate && f > 0) g.append(text(x(b), y(f) - 4, s.rate.toFixed(1), { "text-anchor": "middle" }));
    if (k === "passive" && s.unexpected_presses) g.append(svgEl("circle", { cx: x(b), cy: y(0) - 6, r: 3.5, fill: "var(--amber)" }));
    if (f > top) g.append(text(x(b), y(top) - 3, "↑", { "text-anchor": "middle" }));
    g.append(svgEl("rect", { x: x(b) - step / 2, y: y(top) - 4, width: step, height: base - y(top) + 4, fill: "transparent" }));
    svg.append(g);
  }
  for (let b = 1; b <= n; b += Math.max(1, Math.ceil(n / 20))) svg.append(text(x(b), 122, String(b), { "text-anchor": "middle" }));
  box.append(svg);
  $("#ch-resp-note").textContent = `against what each task asked · ${blocks.length} blocks`;
  ft.append(el("span", { text: "target tasks: filled = targets hit, outlined = presses with no target · tapping: filled = rate against the rate asked · rest and checkerboards: empty, ● = pressed anyway · hover for numbers" }));
}

// log line
function logLine(s) {
  const log = $("#log"); const span = el("span", {}, el("b", { text: new Date().toTimeString().slice(0, 8) }), " " + s);
  log.insertBefore(span, log.querySelector(".fill"));
  while (log.children.length > 4) log.removeChild(log.firstChild);
}

// wiring
document.addEventListener("DOMContentLoaded", () => {
  boot().catch(e => { document.body.insertAdjacentHTML("afterbegin", `<pre class="err" style="padding:12px">${e.message}</pre>`); });
  $("#space-select").addEventListener("change", async e => { await loadSpace(e.target.value); S.draft.space = S.space.path; saveDraft(); renderTasks(); renderSpace(); renderStatus(); renderRunPage(); });
  for (const s of $$("#axes-seg span")) s.addEventListener("click", () => setAxes(+s.dataset.n));
  $("#ax-min").addEventListener("change", e => { S.axisMin = +e.target.value; drawScope(); renderTasks(); });
  $("#ax-max").addEventListener("change", e => { S.axisMax = +e.target.value; drawScope(); renderTasks(); });
  $("#b-distribute").addEventListener("click", distribute);
  $("#b-save-space").addEventListener("click", saveSpace);
  $("#task-filter").addEventListener("input", e => { S.taskFilter = e.target.value; renderTasks(); });
  for (const s of $$("#task-sort span")) s.addEventListener("click", () => { S.taskSort = s.dataset.v; for (const z of $$("#task-sort span")) z.classList.toggle("on", z === s); renderTasks(); });
  $("#b-rescan").addEventListener("click", async () => { S.state = await api("/api/state"); renderAll(); logLine("rescanned tasks/"); });
  $("#b-open").addEventListener("click", () => api("/api/open", { path: "tasks" }).catch(e => logLine(e.message)));
  $("#b-add").addEventListener("click", () => { $("#addform").hidden = !$("#addform").hidden; });
  $("#add-cancel").addEventListener("click", () => { $("#addform").hidden = true; });
  $("#addform").addEventListener("submit", async e => {
    e.preventDefault(); $("#add-err").textContent = "";
    try {
      const body = { id: $("#add-id").value.trim(), files: $("#add-files").value.split("\n").map(s => s.trim()).filter(Boolean), type: $("#add-type").value || null,
        duration: +$("#add-dur").value, isi: +$("#add-isi").value, instructions_duration: +$("#add-instr-dur").value, instructions: $("#add-instr").value };
      const r = await api("/api/task", body); logLine(`created ${r.folder}`); $("#addform").hidden = true;
      S.state = await api("/api/state"); renderAll();
    } catch (err) { $("#add-err").textContent = err.message; }
  });
  $("#b-reset").addEventListener("click", resetDefaults);
  for (const s of $$("#src-seg span")) s.addEventListener("click", () => { S.draft.modality.acquisition_source = s.dataset.v; saveDraft(); renderRunPage(); renderStatus(); });
  for (const id of ["#r-stim", "#r-isi", "#r-instr", "#r-tr", "#r-dummy", "#r-blocks", "#cfg-screen", "#config-name"]) $(id).addEventListener("change", readRunForm);
  $("#config-select").addEventListener("change", async e => {
    if (!e.target.value) return;
    const picked = e.target.value;
    try { const cfg = await api(`/api/config?name=${encodeURIComponent(e.target.value)}`); S.draft = { ...defaultDraft(S.state), ...cfg, _name: e.target.value.split("/").pop() };
      const sn = spaceNameOfPath(cfg.space); if (S.state.spaces.includes(sn)) { await loadSpace(sn); S.draft.space = S.space.path; } S.draft.agent.params = S.draft.agent.params || {}; S.draft.metric.params = S.draft.metric.params || {}; S.draftDirty = false; saveDraft(); renderAll(); logLine(`loaded ${picked.includes("/") ? "tasks/" + picked.replace("/", "/configs/") : "configs/" + picked}`); }
    catch (err) { $("#run-err").textContent = err.message; }
  });
  $("#b-save-config").addEventListener("click", saveConfig);
  $("#b-start").addEventListener("click", startRun);
  $("#b-stop").addEventListener("click", stopRun);
  $("#b-log").addEventListener("click", () => { S.logOpen = !S.logOpen; $("#term").hidden = !S.logOpen; $("#b-log").textContent = S.logOpen ? "log ▴" : "log ▾"; if (S.logOpen) $("#term").scrollTop = $("#term").scrollHeight; });
  $("#b-copy-log").addEventListener("click", copyLog);
  $("#b-save-log").addEventListener("click", saveLog);
  $("#results-select").addEventListener("change", pollResults);
  for (const s of $$("#live-seg span")) s.addEventListener("click", () => { S.live = s.dataset.v === "live"; renderLive(); if (S.live) pollResults(); });
});


// ================================================================
// Monitor mode: live (results folders) or replay (recorded episodes),
// one scrubber and one set of charts for both.
// ================================================================
S.mon = { mode: "live", index: null };   // index null = follow the newest block
S.replay = { runs: [], run: null, agent: { name: "gp", params: { acquisition: "ei" } },
             blocks: null, seed: 0, seq: null, baseline: null, playing: false, speed: 1, timer: null, lock: true,
             envKind: "recorded", envCurve: "peaked", envSpace: null, envValues: "" };

function monNBlocks() {
  return S.mon.mode === "replay" ? (S.replay.seq ? S.replay.seq.n_blocks : 0)
                                  : (S.results ? S.results.sequence.length : 0);
}
function monIndex() {
  const n = monNBlocks();
  return S.mon.index === null ? n : Math.max(0, Math.min(n, S.mon.index));
}

function livePayload(r, B) {
  B = Math.max(1, Math.min(r.sequence.length, B));
  const sequence = r.sequence.slice(0, B), metrics = r.metrics.slice(0, B);
  const agg = {};
  for (let i = 0; i < B; i++) { const t = sequence[i]; agg[t] = agg[t] || { n: 0, sum: 0 }; agg[t].n++; agg[t].sum += metrics[i] || 0; }
  const by_task = {}; for (const [t, v] of Object.entries(agg)) by_task[t] = { n: v.n, mean: v.sum / v.n };
  const dec = (r.decisions || {})[B];
  const healths = sequence.map((t, i) => { const d = (r.decisions || {})[i + 1]; return d && d.health ? d.health.level : null; });
  return { sequence, metrics, by_task, space: r.space || S.space, latest: dec || null, healths,
           run_config: r.run_config, motion: r.motion, motion_blocks: r.motion_blocks,
           responses: r.responses, timing: r.timing, n_volumes: r.n_volumes,
           running: r.running, started: r.started, block_seconds: r.block_seconds };
}

function replayPayload(B) {
  const seq = S.replay.seq; if (!seq || !seq.n_blocks) return null;
  B = Math.max(1, Math.min(seq.n_blocks, B || 0));
  const bl = seq.blocks.slice(0, B);
  const sequence = bl.map(b => b.task), metrics = bl.map(b => b.value);
  const agg = {}; bl.forEach(b => { agg[b.task] = agg[b.task] || { n: 0, sum: 0 }; agg[b.task].n++; agg[b.task].sum += b.value; });
  const by_task = {}; for (const [t, v] of Object.entries(agg)) by_task[t] = { n: v.n, mean: v.sum / v.n };
  const last = seq.blocks[B - 1];
  const healths = bl.map(b => (b.state && b.state.health ? b.state.health.level : null));
  return { sequence, metrics, by_task, space: seq.space, latest: last ? last.state : null, healths,
           run_config: { agent: seq.agent, metric: { name: "recorded (replay)" }, burn_in: seq.burn_in || [],
                         total_task_blocks: seq.n_blocks, tr: 1, n_dummy_seconds: 0 },
           motion: [], motion_blocks: null, responses: null, timing: [], n_volumes: B,
           running: false, started: null, block_seconds: null };
}

function monPayload() {
  const n = monNBlocks(); if (!n) return null;
  const B = monIndex();
  return S.mon.mode === "replay" ? replayPayload(B) : livePayload(S.results, B);
}

function baselineOf(p) {
  if (S.mon.mode !== "replay" || !S.replay.baseline) return null;
  const B = p.sequence.length;
  const bl = S.replay.baseline.blocks.slice(0, B);
  return { sequence: bl.map(b => b.task), metrics: bl.map(b => b.value) };
}

function renderMonitorCharts(r) {
  const p = monPayload(); if (!p || !p.space) return;
  const base = baselineOf(p);
  drawTaskChart(p, p.space, { baseline: base ? base.sequence : null });
  drawMetricChart(p, p.space, { baseline: base ? base.metrics : null });
  drawSpaceChart(p, p.space, {});
  renderDecision(p, {});
  if (S.mon.mode === "live" && r) { drawTiming(r); drawResponses(r, r.space || S.space); }
}

function renderTransport() {
  const n = monNBlocks(), replay = S.mon.mode === "replay";
  const sl = $("#rp-slider"); sl.max = Math.max(1, n); sl.value = monIndex(); sl.disabled = !n;
  const following = S.mon.index === null || S.mon.index >= n;
  $("#rp-pos").textContent = !n ? (replay ? "no episode computed" : "no data")
    : replay ? `episode · block ${monIndex()}/${n}`
    : `block ${monIndex()}/${n}` + (following ? " · following" : " · scrubbed");
  $("#rp-play").textContent = S.replay.playing ? "⏸" : "▶";
  $("#rp-play").style.display = replay ? "" : "none";
  $("#rp-step-back").style.display = replay ? "" : "none";
  $("#rp-step-fwd").style.display = replay ? "" : "none";
  $("#rp-speed").style.display = replay ? "" : "none";
  for (const s of $$("#rp-speed span")) s.classList.toggle("on", +s.dataset.v === S.replay.speed);
}

function renderReplaySelects() {
  const sel = $("#rp-run"); sel.innerHTML = "";
  for (const r of S.replay.runs) sel.append(el("option", { value: r.folder, text: `${r.folder} · ${r.n_blocks} blocks`, selected: S.replay.run === r.folder }));
  if (!S.replay.run && S.replay.runs.length) S.replay.run = S.replay.runs[0].folder;
  const asel = $("#rp-agent"); asel.innerHTML = "";
  for (const n of Object.keys(S.state.agents)) asel.append(el("option", { value: n, text: n, selected: S.replay.agent.name === n }));
  $("#rp-blocks").value = S.replay.blocks ?? "";
  $("#rp-seed").value = S.replay.seed;
  $("#rp-lock").classList.toggle("on", S.replay.lock);
  // environment selector
  $("#rp-env").value = S.replay.envKind;
  $("#rp-curve").value = S.replay.envCurve;
  $("#mon-replay-row").style.display = S.replay.envKind === "recorded" ? "" : "none";
  $("#mon-replay-curve").style.display = S.replay.envKind === "curve" ? "" : "none";
  const synthetic = S.replay.envKind !== "recorded";
  $("#rp-user-surface-row").hidden = !synthetic;
  if (synthetic) {
    const ssel = $("#rp-space"); ssel.innerHTML = "";
    ssel.append(el("option", { value: "paper", text: "paper space (5 tasks, 1-D)",
                               selected: S.replay.envSpace === null || S.replay.envSpace === "paper" }));
    for (const n of S.state.spaces) ssel.append(el("option", { value: n, text: n, selected: S.replay.envSpace === n }));
    $("#rp-values").style.display = S.replay.envKind === "user" ? "" : "none";
    $("#rp-values").value = S.replay.envValues;
  }
}

function renderReplayAgentParams() {
  const box = $("#rp-agent-params"); box.innerHTML = "";
  const spec = S.state.agents[S.replay.agent.name] ? S.state.agents[S.replay.agent.name].params : [];
  if (!spec.length) { box.append(pRow("parameters", null, el("div", { class: "ctl dim", text: "none" }))); return; }
  const set = (k, v) => { S.replay.agent.params[k] = v; renderReplayAgentParams(); };
  for (const p of spec) {
    const cur = S.replay.agent.params[p.name] ?? p.default;
    if (p.choices) {
      box.append(pRow(label(p.name), p.name, el("div", { class: "ctl" }, seg(p.choices.map(v => ({ v })), cur, v => set(p.name, v))), HINTS[p.name + ":" + (cur ?? "")] || HINTS[p.name] || ""));
    } else if (p.name === "sequence") {
      box.append(pRow(label(p.name), p.name, el("div", { class: "ctl dim", text: "the burn-in list, then the space order" })));
    } else {
      box.append(numericRow(p.name, cur, v => set(p.name, v), p.default));
    }
  }
}

function setMonMode(mode) {
  S.mon.mode = mode; S.mon.index = null;
  for (const s of $$("#mon-mode span")) s.classList.toggle("on", s.dataset.v === mode);
  const replay = mode === "replay";
  // the live refresh poller only exists in live mode (replay owns the block index)
  S.live = !replay; renderLive();
  $("#mon-live-row").style.display = replay ? "none" : "";
  $("#mon-live-row2").style.display = replay ? "none" : "";
  for (const id of ["mon-replay-row", "mon-replay-row2", "mon-replay-row5", "mon-replay-env", "mon-replay-curve"])
    $("#" + id).style.display = replay ? "" : "none";
  $("#rp-lock-wrap").style.display = replay ? "" : "none";
  $("#rp-transport-hd").innerHTML = replay
    ? `transport <span class="r dim small">move through the tested design's blocks · ▶ plays · slider scrubs · |◀ ▶| steps</span>`
    : `time <span class="r dim small">scrub the run's blocks · drag to the end to follow live</span>`;
  $("#mon-replay-settings").hidden = !replay;
  $("#readouts").style.display = replay ? "none" : "";
  $("#ch-time-panel").style.display = replay ? "none" : "";
  $("#resp-panel").style.display = replay ? "none" : "";
  if (replay) {
    if (!S.replay.runs.length) api("/api/replay/runs").then(rs => { S.replay.runs = rs; renderReplaySelects(); }).catch(() => {});
    renderReplaySelects(); renderReplayAgentParams();
    if (S.replay.seq) renderMonitorCharts(null);
  } else {
    if (S.results) { S.mon.index = S.results.sequence.length; renderMonitorCharts(S.results); } else pollResults();
  }
  renderTransport();
}

function stopReplayPlaying() { if (S.replay.timer) clearInterval(S.replay.timer); S.replay.timer = null; S.replay.playing = false; renderTransport(); }
function stepMon(d) { const n = monNBlocks(); if (!n) return; S.mon.index = Math.max(0, Math.min(n, monIndex() + d)); renderTransport(); renderMonitorCharts(S.results); }
function playReplay() {
  if (S.mon.mode !== "replay" || !S.replay.seq) return;
  if (S.replay.playing) { stopReplayPlaying(); return; }
  if (monIndex() >= S.replay.seq.n_blocks) S.mon.index = 0;
  S.replay.playing = true; renderTransport();
  const stepMs = Math.round(900 / S.replay.speed);
  S.replay.timer = setInterval(() => { if (monIndex() >= S.replay.seq.n_blocks) { stopReplayPlaying(); return; } stepMon(1); }, stepMs);
}
async function runReplay() {
  const burn = $("#rp-burnin").value.split(",").map(s => s.trim()).filter(Boolean);
  S.replay.blocks = $("#rp-blocks").value.trim() === "" ? null : +$("#rp-blocks").value;
  S.replay.seed = +$("#rp-seed").value || 0;
  let env;
  if (S.replay.envKind === "recorded") env = { kind: "recorded", run: S.replay.run };
  else if (S.replay.envKind === "curve") {
    env = { kind: "synthetic", curve: S.replay.envCurve };
    if (S.replay.envSpace && S.replay.envSpace !== "paper") env.space = S.replay.envSpace;
  }
  else {
    env = { kind: "synthetic", surface: "user",
            space: (S.replay.envSpace && S.replay.envSpace !== "paper")
                   ? S.replay.envSpace : "research/recorded_runs/paper_space.json" };
    const parts = $("#rp-values").value.split(",").map(s => s.trim()).filter(Boolean);
    const values = {}; let peak = null;
    for (const p of parts) {
      if (p.startsWith("peak:")) { const [t, h] = p.slice(5).split("=").map(s => s.trim()); peak = { task: t, height: +h }; }
      else { const [t, v] = p.split(":").map(s => s.trim()); values[t] = +v; }
    }
    if (peak) env.peak = peak; else if (Object.keys(values).length) env.values = values;
  }
  const body = { agent: S.replay.agent, burn_in: burn.length ? burn : null,
                 blocks: S.replay.blocks, seed: S.replay.seed, env };
  const btn = $("#rp-run-btn");
  btn.disabled = true; btn.textContent = "Testing…"; $("#mon-note").textContent = "testing the design…";
  try {
    const r = await api("/api/replay", body);
    if (S.replay.lock && S.replay.seq) S.replay.baseline = S.replay.seq;
    if (!S.replay.lock) S.replay.baseline = null;
    S.replay.seq = r; S.mon.index = r.n_blocks;
    stopReplayPlaying();
    $("#mon-note").textContent = `design tested · ${r.n_blocks} blocks · transport below: ▶ plays, slider scrubs, |◀ ▶| steps`;
    renderTransport(); renderMonitorCharts(null);
  } catch (e) {
    console.error("test design failed:", e);
    $("#mon-note").textContent = "⚠ " + e.message;
  } finally {
    btn.disabled = false; btn.textContent = "Test design";
  }
}

for (const s of $$("#mon-mode span")) s.addEventListener("click", () => setMonMode(s.dataset.v));
$("#rp-run").addEventListener("change", e => { S.replay.run = e.target.value; });
$("#rp-env").addEventListener("change", e => { S.replay.envKind = e.target.value; renderReplaySelects(); });
$("#rp-curve").addEventListener("change", e => { S.replay.envCurve = e.target.value; });
$("#rp-space").addEventListener("change", e => { S.replay.envSpace = e.target.value; });
$("#rp-values").addEventListener("change", e => { S.replay.envValues = e.target.value; });
$("#rp-agent").addEventListener("change", e => { S.replay.agent = { name: e.target.value, params: {} }; renderReplayAgentParams(); });
$("#rp-run-btn").addEventListener("click", runReplay);
$("#rp-play").addEventListener("click", playReplay);
$("#rp-step-back").addEventListener("click", () => stepMon(-1));
$("#rp-step-fwd").addEventListener("click", () => stepMon(1));
$("#rp-slider").addEventListener("input", e => { S.mon.index = +e.target.value; renderTransport(); renderMonitorCharts(S.results); });
$("#rp-lock").addEventListener("click", () => { S.replay.lock = !S.replay.lock; $("#rp-lock").classList.toggle("on", S.replay.lock); });
for (const s of $$("#rp-speed span")) s.addEventListener("click", () => { S.replay.speed = +s.dataset.v; renderTransport(); });
setMonMode("live");
