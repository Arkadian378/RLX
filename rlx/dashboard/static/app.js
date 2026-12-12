// RLX dashboard front-end: the side panel, the editor and the two panes.
// Plain JS, no build step, no dependencies. Grids and charts live in pane.js.

"use strict";

const KEYS = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3, w: 0, d: 1, s: 2, a: 3 };
const TILES = { ".": "free", "S": "start", "G": "goal", "#": "wall", "H": "hole", "C": "cliff" };

const state = { catalog: null, brush: "#", customLayout: null };

const pane = new Pane();       // the chosen algorithm, always there
const rival = new Pane("2");   // the one it is compared with, on its left
const comparing = () => $("compare").checked;

// --------------------------------------------------------- side panel
async function init() {
  state.catalog = await (await fetch("/api/catalog")).json();

  for (const e of state.catalog.envs) $("env").add(new Option(e.label, e.id));
  $("env").add(new Option("Custom (draw your own)", "custom"));
  for (const select of [$("algo"), $("algo2")]) {
    for (const a of state.catalog.algorithms) {
      select.add(new Option(`${a.name}${a.implemented ? "" : "  · to implement"}`, a.id));
    }
  }
  $("algo").value = "value_iteration";
  $("algo2").value = "random";

  for (const [ch, label] of Object.entries(TILES)) {
    const b = document.createElement("button");
    b.innerHTML = `<span class="swatch"></span>${label}`;
    b.dataset.tile = ch;
    b.onclick = () => { state.brush = ch; syncPalette(); };
    $("palette").append(b);
  }
  syncPalette();

  $("env").onchange = onEnvChange;
  $("algo").onchange = () => onAlgoChange(pane);
  $("algo2").onchange = () => onAlgoChange(rival);
  $("params").oninput = $("params2").oninput = () => { syncCaption(pane); syncCaption(rival); };
  $("compare").onchange = onCompareChange;
  $("ed-rows").onchange = $("ed-cols").onchange = resizeCustom;
  $("speed").oninput = () => {
    $("speed-val").textContent = `${$("speed").value} ms`;
    for (const p of visiblePanes()) p.send({ type: "speed", delay_ms: +$("speed").value });
  };
  $("train").onclick = () => visiblePanes().forEach(startTraining);
  $("stop").onclick = () => visiblePanes().forEach((p) => p.send({ type: "stop" }));
  $("watch").onclick = () => visiblePanes().forEach((p) => p.askWatch());
  $("crowd").onclick = releaseCrowds;
  $("play").onclick = () => { pane.mode = "playing"; pane.trajectory = null; pane.send({ type: "play_reset", env: envConfig() }); };
  for (const b of $("view").querySelectorAll("button")) {
    b.onclick = () => {
      board.view = b.dataset.view;
      $("view").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      for (const p of panes) { if (p.crowd) p.rest(); else p.retint(); }
    };
  }
  $("show-policy").onchange = $("show-traj").onchange = () => panes.forEach((p) => p.invalidate("grid"));
  document.addEventListener("keydown", onKey);
  for (const p of panes) setupPainting(p);

  onEnvChange();
  onAlgoChange(pane);
  onAlgoChange(rival);
  onCompareChange(); // the browser may restore the checkbox on reload
  pane.connect((linked) => {
    $("conn").textContent = linked ? "connected" : "disconnected, retrying…";
    $("conn").classList.toggle("ok", linked);
  });
}

function syncPalette() {
  for (const b of $("palette").children) b.classList.toggle("on", b.dataset.tile === state.brush);
}

const envName = () => ($("env").value === "custom" ? "editor" : $("env").selectedOptions[0].text);

function onEnvChange() {
  const id = $("env").value;
  const custom = id === "custom";
  $("editor").hidden = !custom;
  for (const p of panes) {
    if (p.mode === "training") p.send({ type: "stop" }); // nobody is looking any more
    p.setStatus("");
  }
  if (custom) {
    if (state.customLayout) showCustomLayout();
    else resizeCustom();
    $("env-desc").textContent = "Draw a grid. It needs at least one S. G and H end the episode, C sends you back to S.";
  } else {
    const env = state.catalog.envs.find((e) => e.id === id);
    showLayout(env.layout, env.label);
    $("env-desc").textContent = env.description;
  }
}

/** Puts an untrained grid on screen. */
function showLayout(layout, title, size = "") {
  setLayout(layout);
  for (const p of panes) {
    p.clear();
    Object.assign(p, { mode: "idle", stale: true });
    p.setHud(title, size);
    syncCaption(p);
  }
}

function showCustomLayout() {
  const rows = state.customLayout;
  showLayout(rows, "editor", `${rows.length} × ${rows[0].length}`);
}

// ---------------------------------------------------- the algorithms
/** The controls of a pane's algorithm. */
const controls = (p) => (p === pane
  ? { algo: $("algo"), desc: $("algo-desc"), params: $("params") }
  : { algo: $("algo2"), desc: $("algo2-desc"), params: $("params2") });

const chosen = (p) => state.catalog.algorithms.find((a) => a.id === controls(p).algo.value);

function chosenParams(p) {
  const params = {};
  for (const input of controls(p).params.querySelectorAll("input")) params[input.dataset.param] = +input.value;
  return params;
}

function onAlgoChange(p) {
  const a = chosen(p), { desc, params } = controls(p);
  desc.textContent = `${a.reference} · ${a.kind === "planning" ? "uses the model P (planning)" : "learns from experience"}`
    + (a.implemented ? "" : " · stub: write it in rlx/algorithms, then come back!");
  params.innerHTML = "";
  for (const [k, v] of Object.entries(a.params)) {
    const l = document.createElement("label");
    l.innerHTML = `${k} <input type="number" step="any" data-param="${k}" value="${v}">`;
    params.append(l);
  }
  syncEpisodes();
  syncCaption(p);
}

/** Only agents that learn from experience play training episodes. */
function syncEpisodes() {
  $("episodes").disabled = visiblePanes().every((p) => chosen(p).kind === "planning");
}

/**
 * Names the pane after its algorithm. A trained pane keeps the name of what it shows.
 * Only the parameters worth reading are listed: those changed from their default,
 * and, when both panes run the same algorithm, those in which the two differ.
 */
function syncCaption(p, force = false) {
  if (p.V && !force) return;
  const a = chosen(p), other = p === pane ? rival : pane;
  const twin = comparing() && chosen(other).id === a.id ? chosenParams(other) : {};
  const params = Object.entries(chosenParams(p))
    .filter(([k, v]) => v !== a.params[k] || (k in twin && v !== twin[k]))
    .map(([k, v]) => `${k} ${v}`);
  p.setCaption([a.name, ...params].join(" · "), a.id === "random" ? C.magenta : C.cyan);
}

function onCompareChange() {
  const on = comparing();
  $("rival").hidden = rival.el.hidden = !on;
  $("status2").hidden = !on;
  $("panes").classList.toggle("two", on);
  for (const p of panes) if (p.crowd || p.batch) p.rest(); // it was counting on the other one
  if (on && !rival.ws) rival.connect();
  if (!on) {
    rival.send({ type: "stop" });
    rival.clear();
    Object.assign(rival, { mode: "idle", stale: true });
    rival.setHud(envName());
    rival.statusEl.textContent = "";
    syncCaption(rival);
  }
  syncEpisodes();
  for (const p of visiblePanes()) p.invalidate("grid", "chart");
}

// -------------------------------------------------------------- running
function envConfig() {
  if ($("env").value !== "custom") return { id: $("env").value };
  const num = (id) => +$(id).value;
  return { custom: { layout: state.customLayout, step: num("ed-step"), goal: num("ed-goal"),
    hole: num("ed-hole"), cliff: num("ed-cliff"), slip: num("ed-slip"), max_steps: num("ed-max") } };
}

function startTraining(p) {
  p.clear();
  p.stale = true; // until the server answers "started"
  syncCaption(p, true);
  p.send({ type: "start", env: envConfig(), algo: controls(p).algo.value, params: chosenParams(p),
    episodes: +$("episodes").value, seed: +$("seed").value, delay_ms: +$("speed").value });
}

/** The same start for a crowd in every pane, so all of them have to be trained. */
function releaseCrowds() {
  const all = visiblePanes();
  const blocked = all.filter((p) => p.notReady());
  if (blocked.length) blocked.forEach((p) => p.setStatus(p.notReady()));
  else all.forEach((p) => p.askCrowd());
}

function onKey(e) {
  if (pane.mode !== "playing" || !(e.key in KEYS)) return;
  e.preventDefault();
  pane.send({ type: "play_step", action: KEYS[e.key] });
}

// --------------------------------------------------------- the editor
function resizeCustom() {
  const rows = Math.max(2, Math.min(16, +$("ed-rows").value));
  const cols = Math.max(2, Math.min(16, +$("ed-cols").value));
  const old = state.customLayout || [];
  state.customLayout = Array.from({ length: rows }, (_, r) =>
    Array.from({ length: cols }, (_, c) => (old[r] && old[r][c]) || ".").join(""));
  if (!old.length) { // a sensible starting map
    setCell(0, 0, "S"); setCell(rows - 1, cols - 1, "G");
  }
  if ($("env").value === "custom") showCustomLayout();
}

function setCell(r, c, ch) {
  const row = state.customLayout[r];
  state.customLayout[r] = row.slice(0, c) + ch + row.slice(c + 1);
}

function setupPainting(p) {
  const { canvas } = p.grid;
  let down = false;
  const paint = (ev) => {
    if ($("env").value !== "custom" || panes.some((x) => x.mode === "training")) return;
    const g = p.geometry();
    const rect = canvas.getBoundingClientRect();
    const c = Math.floor((ev.clientX - rect.left - g.x0) / g.cell);
    const r = Math.floor((ev.clientY - rect.top - g.y0) / g.cell);
    if (r < 0 || c < 0 || r >= g.rows || c >= g.cols) return;
    if (state.customLayout[r][c] === state.brush) return;
    setCell(r, c, state.brush);
    showCustomLayout(); // on screen at the next frame: tiles never fade
  };
  canvas.addEventListener("pointerdown", (e) => { down = true; paint(e); });
  canvas.addEventListener("pointermove", (e) => down && paint(e));
  window.addEventListener("pointerup", () => { down = false; });
}

init();
