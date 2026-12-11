// RLX dashboard front-end. Plain JS, no build step, no dependencies.
//
// State flows one way: server messages update `state` and may start a
// transition in `motion`; `invalidate()` then asks for one animation frame.
// `frame()` is the only place that draws, and it stops asking for frames as
// soon as nothing is moving.

"use strict";

const $ = (id) => document.getElementById(id);

const ARROWS = [[0, -1], [1, 0], [0, 1], [-1, 0]]; // up, right, down, left as (dx, dy)
const KEYS = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3, w: 0, d: 1, s: 2, a: 3 };
const TILES = { ".": "free", "S": "start", "G": "goal", "#": "wall", "H": "hole", "C": "cliff" };
const MA_WINDOW = 50;

const FADE_MS = 230;     // colours between two sweeps
const STEP_MS = 165;     // the agent sliding one cell
const RING_MS = 650;     // the ring at the goal
const GLOW = 0.55;       // how much of the blurred frame is added back
const REF_CELL = 66;     // every size below is given for a cell this wide
const MAX_CELL = 72;
const LABEL_MIN_CELL = 40;
const CONVERGED = 1e-6;  // planning tolerance used by session.py

const state = {
  catalog: null,
  layout: [],
  V: null, Q: null, policy: null,
  trajectory: null,   // last training episode, drawn as a trail
  trail: [],          // cells the visible agent has already left
  agentState: null,   // agent position while animating or playing
  steps: 0,           // steps taken in play mode
  returns: [],        // learning curve (episodes or planning iterations)
  delta: Infinity,    // max |dV| of the last sweep
  algo: "",
  kind: "online",
  view: "V",
  mode: "idle",       // idle | training | watching | playing | editing
  stale: false,       // the server's agent was trained on another grid
  hud: ["", ""],      // [what is happening, count], drawn above the grid
  brush: "#",
  customLayout: null,
};

// Transitions in progress, null when there is none.
const motion = { fade: null, walk: null, slide: null, ring: null };
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

// ------------------------------------------------------------- socket
let ws;
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { $("conn").textContent = "connected"; $("conn").classList.add("ok"); };
  ws.onclose = () => {
    $("conn").textContent = "disconnected, retrying…"; $("conn").classList.remove("ok");
    setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
}
const send = (msg) => ws && ws.readyState === 1 && ws.send(JSON.stringify(msg));

function onMessage(m) {
  // The grid on screen is no longer the one the server's agent lives in.
  if (state.stale && ["episodes", "iteration", "done"].includes(m.type)) return;
  const training = state.mode === "training";

  switch (m.type) {
    case "started":
      clearAgentView();
      Object.assign(state, { layout: m.layout, V: m.V, Q: m.Q, policy: m.policy,
        kind: m.kind, algo: m.algo, mode: "training", stale: false });
      $("chart-title").textContent = m.kind === "planning"
        ? "Greedy-policy return per sweep (mean of 10 rollouts)" : "Return per episode";
      setStatus(`${m.algo}: training…`);
      setHud(m.algo, m.kind === "planning" ? "sweep 0" : "episode 0");
      retint();
      break;
    case "episodes":
      for (const r of m.returns) state.returns.push(r);
      Object.assign(state, { V: m.V, Q: m.Q, policy: m.policy });
      if (m.trajectory) state.trajectory = m.trajectory;
      setStatus(`episode ${state.returns.length} · last return ${fmt(m.returns.at(-1))}`);
      if (training) setHud(state.algo, `episode ${state.returns.length}`);
      retint(true);
      break;
    case "iteration":
      state.returns.push(m.eval_return ?? 0);
      Object.assign(state, { V: m.V, Q: m.Q, policy: m.policy, delta: m.delta });
      setStatus(`sweep ${m.iteration + 1} · max |ΔV| = ${m.delta.toExponential(2)}`);
      if (training) setHud(state.algo, `sweep ${m.iteration + 1}`);
      retint(true);
      break;
    case "done":
      setStatus(`${m.stopped ? "stopped" : "done"} after ${m.iterations || m.episodes} `
        + `${m.iterations ? "sweeps" : "episodes"}. Try "Watch greedy".`);
      if (training) {
        state.mode = "idle";
        setHud(m.stopped ? "stopped"
          : state.kind !== "planning" ? "training done"
          : state.delta < CONVERGED ? "policy found" : "sweep limit",
          m.iterations ? plural(m.iterations, "sweep") : plural(m.episodes, "episode"));
      }
      break;
    case "rollout":
      if (state.stale) setStatus("Train an agent on this environment first.");
      else watch(m);
      break;
    case "play":
      onPlay(m);
      break;
    case "error":
      if (training) { state.mode = "idle"; setHud(envName()); }
      setStatus(`⚠ ${m.message}`);
      break;
  }
  invalidate("grid", "chart");
}

function onPlay(m) {
  if (m.layout) { // the answer to play_reset
    stopMotion();
    const changed = m.layout.join("\n") !== state.layout.join("\n");
    Object.assign(state, { layout: m.layout, trail: [], steps: 0 });
    if (changed) retint();
  } else {
    state.trail.push(state.agentState);
    state.steps += 1;
    if (!reducedMotion.matches) {
      motion.slide = { from: state.agentState, to: m.state, start: performance.now() };
    }
  }
  state.agentState = m.state;
  setHud("playing", `step ${state.steps}`);
  setStatus(m.done ? `episode over, return ${fmt(m.ret)}. Press Play to restart.`
    : `playing: arrows/WASD · reward ${fmt(m.reward)} · return ${fmt(m.ret)}`);
  if (m.done) { state.mode = "idle"; episodeOver(m.state, state.steps); }
}

const fmt = (x) => (x == null ? "–" : Number(x).toFixed(2).replace(/\.00$/, ""));
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const setStatus = (t) => { $("status").textContent = t; };
const setHud = (left, right = "") => { state.hud = [left.toUpperCase(), right]; invalidate("grid"); };

// --------------------------------------------------------- side panel
async function init() {
  loadTheme();
  state.catalog = await (await fetch("/api/catalog")).json();

  for (const e of state.catalog.envs) $("env").add(new Option(e.label, e.id));
  $("env").add(new Option("Custom (draw your own)", "custom"));
  for (const a of state.catalog.algorithms) {
    const opt = new Option(`${a.name}${a.implemented ? "" : "  · to implement"}`, a.id);
    $("algo").add(opt);
  }
  $("algo").value = "value_iteration";

  for (const [ch, label] of Object.entries(TILES)) {
    const b = document.createElement("button");
    b.innerHTML = `<span class="swatch"></span>${label}`;
    b.dataset.tile = ch;
    b.onclick = () => { state.brush = ch; syncPalette(); };
    $("palette").append(b);
  }
  syncPalette();

  $("env").onchange = onEnvChange;
  $("algo").onchange = onAlgoChange;
  $("ed-rows").onchange = $("ed-cols").onchange = resizeCustom;
  $("speed").oninput = () => {
    $("speed-val").textContent = `${$("speed").value} ms`;
    send({ type: "speed", delay_ms: +$("speed").value });
  };
  $("train").onclick = startTraining;
  $("stop").onclick = () => send({ type: "stop" });
  $("watch").onclick = () => send({ type: "rollout" });
  $("play").onclick = () => { state.mode = "playing"; state.trajectory = null; send({ type: "play_reset", env: envConfig() }); };
  for (const b of $("view").querySelectorAll("button")) {
    b.onclick = () => {
      state.view = b.dataset.view;
      $("view").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      retint();
      invalidate("grid");
    };
  }
  $("show-policy").onchange = $("show-traj").onchange = () => invalidate("grid");
  document.addEventListener("keydown", onKey);
  setupPainting();
  watchSize();

  onEnvChange();
  onAlgoChange();
  connect();
}

function syncPalette() {
  for (const b of $("palette").children) b.classList.toggle("on", b.dataset.tile === state.brush);
}

const envName = () => ($("env").value === "custom" ? "editor" : $("env").selectedOptions[0].text);

function onEnvChange() {
  const id = $("env").value;
  const custom = id === "custom";
  $("editor").hidden = !custom;
  if (state.mode === "training") send({ type: "stop" }); // nobody is looking any more
  setStatus("");
  if (custom) {
    if (state.customLayout) showCustomLayout();
    else resizeCustom();
    $("env-desc").textContent = "Draw a grid. It needs at least one S. G and H end the episode, C sends you back to S.";
  } else {
    const env = state.catalog.envs.find((e) => e.id === id);
    clearAgentView();
    Object.assign(state, { layout: env.layout, mode: "idle", stale: true });
    setHud(env.label);
    $("env-desc").textContent = env.description;
  }
  invalidate("grid", "chart");
}

function showCustomLayout() {
  clearAgentView();
  Object.assign(state, { layout: state.customLayout, mode: "editing", stale: true });
  setHud("editor", `${state.layout.length} × ${state.layout[0].length}`);
  invalidate("grid", "chart");
}

function onAlgoChange() {
  const a = state.catalog.algorithms.find((x) => x.id === $("algo").value);
  $("algo-desc").textContent = `${a.reference} · ${a.kind === "planning" ? "uses the model P (planning)" : "learns from experience"}`
    + (a.implemented ? "" : " · stub: write it in rlx/algorithms, then come back!");
  $("params").innerHTML = "";
  for (const [k, v] of Object.entries(a.params)) {
    const l = document.createElement("label");
    l.innerHTML = `${k} <input type="number" step="any" data-param="${k}" value="${v}">`;
    $("params").append(l);
  }
  $("episodes").disabled = a.kind === "planning";
}

function clearAgentView() {
  stopMotion();
  Object.assign(state, { V: null, Q: null, policy: null, trajectory: null, trail: [],
    agentState: null, returns: [], delta: Infinity });
  retint();
}

function envConfig() {
  if ($("env").value !== "custom") return { id: $("env").value };
  const num = (id) => +$(id).value;
  return { custom: { layout: state.customLayout, step: num("ed-step"), goal: num("ed-goal"),
    hole: num("ed-hole"), cliff: num("ed-cliff"), slip: num("ed-slip"), max_steps: num("ed-max") } };
}

function startTraining() {
  const params = {};
  for (const input of $("params").querySelectorAll("input")) params[input.dataset.param] = +input.value;
  clearAgentView();
  state.stale = true; // until the server answers "started"
  invalidate("grid", "chart");
  send({ type: "start", env: envConfig(), algo: $("algo").value, params,
    episodes: +$("episodes").value, seed: +$("seed").value, delay_ms: +$("speed").value });
}

function onKey(e) {
  if (state.mode !== "playing" || !(e.key in KEYS)) return;
  e.preventDefault();
  send({ type: "play_step", action: KEYS[e.key] });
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

function setupPainting() {
  const canvas = $("grid");
  let down = false;
  const paint = (ev) => {
    if ($("env").value !== "custom" || state.mode === "training") return;
    const g = gridGeometry();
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

// ------------------------------------------------------ animation
const clamp01 = (t) => Math.max(0, Math.min(1, t));
const smooth = (t) => t * t * (3 - 2 * t);
const easeOut = (t) => 1 - (1 - t) ** 3;

const dirty = { grid: true, chart: true };
let frameId = 0;

function invalidate(...what) {
  for (const w of what) dirty[w] = true;
  frameId ||= requestAnimationFrame(frame);
}

function frame(now) {
  frameId = 0;
  if (!state.layout.length) return;
  const moving = advance(now);
  if (dirty.grid || moving) drawGrid(now);
  if (dirty.chart) drawChart();
  dirty.grid = dirty.chart = false;
  if (moving) invalidate();
}

/** Moves every transition to time `now`; true while something is still going. */
function advance(now) {
  const { fade, walk } = motion;
  if (fade) {
    const t = clamp01((now - fade.start) / FADE_MS), k = easeOut(t);
    for (let i = 0; i < shown.length; i++) shown[i] = fade.from[i] + (fade.to[i] - fade.from[i]) * k;
    if (t === 1) { motion.fade = null; dirty.grid = true; }
  }
  if (walk) {
    const i = Math.floor(Math.max(0, now - walk.start) / STEP_MS);
    if (i >= walk.states.length - 1) endWalk();
    else if (i !== walk.i) {
      walk.i = i;
      state.agentState = walk.states[i + 1];
      state.trail = walk.states.slice(0, i + 1);
      motion.slide = { from: walk.states[i], to: walk.states[i + 1], start: walk.start + i * STEP_MS };
      setHud("following the policy", `step ${i + 1}`);
    }
  }
  if (motion.slide && now - motion.slide.start >= STEP_MS) { motion.slide = null; dirty.grid = true; }
  if (motion.ring && now - motion.ring.start >= RING_MS) { motion.ring = null; dirty.grid = true; }
  return Boolean(motion.fade || motion.walk || motion.slide || motion.ring);
}

function stopMotion() {
  Object.assign(motion, { fade: null, walk: null, slide: null, ring: null });
}

/** Replays a greedy episode received from the server. */
function watch(m) {
  stopMotion();
  state.mode = "watching";
  state.trajectory = null;
  motion.walk = { states: m.states, ret: m.ret, start: performance.now(), i: -1 };
  if (reducedMotion.matches) endWalk(); // straight to the result
}

function endWalk() {
  const { states, ret } = motion.walk;
  motion.walk = motion.slide = null;
  state.trail = states.slice(0, -1);
  state.agentState = states.at(-1);
  if (state.mode === "watching") state.mode = "idle";
  setStatus(`greedy episode: return ${fmt(ret)}, ${plural(states.length - 1, "step")}`);
  episodeOver(state.agentState, states.length - 1);
}

function episodeOver(s, steps) {
  const tile = state.layout.join("")[s];
  setHud({ G: "goal", H: "fell in" }[tile] ?? "out of steps", plural(steps, "step"));
  if (tile === "G" && !reducedMotion.matches) {
    // In play mode the agent is still sliding in: wait for it.
    motion.ring = { state: s, start: performance.now() + (motion.slide ? STEP_MS : 0) };
  }
}

// ------------------------------------------------------------ colours
const C = {};       // name -> [r, g, b], read once from style.css
let MONO = "monospace";

function loadTheme() {
  const css = getComputedStyle(document.documentElement);
  for (const name of ["bg", "tile", "wall", "wall-edge", "text", "muted", "cyan", "magenta", "yellow",
    "violet", "value-high", "arrow", "pit", "shine", "agent-edge", "line"]) {
    C[name] = css.getPropertyValue(`--${name}`).split(",").map(Number);
  }
  MONO = css.getPropertyValue("--mono").trim();
}

const rgb = ([r, g, b], alpha = 1) => `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${alpha})`;
const mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);

/** x in [-1, 1]: magenta below zero, then dark -> violet -> cyan. */
function valueColor(x) {
  if (x <= 0) return mix(C.tile, C.magenta, Math.min(1, -x) * 0.8);
  const u = Math.min(1, x) ** 0.55;
  return mix(mix(C.tile, C.violet, Math.min(1, u * 2)), C["value-high"], Math.max(0, u * 2 - 1));
}

/** Maps raw values to the [-1, 1] that valueColor expects. Same rule as rlx/viz/style.py.
 *
 *  Mixed signs: divide by max |v|, so zero stays dark and negatives go magenta.
 *  One sign only: stretch [min, max] so the best value is cyan. The worst sits at
 *  LOW (violet), not at 0, which would look like a cell without a value. Positive
 *  values keep v / max as long as that already puts the worst one below LOW.
 */
const LOW = 0.2, EPS = 1e-9;
function valueScale(values) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const mixed = lo < -EPS && hi > EPS;
  let x;
  if (mixed) x = (v) => v / Math.max(-lo, hi);
  else if (!(lo < -EPS || hi > EPS)) x = () => 0; // all zero: nothing learnt yet
  else {
    const low = hi > EPS ? Math.min(LOW, Math.max(0, lo) / hi) : LOW;
    x = (v) => (hi - lo > EPS ? low + (1 - low) * (v - lo) / (hi - lo) : low);
  }
  return { lo, hi, mixed, x };
}

const isFree = (ch) => ch === "." || ch === "S";

// Colours on screen: `parts` RGB triples per cell (1 for V, 4 for Q).
let shown = null;
let parts = 0;

/** Recomputes the target colours; with `animate` they fade from what is on screen.
 *  A new target replaces the old one, so fast updates never queue up. */
function retint(animate = false) {
  const tiles = state.layout.join("");
  const values = state.view === "V" ? state.V : state.view === "Q" ? state.Q : null;
  motion.fade = null;
  parts = state.view === "Q" ? 4 : 1;
  if (!values || values.length !== tiles.length) { shown = null; setLegend(null); return; }

  const free = values.filter((_, s) => isFree(tiles[s]));
  const scale = valueScale(parts === 4 ? free.flat() : free);
  const to = new Float32Array(tiles.length * parts * 3);
  values.forEach((v, s) => {
    for (let a = 0; a < parts; a++) {
      to.set(mix(valueColor(scale.x(parts === 4 ? v[a] : v)), C.bg, 0.25), (s * parts + a) * 3);
    }
  });
  setLegend(scale);
  if (animate && !reducedMotion.matches && shown && shown.length === to.length) {
    motion.fade = { from: shown.slice(), to, start: performance.now() };
  } else shown = to;
  invalidate("grid");
}

const tint = (s, a = 0) => { const i = (s * parts + a) * 3; return [shown[i], shown[i + 1], shown[i + 2]]; };

function setLegend(scale) {
  const el = $("legend");
  if (!scale) { el.replaceChildren(); return; }
  const what = state.view === "V" ? "V(s)" : "each triangle = Q(s,a) for the action pointing that way";
  if (scale.lo === scale.hi) { el.textContent = `${what}: ${fmt(scale.lo)} everywhere`; return; }
  const rule = scale.mixed ? "magenta negative, cyan positive" : "violet worst, cyan best";
  const stops = Array.from({ length: 13 }, (_, i) =>
    rgb(valueColor(scale.x(scale.lo + (scale.hi - scale.lo) * i / 12))));
  const bar = document.createElement("span");
  bar.className = "scale";
  bar.style.background = `linear-gradient(90deg, ${stops})`;
  const num = (v) => Object.assign(document.createElement("b"), { textContent: fmt(v) });
  el.replaceChildren(num(scale.lo), bar, num(scale.hi), `${what}: ${rule}`);
}

// ----------------------------------------------------------- surfaces
// A canvas plus the small offscreen one its glow is computed on.
const surfaces = {};
function surface(id) {
  return surfaces[id] ??= { canvas: $(id), ctx: $(id).getContext("2d"), width: $(id).clientWidth,
    glow: document.createElement("canvas") };
}

function watchSize() {
  const sizes = new ResizeObserver(() => {
    for (const id of ["grid", "chart"]) {
      const s = surface(id), width = s.canvas.clientWidth;
      if (width !== s.width) { s.width = width; invalidate(id); }
    }
  });
  sizes.observe($("grid"));
  sizes.observe($("chart"));
  window.addEventListener("resize", () => invalidate("grid", "chart")); // zoom changes the dpr
}

/** Clears the canvas for a new drawing, resizing it only if the size changed. */
function begin(id, height) {
  const s = surface(id), dpr = window.devicePixelRatio || 1;
  const w = Math.round(s.width * dpr), h = Math.round(height * dpr);
  if (s.canvas.width !== w || s.canvas.height !== h) {
    s.canvas.width = w; s.canvas.height = h;
    s.canvas.style.height = `${height}px`;
    s.glow.width = Math.max(1, w >> 2); s.glow.height = Math.max(1, h >> 2);
  }
  s.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  s.ctx.clearRect(0, 0, s.width, height);
  return s.ctx;
}

/** Adds the glow: a quarter-size blurred copy of the whole frame, summed back once. */
function addGlow(id, blur) {
  const { canvas, ctx, glow } = surface(id);
  const g = glow.getContext("2d"), w = glow.width, h = glow.height;
  g.clearRect(0, 0, w, h);
  if ("filter" in g) {
    g.filter = `blur(${blur * (window.devicePixelRatio || 1)}px)`;
    g.drawImage(canvas, 0, 0, w, h);
  } else { // no canvas filters (Safari): shrink further, then stretch back
    g.drawImage(canvas, 0, 0, w / 6, h / 6);
    g.globalCompositeOperation = "copy";
    g.drawImage(glow, 0, 0, w / 6, h / 6, 0, 0, w, h);
    g.globalCompositeOperation = "source-over";
  }
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = GLOW;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(glow, 0, 0, canvas.width, canvas.height);
  ctx.restore();
}

// ------------------------------------------------------- drawing: grid
const HUD_H = 54, HUD_BASELINE = 36;

function gridGeometry() {
  const rows = state.layout.length, cols = state.layout[0].length;
  const w = surface("grid").width;
  const pad = w < 480 ? 6 : 20; // room for the glow
  const cell = Math.max(1, Math.floor(Math.min((w - 2 * pad) / cols, MAX_CELL)));
  return { rows, cols, cell, w, pad, x0: Math.floor((w - cell * cols) / 2), y0: HUD_H,
    h: HUD_H + cell * rows + Math.round(cell / 2) };
}

function drawGrid(now) {
  const g = gridGeometry();
  const { cell, cols, x0, y0 } = g;
  const ctx = begin("grid", g.h);
  const k = cell / REF_CELL;
  const gap = Math.max(1, Math.round(2 * k)), size = cell - 2 * gap;
  const tiles = state.layout.join("");
  const corner = (s) => [x0 + (s % cols) * cell, y0 + Math.floor(s / cols) * cell];
  const center = (s) => { const [x, y] = corner(s); return [x + cell / 2, y + cell / 2]; };
  const labels = state.view === "V" && shown && cell >= LABEL_MIN_CELL;

  for (let s = 0; s < tiles.length; s++) {
    const ch = tiles[s], [x, y] = corner(s).map((p) => p + gap);
    ctx.fillStyle = rgb(ch === "#" ? C.wall : ch === "C" ? C.pit
      : shown && parts === 1 && isFree(ch) ? tint(s) : C.tile);
    ctx.fillRect(x, y, size, size);
    if (ch === "#") {
      ctx.strokeStyle = rgb(C["wall-edge"]);
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, size - 1, size - 1);
    } else if (ch === "C") drawCliff(ctx, x, y, size, k);
    else if (shown && parts === 4 && isFree(ch)) drawQTriangles(ctx, x, y, size, s, gap);
    if (ch === "S") {
      ctx.strokeStyle = rgb(C.cyan);
      ctx.lineWidth = Math.max(1, 1.5 * k);
      ctx.strokeRect(x + 1, y + 1, size - 2, size - 2);
    }
  }

  if ($("show-policy").checked && state.policy && state.policy.length === tiles.length) {
    drawArrows(ctx, tiles, center, labels ? cell * 0.1 : 0, k);
  }

  for (let s = 0; s < tiles.length; s++) {
    if (tiles[s] === "G") drawGoal(ctx, ...center(s), k);
    if (tiles[s] === "H") drawHole(ctx, ...center(s), k);
  }

  if ($("show-traj").checked && state.trajectory) {
    ctx.globalAlpha = 0.7;
    drawTrail(ctx, state.trajectory, cols, center, k);
    ctx.globalAlpha = 1;
  }
  if (state.agentState != null && state.agentState < tiles.length) {
    const head = agentPosition(now, cols, center);
    drawTrail(ctx, [...state.trail, state.agentState], cols, center, k, head);
    drawAgent(ctx, ...head, k);
  }
  if (motion.ring && now >= motion.ring.start) {
    const t = clamp01((now - motion.ring.start) / RING_MS);
    ctx.strokeStyle = rgb(C.yellow, 1 - t);
    ctx.lineWidth = 4 * k;
    circle(ctx, ...center(motion.ring.state), (16 + 60 * easeOut(t)) * k);
    ctx.stroke();
  }

  drawHud(ctx, g);
  addGlow("grid", 4 * k);
  if (labels) { // after the glow, to stay crisp
    const trail = $("show-traj").checked && state.trajectory ? state.trajectory : [];
    drawLabels(ctx, tiles, corner, cell, new Set([...trail, ...state.trail]));
  }
}

function drawHud(ctx, { w, pad, cols, cell }) {
  const [left, right] = state.hud;
  const width = Math.max(cols * cell, Math.min(w - 2 * pad, 360));
  const x = Math.floor((w - width) / 2);
  let px = 17;
  const bold = () => `bold ${px}px ${MONO}`, plain = () => `${px - 2}px ${MONO}`;
  const measure = () => {
    ctx.font = bold();
    const a = ctx.measureText(left).width;
    ctx.font = plain();
    return a + ctx.measureText(right).width + 16;
  };
  while (px > 10 && measure() > width) px -= 1;
  ctx.font = bold(); ctx.fillStyle = rgb(C.text); ctx.textAlign = "left";
  ctx.fillText(left, x + 1, HUD_BASELINE);
  ctx.font = plain(); ctx.fillStyle = rgb(C.cyan); ctx.textAlign = "right";
  ctx.fillText(right, x + width - 1, HUD_BASELINE);
}

function drawLabels(ctx, tiles, corner, cell, crossed) {
  const px = Math.max(9, Math.round(cell / 6));
  ctx.font = `${px}px ${MONO}`;
  ctx.lineWidth = 4;
  ctx.lineJoin = "round";
  for (let s = 0; s < tiles.length; s++) {
    if (!isFree(tiles[s])) continue;
    const [x, y] = corner(s), text = fmt(state.V[s]), at = [x + cell / 2, y + cell - Math.round(cell / 11)];
    ctx.textAlign = "center";
    if (crossed.has(s)) { // lift the number off the trail
      ctx.strokeStyle = rgb(tint(s).map((v) => v * 1.3));
      ctx.strokeText(text, ...at);
    }
    ctx.fillStyle = readableOn(tint(s));
    ctx.fillText(text, ...at);
    if (tiles[s] === "S") { ctx.textAlign = "left"; ctx.fillText("S", x + cell / 9, y + cell / 9 + px * 0.8); }
  }
}

/** Light or dark text, whichever contrasts more with the (glowing) cell colour. */
function readableOn(color) {
  const [r, g, b] = color.map((v) => (Math.min(255, v * (1 + GLOW)) / 255) ** 2.2);
  return rgb(0.2126 * r + 0.7152 * g + 0.0722 * b > 0.21 ? C.bg : C.text);
}

function drawQTriangles(ctx, x, y, size, s, gap) {
  const mx = x + size / 2, my = y + size / 2;
  // action a's triangle sits on the cell edge it points to: up=top, right=right, ...
  const corners = [[x, y], [x + size, y], [x + size, y + size], [x, y + size]];
  for (let a = 0; a < 4; a++) {
    ctx.fillStyle = rgb(tint(s, a));
    ctx.beginPath();
    ctx.moveTo(mx, my); ctx.lineTo(...corners[a]); ctx.lineTo(...corners[(a + 1) % 4]);
    ctx.fill();
  }
  ctx.strokeStyle = rgb(C.bg);
  ctx.lineWidth = gap;
  ctx.beginPath();
  ctx.moveTo(x, y); ctx.lineTo(x + size, y + size);
  ctx.moveTo(x + size, y); ctx.lineTo(x, y + size);
  ctx.stroke();
}

/** Every greedy action, ties included. All arrows share one path per kind: two draw calls. */
function drawArrows(ctx, tiles, center, up, k) {
  const shafts = new Path2D(), heads = new Path2D();
  for (let s = 0; s < tiles.length; s++) {
    if (!isFree(tiles[s])) continue;
    const probs = state.policy[s], best = Math.max(...probs);
    const greedy = [0, 1, 2, 3].filter((a) => best - probs[a] <= 1e-6);
    if (greedy.length === 4) continue; // uniform: no preference to show
    const [mx, cy] = center(s), my = cy - up;
    // One arrow is centred on the cell; several start together from the middle.
    const one = greedy.length === 1;
    const tail = one ? -11 * k : 0, tip = (one ? 11 : 15) * k;
    const neck = tip - 7 * k, half = 6 * k;
    for (const a of greedy) {
      const [dx, dy] = ARROWS[a];
      shafts.moveTo(mx + dx * tail, my + dy * tail);
      shafts.lineTo(mx + dx * neck, my + dy * neck);
      heads.moveTo(mx + dx * tip, my + dy * tip);
      heads.lineTo(mx + dx * neck - dy * half, my + dy * neck + dx * half);
      heads.lineTo(mx + dx * neck + dy * half, my + dy * neck - dx * half);
      heads.closePath();
    }
  }
  ctx.strokeStyle = ctx.fillStyle = rgb(C.arrow);
  ctx.lineWidth = Math.max(1, 3 * k);
  ctx.lineCap = "butt";
  ctx.stroke(shafts);
  ctx.fill(heads);
}

function drawCliff(ctx, x, y, size, k) {
  ctx.save();
  ctx.beginPath(); ctx.rect(x, y, size, size); ctx.clip();
  ctx.strokeStyle = rgb(C.magenta, 0.6);
  ctx.lineWidth = Math.max(1, 2 * k);
  ctx.beginPath();
  const gap = Math.max(4, 11 * k);
  for (let d = gap / 2; d < 2 * size; d += gap) { ctx.moveTo(x + d, y); ctx.lineTo(x + d - size, y + size); }
  ctx.stroke();
  ctx.restore();
}

function circle(ctx, x, y, r) { ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); }

function drawGoal(ctx, x, y, k) {
  const r = 20 * k;
  ctx.fillStyle = rgb(C.yellow);
  ctx.beginPath();
  ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y);
  ctx.fill();
}

function drawHole(ctx, x, y, k) {
  circle(ctx, x, y, 18 * k); // the 4px border straddles the edge: 20px overall
  ctx.fillStyle = rgb(C.pit); ctx.fill();
  ctx.strokeStyle = rgb(C.magenta); ctx.lineWidth = 4 * k; ctx.stroke();
}

function drawAgent(ctx, x, y, k) {
  circle(ctx, x, y, 17 * k); ctx.fillStyle = rgb(C["agent-edge"]); ctx.fill();
  circle(ctx, x, y, 14 * k); ctx.fillStyle = rgb(C.yellow); ctx.fill();
  circle(ctx, x - 4 * k, y - 4 * k, 4 * k); ctx.fillStyle = rgb(C.shine); ctx.fill();
}

const adjacent = (a, b, cols) =>
  Math.abs(Math.floor(a / cols) - Math.floor(b / cols)) + Math.abs((a % cols) - (b % cols)) <= 1;

/** Where the agent is right now; a jump (the cliff sends it back to S) is never a slide. */
function agentPosition(now, cols, center) {
  const { slide } = motion;
  if (!slide || !adjacent(slide.from, slide.to, cols)) return center(state.agentState);
  const t = smooth(clamp01((now - slide.start) / STEP_MS));
  const [a, b] = [center(slide.from), center(slide.to)];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

/** Line through the visited cells, broken at jumps; `head` replaces the last point. */
function drawTrail(ctx, states, cols, center, k, head = center(states.at(-1))) {
  ctx.strokeStyle = rgb(C.yellow);
  ctx.lineWidth = Math.max(2, 4 * k);
  ctx.lineJoin = ctx.lineCap = "round";
  ctx.beginPath();
  states.forEach((s, i) => {
    const [x, y] = i === states.length - 1 ? head : center(s);
    if (i && adjacent(states[i - 1], s, cols)) ctx.lineTo(x, y); else ctx.moveTo(x, y);
  });
  ctx.stroke();
}

// ------------------------------------------------------ drawing: chart
function drawChart() {
  const h = 220, ctx = begin("chart", h), w = surface("chart").width;
  const data = state.returns;
  const pad = { l: 60, r: 14, t: 12, b: 28 };
  ctx.font = `11px ${MONO}`;
  ctx.fillStyle = rgb(C.muted);
  if (!data.length) { ctx.textAlign = "center"; ctx.fillText("Press Train to see the learning curve", w / 2, h / 2); return; }

  let lo = Infinity, hi = -Infinity;
  for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (lo === hi) { lo -= 1; hi += 1; }
  const n = Math.max(2, data.length);
  const X = (i) => pad.l + (i / (n - 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (h - pad.t - pad.b);

  const line = (values, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.beginPath();
    values.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.stroke();
  };
  let curve = data;
  if (state.kind !== "planning") {
    let sum = 0;
    curve = data.map((v, i) => { sum += v; if (i >= MA_WINDOW) sum -= data[i - MA_WINDOW]; return sum / Math.min(i + 1, MA_WINDOW); });
    line(data, rgb(C.cyan, 0.25), 1);
  }
  line(curve, rgb(C.cyan), 2);
  circle(ctx, X(curve.length - 1), Y(curve.at(-1)), 3);
  ctx.fillStyle = rgb(C.cyan);
  ctx.fill();
  addGlow("chart", 3);

  // Axes go on last, and behind, so that only the curve glows.
  ctx.strokeStyle = rgb(C.line);
  ctx.lineWidth = 1;
  ctx.globalCompositeOperation = "destination-over";
  for (let i = 0; i <= 4; i++) {
    const y = Math.round(Y(lo + ((hi - lo) * i) / 4)) + 0.5;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
  ctx.fillStyle = rgb(C.muted);
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4;
    ctx.fillText(fmt(v), pad.l - 8, Y(v) + 4);
  }
  ctx.textAlign = "center";
  ctx.fillText(plural(data.length, state.kind === "planning" ? "sweep" : "episode"), (w + pad.l) / 2, h - 6);
}

init();
