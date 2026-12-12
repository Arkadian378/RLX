// One pane of the dashboard: a grid world, its legend and its learning curve.
// The page has one, or two side by side when comparing algorithms. Each pane has
// its own WebSocket, which on the server means its own environment and agent.
//
// State flows one way: server messages update a pane and may start a transition
// in `motion`; `invalidate()` then asks for one animation frame. `frame()` is the
// only place that draws, and it stops asking for frames once nothing is moving.

"use strict";

const $ = (id) => document.getElementById(id);

const ARROWS = [[0, -1], [1, 0], [0, 1], [-1, 0]]; // up, right, down, left as (dx, dy)
const MA_WINDOW = 50;

const FADE_MS = 230;     // colours between two sweeps
const STEP_MS = 165;     // the agent sliding one cell
const RING_MS = 650;     // the ring at the goal
const GLOW = 0.55;       // how much of the blurred frame is added back
const REF_CELL = 66;     // every size below is given for a cell this wide
const MAX_CELL = 72;
const LABEL_MIN_CELL = 40;
const HUD_H = 54, HUD_BASELINE = 36;
const CONVERGED = 1e-6;  // planning tolerance used by session.py

const CROWD = 100;           // agents released together
const CROWD_STEP_MS = 100;   // per move...
const CROWD_MAX_MS = 20000;  // ...or faster, to show the longest episode in this time
// Only for drawing: spreads the agents over their cell so that they can all be seen.
const SPREAD = Array.from({ length: CROWD }, () => [0.6 * (Math.random() - 0.5), 0.6 * (Math.random() - 0.5)]);

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

// What every pane shows: the same grid, in the same way.
const board = { layout: [], tiles: "", view: "V" };
function setLayout(layout) { Object.assign(board, { layout, tiles: layout.join("") }); }

const panes = [];
const visiblePanes = () => panes.filter((p) => !p.el.hidden);

const fmt = (x) => (x == null ? "–" : Number(x).toFixed(2).replace(/\.00$/, ""));
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const clamp01 = (t) => Math.max(0, Math.min(1, t));
const smooth = (t) => t * t * (3 - 2 * t);
const easeOut = (t) => 1 - (1 - t) ** 3;
const isFree = (ch) => ch === "." || ch === "S";
const adjacent = (a, b, cols) =>
  Math.abs(Math.floor(a / cols) - Math.floor(b / cols)) + Math.abs((a % cols) - (b % cols)) <= 1;

// ------------------------------------------------------------ colours
const C = {}; // name -> [r, g, b], read once from style.css
let MONO = "monospace";

(function loadTheme() {
  const css = getComputedStyle(document.documentElement);
  for (const name of ["bg", "tile", "wall", "wall-edge", "text", "muted", "cyan", "magenta", "yellow",
    "violet", "value-high", "arrow", "pit", "shine", "agent-edge", "line"]) {
    C[name] = css.getPropertyValue(`--${name}`).split(",").map(Number);
  }
  MONO = css.getPropertyValue("--mono").trim();
})();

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

/** Light or dark text, whichever contrasts more with the (glowing) cell colour. */
function readableOn(color) {
  const [r, g, b] = color.map((v) => (Math.min(255, v * (1 + GLOW)) / 255) ** 2.2);
  return rgb(0.2126 * r + 0.7152 * g + 0.0722 * b > 0.21 ? C.bg : C.text);
}

// ----------------------------------------------------------- surfaces
/** A canvas plus the small offscreen one its glow is computed on. */
class Surface {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.glow = document.createElement("canvas");
    this.width = canvas.clientWidth; // kept up to date by the pane's ResizeObserver
  }

  /** Clears the canvas for a new drawing, resizing it only if the size changed. */
  begin(height) {
    const { canvas, ctx, glow } = this, dpr = window.devicePixelRatio || 1;
    const w = Math.round(this.width * dpr), h = Math.round(height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
      canvas.style.height = `${height}px`;
      glow.width = Math.max(1, w >> 2); glow.height = Math.max(1, h >> 2);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, height);
    return ctx;
  }

  /** Adds the glow: a quarter-size blurred copy of the whole frame, summed back once. */
  addGlow(blur) {
    const { canvas, ctx, glow } = this;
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
}

// --------------------------------------------------------- frame loop
let frameId = 0;
function wake() { frameId ||= requestAnimationFrame(frame); }

function frame(now) {
  frameId = 0;
  let moving = false;
  for (const p of visiblePanes()) if (p.update(now)) moving = true;
  if (moving) wake();
}

// ---------------------------------------------------------------- pane
class Pane {
  /** `suffix` is what this pane's element ids end with. */
  constructor(suffix = "") {
    this.el = $(`pane${suffix}`);
    this.captionEl = $(`caption${suffix}`);
    this.statusEl = $(`status${suffix}`);
    this.legendEl = $(`legend${suffix}`);
    this.chartTitleEl = $(`chart-title${suffix}`);
    this.grid = new Surface($(`grid${suffix}`));
    this.chart = new Surface($(`chart${suffix}`));

    this.mode = "idle";   // idle | training | watching | playing
    this.stale = true;    // the server's agent, if any, does not live in the grid on screen
    this.caption = "";    // the algorithm, named above the grid when comparing
    this.color = C.cyan;  // of the caption and of the crowd
    this.algo = "";
    this.kind = "online";
    this.unit = "episode";  // what one point of the chart is: episode, sweep, iteration
    this.hud = ["", ""];  // [what is happening, count], drawn above the grid
    this.steps = 0;       // taken in play mode
    this.asked = [];      // what each rollout still to come is for: "watch", or the batch it joins
    this.dirty = { grid: true, chart: true };
    // Transitions in progress, null when there is none.
    this.motion = { fade: null, walk: null, slide: null, ring: null };
    // Colours on screen: `parts` RGB triples per cell (1 for V, 4 for Q).
    this.shown = null;
    this.parts = 0;
    panes.push(this);
    this.clear();

    const sizes = new ResizeObserver(() => {
      for (const id of ["grid", "chart"]) {
        const s = this[id], width = s.canvas.clientWidth;
        if (width !== s.width) { s.width = width; this.invalidate(id); }
      }
    });
    sizes.observe(this.grid.canvas);
    sizes.observe(this.chart.canvas);
    window.addEventListener("resize", () => this.invalidate("grid", "chart")); // zoom changes the dpr
  }

  // ---------------------------------------------------------- socket
  connect(onLink = () => {}) {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    this.ws = ws;
    ws.onopen = () => { this.asked = []; this.batch = null; onLink(true); };
    ws.onclose = () => { onLink(false); setTimeout(() => this.connect(onLink), 1000); };
    ws.onmessage = (ev) => this.onMessage(JSON.parse(ev.data));
  }

  send(msg) {
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  onMessage(m) {
    if (this.stale && ["episodes", "iteration", "done"].includes(m.type)) return;
    const training = this.mode === "training";

    switch (m.type) {
      case "started":
        setLayout(m.layout);
        this.clear();
        Object.assign(this, { V: m.V, Q: m.Q, policy: m.policy, kind: m.kind, algo: m.algo,
          unit: m.unit, mode: "training", stale: false });
        this.chartTitleEl.textContent = m.kind === "planning"
          ? `Greedy-policy return per ${m.unit} (mean of 10 rollouts)` : "Return per episode";
        this.setStatus(`${m.algo}: training…`);
        this.setHud(m.algo, `${m.unit} 0`);
        this.retint();
        break;
      case "episodes":
        for (const r of m.returns) this.returns.push(r);
        Object.assign(this, { V: m.V, Q: m.Q, policy: m.policy });
        if (m.trajectory) this.trajectory = m.trajectory;
        this.setStatus(`episode ${this.returns.length} · last return ${fmt(m.returns.at(-1))}`);
        if (training) this.setHud(this.algo, `episode ${this.returns.length}`);
        this.retint(true);
        break;
      case "iteration":
        this.returns.push(m.eval_return ?? 0);
        Object.assign(this, { V: m.V, Q: m.Q, policy: m.policy, delta: m.delta });
        this.setStatus(`${this.unit} ${m.iteration + 1} · max |ΔV| = ${m.delta.toExponential(2)}`);
        if (training) this.setHud(this.algo, `${this.unit} ${m.iteration + 1}`);
        this.retint(true);
        break;
      case "done":
        this.setStatus(`${m.stopped ? "stopped" : "done"} after `
          + `${m.iterations ? plural(m.iterations, this.unit) : plural(m.episodes, "episode")}. Try "Watch greedy".`);
        if (training) {
          this.mode = "idle";
          this.setHud(m.stopped ? "stopped"
            : this.kind !== "planning" ? "training done"
            : this.delta < CONVERGED ? "policy found" : `${this.unit} limit`,
            m.iterations ? plural(m.iterations, this.unit) : plural(m.episodes, "episode"));
        }
        break;
      case "rollout":
        this.onRollout(m);
        break;
      case "play":
        this.onPlay(m);
        break;
      case "error":
        this.asked = [];
        this.batch = null;
        if (training) { this.mode = "idle"; this.setHud(envName()); }
        this.setStatus(`⚠ ${m.message}`);
        break;
    }
    this.invalidate("grid");
    for (const p of visiblePanes()) p.invalidate("chart"); // they share the vertical scale
  }

  onPlay(m) {
    if (m.layout) { // the answer to play_reset
      setLayout(m.layout);
      this.rest();
      Object.assign(this, { mode: "playing", trail: [], steps: 0 });
    } else {
      this.trail.push(this.agentState);
      this.steps += 1;
      if (!reducedMotion.matches) {
        this.motion.slide = { from: this.agentState, to: m.state, start: performance.now() };
      }
    }
    this.agentState = m.state;
    this.setHud("playing", `step ${this.steps}`);
    this.setStatus(m.done ? `episode over, return ${fmt(m.ret)}. Press Play to restart.`
      : `playing: arrows/WASD · reward ${fmt(m.reward)} · return ${fmt(m.ret)}`);
    if (m.done) { this.mode = "idle"; this.episodeOver(m.state, this.steps); }
  }

  // ------------------------------------------------------------ state
  /** Forgets the agent and everything it did. */
  clear() {
    Object.assign(this, { V: null, Q: null, policy: null, returns: [], delta: Infinity,
      trajectory: null, // last training episode, drawn as a trail
      trail: [],        // cells the visible agent has already left
      agentState: null });
    this.rest();
    this.invalidate("grid", "chart");
  }

  /** Stops whatever is moving and goes back to showing the values. */
  rest() {
    Object.assign(this.motion, { fade: null, walk: null, slide: null, ring: null });
    this.crowd = this.batch = null;
    if (this.mode === "watching") this.mode = "idle";
    this.retint();
  }

  /** Why this pane cannot show a trained agent right now, or "" if it can. */
  notReady() {
    if (this.mode === "training") return "Wait for training to finish (or stop it).";
    return this.stale || !this.policy ? "Train an agent on this environment first." : "";
  }

  setStatus(text) {
    const name = text && visiblePanes().length > 1 ? `${this.caption}: ` : "";
    this.statusEl.textContent = name + text;
  }

  setHud(left, right = "") {
    this.hud = [left.toUpperCase(), right];
    this.invalidate("grid");
  }

  setCaption(text, color) {
    Object.assign(this, { caption: text, color });
    this.captionEl.textContent = text;
    this.captionEl.style.color = rgb(color);
  }

  // -------------------------------------------------------- rollouts
  /** Asks the server for one greedy episode to replay. */
  askWatch() {
    const problem = this.notReady();
    if (problem) this.setStatus(problem);
    else if (this.send({ type: "rollout" })) this.asked.push("watch");
  }

  /** Asks for CROWD greedy episodes; they start once every pane has received all of its own. */
  askCrowd() {
    this.rest();
    const batch = [];
    for (let i = 0; i < CROWD; i++) if (this.send({ type: "rollout" })) this.asked.push(batch);
    this.batch = batch;
    this.setStatus(`running ${CROWD} agents…`);
  }

  onRollout(m) {
    const reason = this.asked.shift();
    if (this.stale) return;
    if (reason === "watch") this.watch(m);
    else if (reason && reason === this.batch) { // else: that crowd was called off
      this.batch.push(m);
      if (this.batch.length === CROWD) startCrowds();
    }
  }

  /** Replays a greedy episode received from the server. */
  watch(m) {
    this.rest();
    this.mode = "watching";
    this.trajectory = null;
    this.motion.walk = { states: m.states, ret: m.ret, start: performance.now(), i: -1 };
    if (reducedMotion.matches) this.endWalk(); // straight to the result
  }

  endWalk() {
    const { states, ret } = this.motion.walk;
    this.motion.walk = this.motion.slide = null;
    this.trail = states.slice(0, -1);
    this.agentState = states.at(-1);
    if (this.mode === "watching") this.mode = "idle";
    this.setStatus(`greedy episode: return ${fmt(ret)}, ${plural(states.length - 1, "step")}`);
    this.episodeOver(this.agentState, states.length - 1);
  }

  episodeOver(s, steps) {
    const tile = board.tiles[s];
    this.setHud({ G: "goal", H: "fell in" }[tile] ?? "out of steps", plural(steps, "step"));
    if (tile === "G" && !reducedMotion.matches) {
      // In play mode the agent is still sliding in: wait for it.
      this.motion.ring = { state: s, start: performance.now() + (this.motion.slide ? STEP_MS : 0) };
    }
  }

  /** The score of the crowd, counted at the step on screen. */
  showScore() {
    const { runs, step, clock } = this.crowd;
    const over = runs.filter((r) => r.states.length - 1 <= step);
    const count = (tile) => over.filter((r) => board.tiles[r.states.at(-1)] === tile).length;
    const reached = count("G"), fell = count("H");
    const items = [[`${reached} reached the goal`, reached ? "gold" : ""]];
    if (board.tiles.includes("H")) items.push([`${fell} fell in`, fell ? "bad" : ""]);
    if (step === clock.steps) {
      const late = runs.length - reached - fell;
      if (late) items.push([`${late} ran out of steps`, ""]);
      items.push([`mean return ${fmt(runs.reduce((sum, r) => sum + r.ret, 0) / runs.length)}`, ""]);
    }
    this.legendEl.replaceChildren(...items.flatMap(([textContent, className]) =>
      [Object.assign(document.createElement("span"), { textContent, className: `score ${className}` }), " "]));
  }

  // --------------------------------------------------------- colours
  /** Recomputes the target colours; with `animate` they fade from what is on screen.
   *  A new target replaces the old one, so fast updates never queue up. */
  retint(animate = false) {
    const { tiles, view } = board;
    const values = view === "V" ? this.V : view === "Q" ? this.Q : null;
    this.motion.fade = null;
    this.parts = view === "Q" ? 4 : 1;
    this.invalidate("grid");
    if (!values || values.length !== tiles.length) { this.shown = null; this.setLegend(null); return; }

    const free = values.filter((_, s) => isFree(tiles[s]));
    const scale = valueScale(this.parts === 4 ? free.flat() : free);
    const to = new Float32Array(tiles.length * this.parts * 3);
    values.forEach((v, s) => {
      for (let a = 0; a < this.parts; a++) {
        const x = scale.x(this.parts === 4 ? v[a] : v);
        to.set(mix(valueColor(x), C.bg, 0.25), (s * this.parts + a) * 3);
      }
    });
    this.setLegend(scale);
    if (animate && !reducedMotion.matches && this.shown?.length === to.length) {
      this.motion.fade = { from: this.shown.slice(), to, start: performance.now() };
    } else this.shown = to;
  }

  tint(s, a = 0) {
    const i = (s * this.parts + a) * 3;
    return [this.shown[i], this.shown[i + 1], this.shown[i + 2]];
  }

  setLegend(scale) {
    const el = this.legendEl;
    if (!scale) { el.replaceChildren(); return; }
    const what = board.view === "V" ? "V(s)" : "each triangle = Q(s,a) for the action pointing that way";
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

  // ------------------------------------------------------- animation
  invalidate(...what) {
    for (const w of what) this.dirty[w] = true;
    wake();
  }

  /** Draws what needs drawing at time `now`; true if another frame is needed after it. */
  update(now) {
    if (!board.layout.length || !this.grid.width) return false;
    const moving = this.advance(now);
    if (this.dirty.grid || moving) this.drawGrid(now);
    if (this.dirty.chart) this.drawChart();
    this.dirty = { grid: false, chart: false };
    return moving;
  }

  /** Moves every transition to time `now`; true while something is still going. */
  advance(now) {
    const { motion, shown, crowd } = this, { fade, walk } = motion;
    if (fade) {
      const t = clamp01((now - fade.start) / FADE_MS), k = easeOut(t);
      for (let i = 0; i < shown.length; i++) shown[i] = fade.from[i] + (fade.to[i] - fade.from[i]) * k;
      if (t === 1) { motion.fade = null; this.dirty.grid = true; }
    }
    if (walk) {
      const i = Math.floor(Math.max(0, now - walk.start) / STEP_MS);
      if (i >= walk.states.length - 1) this.endWalk();
      else if (i !== walk.i) {
        walk.i = i;
        this.agentState = walk.states[i + 1];
        this.trail = walk.states.slice(0, i + 1);
        motion.slide = { from: walk.states[i], to: walk.states[i + 1], start: walk.start + i * STEP_MS };
        this.setHud("following the policy", `step ${i + 1}`);
      }
    }
    if (motion.slide && now - motion.slide.start >= STEP_MS) { motion.slide = null; this.dirty.grid = true; }
    if (motion.ring && now - motion.ring.start >= RING_MS) { motion.ring = null; this.dirty.grid = true; }
    if (crowd) {
      const { start, stepMs, steps } = crowd.clock;
      const step = Math.min(steps, Math.floor(Math.max(0, now - start) / stepMs));
      if (step !== crowd.step) {
        crowd.step = step;
        this.setHud(`${CROWD} agents`, `step ${step}`);
        this.showScore();
      }
    }
    return Boolean(motion.fade || motion.walk || motion.slide || motion.ring
      || (crowd && crowd.step < crowd.clock.steps));
  }

  /** Where the agent is right now; a jump (the cliff sends it back to S) is never a slide. */
  agentPosition(now, cols, center) {
    const { slide } = this.motion;
    if (!slide || !adjacent(slide.from, slide.to, cols)) return center(this.agentState);
    const t = smooth(clamp01((now - slide.start) / STEP_MS));
    const [a, b] = [center(slide.from), center(slide.to)];
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  }

  // --------------------------------------------------- drawing: grid
  geometry() {
    const rows = board.layout.length, cols = board.layout[0].length;
    const w = this.grid.width;
    const pad = w < 360 ? 6 : w < 480 ? 14 : 20; // room for the glow
    const cell = Math.max(1, Math.floor(Math.min((w - 2 * pad) / cols, MAX_CELL)));
    return { rows, cols, cell, w, pad, x0: Math.floor((w - cell * cols) / 2), y0: HUD_H,
      h: HUD_H + cell * rows + Math.round(cell / 2) };
  }

  drawGrid(now) {
    const g = this.geometry();
    const { cell, cols, x0, y0 } = g;
    const ctx = this.grid.begin(g.h);
    const k = cell / REF_CELL;
    const gap = Math.max(1, Math.round(2 * k)), size = cell - 2 * gap;
    const { tiles } = board, { crowd } = this;
    // A crowd has the grid for itself: no values, arrows or trails under it.
    const shown = crowd ? null : this.shown;
    const corner = (s) => [x0 + (s % cols) * cell, y0 + Math.floor(s / cols) * cell];
    const center = (s) => { const [x, y] = corner(s); return [x + cell / 2, y + cell / 2]; };
    const labels = board.view === "V" && shown && cell >= LABEL_MIN_CELL;

    for (let s = 0; s < tiles.length; s++) {
      const ch = tiles[s], [x, y] = corner(s).map((p) => p + gap);
      if (crowd && (ch === "G" || ch === "H")) { drawBox(ctx, ch, x, y, size, k); continue; }
      ctx.fillStyle = rgb(ch === "#" ? C.wall : ch === "C" ? C.pit
        : shown && this.parts === 1 && isFree(ch) ? this.tint(s) : C.tile);
      ctx.fillRect(x, y, size, size);
      if (ch === "#") {
        ctx.strokeStyle = rgb(C["wall-edge"]);
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, size - 1, size - 1);
      } else if (ch === "C") drawCliff(ctx, x, y, size, k);
      else if (shown && this.parts === 4 && isFree(ch)) this.drawQTriangles(ctx, x, y, size, s, gap);
      if (ch === "S") {
        ctx.strokeStyle = rgb(C.cyan);
        ctx.lineWidth = Math.max(1, 1.5 * k);
        ctx.strokeRect(x + 1, y + 1, size - 2, size - 2);
      }
    }

    if (crowd) this.drawCrowd(ctx, now, center, cell);
    else {
      this.drawPolicy(ctx, center, labels ? cell * 0.1 : 0, k);
      for (let s = 0; s < tiles.length; s++) {
        if (tiles[s] === "G") drawGoal(ctx, ...center(s), k);
        if (tiles[s] === "H") drawHole(ctx, ...center(s), k);
      }
      this.drawAgent(ctx, now, cols, center, k);
    }

    this.drawHud(ctx, g);
    this.grid.addGlow(4 * k);
    if (labels) this.drawLabels(ctx, corner, cell); // after the glow, to stay crisp
  }

  drawHud(ctx, { w, pad, cols, cell }) {
    const [left, right] = this.hud;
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

  drawLabels(ctx, corner, cell) {
    const px = Math.max(9, Math.round(cell / 6));
    const last = $("show-traj").checked && this.trajectory ? this.trajectory : [];
    const crossed = new Set([...last, ...this.trail]);
    ctx.font = `${px}px ${MONO}`;
    ctx.lineWidth = 4;
    ctx.lineJoin = "round";
    for (let s = 0; s < board.tiles.length; s++) {
      if (!isFree(board.tiles[s])) continue;
      const [x, y] = corner(s), text = fmt(this.V[s]), at = [x + cell / 2, y + cell - Math.round(cell / 11)];
      ctx.textAlign = "center";
      if (crossed.has(s)) { // lift the number off the trail
        ctx.strokeStyle = rgb(this.tint(s).map((v) => v * 1.3));
        ctx.strokeText(text, ...at);
      }
      ctx.fillStyle = readableOn(this.tint(s));
      ctx.fillText(text, ...at);
      if (board.tiles[s] === "S") { ctx.textAlign = "left"; ctx.fillText("S", x + cell / 9, y + cell / 9 + px * 0.8); }
    }
  }

  drawQTriangles(ctx, x, y, size, s, gap) {
    const mx = x + size / 2, my = y + size / 2;
    // action a's triangle sits on the cell edge it points to: up=top, right=right, ...
    const corners = [[x, y], [x + size, y], [x + size, y + size], [x, y + size]];
    for (let a = 0; a < 4; a++) {
      ctx.fillStyle = rgb(this.tint(s, a));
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
  drawPolicy(ctx, center, up, k) {
    const { tiles } = board;
    if (!$("show-policy").checked || this.policy?.length !== tiles.length) return;
    const shafts = new Path2D(), heads = new Path2D();
    for (let s = 0; s < tiles.length; s++) {
      if (!isFree(tiles[s])) continue;
      const probs = this.policy[s], best = Math.max(...probs);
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

  /** The last episode's trail, the agent with its own, and the ring at the goal. */
  drawAgent(ctx, now, cols, center, k) {
    if ($("show-traj").checked && this.trajectory) {
      ctx.globalAlpha = 0.7;
      drawTrail(ctx, this.trajectory, cols, center, k);
      ctx.globalAlpha = 1;
    }
    if (this.agentState != null && this.agentState < board.tiles.length) {
      const head = this.agentPosition(now, cols, center), [x, y] = head;
      drawTrail(ctx, [...this.trail, this.agentState], cols, center, k, head);
      circle(ctx, x, y, 17 * k); ctx.fillStyle = rgb(C["agent-edge"]); ctx.fill();
      circle(ctx, x, y, 14 * k); ctx.fillStyle = rgb(C.yellow); ctx.fill();
      circle(ctx, x - 4 * k, y - 4 * k, 4 * k); ctx.fillStyle = rgb(C.shine); ctx.fill();
    }
    const { ring } = this.motion;
    if (ring && now >= ring.start) {
      const t = clamp01((now - ring.start) / RING_MS);
      ctx.strokeStyle = rgb(C.yellow, 1 - t);
      ctx.lineWidth = 4 * k;
      circle(ctx, ...center(ring.state), (16 + 60 * easeOut(t)) * k);
      ctx.stroke();
    }
  }

  drawCrowd(ctx, now, center, cell) {
    const { runs, step, clock } = this.crowd;
    const cols = board.layout[0].length, r = Math.max(1.5, cell / 12);
    const t = smooth(clamp01((now - clock.start) / clock.stepMs - step));
    const going = new Path2D(), fallen = new Path2D(), home = new Path2D();
    runs.forEach(({ states }, i) => {
      const last = states.length - 1;
      const a = states[Math.min(step, last)], b = states[Math.min(step + 1, last)];
      const [ax, ay] = center(a), [bx, by] = center(b);
      const u = adjacent(a, b, cols) ? t : 0;
      const x = ax + (bx - ax) * u + SPREAD[i][0] * cell, y = ay + (by - ay) * u + SPREAD[i][1] * cell;
      const path = step < last ? going : { G: home, H: fallen }[board.tiles[a]] ?? going;
      path.moveTo(x + r, y);
      path.arc(x, y, r, 0, 2 * Math.PI);
    });
    ctx.fillStyle = rgb(mix(C.pit, C.magenta, 0.65)); ctx.fill(fallen);
    ctx.fillStyle = rgb(C.yellow); ctx.fill(home);
    ctx.fillStyle = rgb(this.color); ctx.fill(going);
  }

  // -------------------------------------------------- drawing: chart
  drawChart() {
    const h = 220, ctx = this.chart.begin(h), w = this.chart.width;
    const data = this.returns;
    const pad = { l: 60, r: 14, t: 12, b: 28 };
    ctx.font = `11px ${MONO}`;
    ctx.fillStyle = rgb(C.muted);
    if (!data.length) { ctx.textAlign = "center"; ctx.fillText("Press Train to see the learning curve", w / 2, h / 2); return; }

    // Side by side, both charts have the same vertical scale: heights can be compared.
    let lo = Infinity, hi = -Infinity;
    for (const p of visiblePanes()) for (const v of p.returns) { if (v < lo) lo = v; if (v > hi) hi = v; }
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
    if (this.kind !== "planning") {
      let sum = 0;
      curve = data.map((v, i) => { sum += v; if (i >= MA_WINDOW) sum -= data[i - MA_WINDOW]; return sum / Math.min(i + 1, MA_WINDOW); });
      line(data, rgb(this.color, 0.25), 1);
    }
    line(curve, rgb(this.color), 2);
    circle(ctx, X(curve.length - 1), Y(curve.at(-1)), 3);
    ctx.fillStyle = rgb(this.color);
    ctx.fill();
    this.chart.addGlow(3);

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
    ctx.fillText(plural(data.length, this.unit), (w + pad.l) / 2, h - 6);
  }
}

/** Releases every pane's crowd on the same clock, as soon as the last one is ready. */
function startCrowds() {
  const all = visiblePanes();
  if (!all.every((p) => p.batch?.length === CROWD)) return;
  const steps = Math.max(...all.flatMap((p) => p.batch.map((r) => r.states.length - 1)));
  const clock = { steps, stepMs: Math.min(CROWD_STEP_MS, CROWD_MAX_MS / steps),
    start: reducedMotion.matches ? -Infinity : performance.now() };
  for (const p of all) {
    p.crowd = { runs: p.batch, clock, step: -1 };
    p.batch = null;
    p.setStatus(`${CROWD} agents released`);
    p.invalidate("grid");
  }
}

// -------------------------------------------------------------- shapes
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

/** Goals and holes as boxes, with room inside for the agents that end up there. */
function drawBox(ctx, ch, x, y, size, k) {
  const goal = ch === "G";
  ctx.fillStyle = rgb(goal ? mix(C.bg, C.yellow, 0.2) : mix(C.bg, C.pit, 0.5));
  ctx.fillRect(x, y, size, size);
  ctx.strokeStyle = rgb(goal ? C.yellow : mix(C.pit, C.magenta, 0.65));
  ctx.lineWidth = Math.max(1, (goal ? 3.5 : 2.5) * k);
  const half = ctx.lineWidth / 2;
  ctx.strokeRect(x + half, y + half, size - 2 * half, size - 2 * half);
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
