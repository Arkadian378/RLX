/**
 * The lab engine: everything that changes while an agent learns, outside React.
 *
 * It owns one or two panes (an agent each, on the same world), advances
 * training a little every animation frame, and plays back episodes for
 * "watch" and "crowd". The 2D and 3D views read it directly on every frame;
 * React components subscribe to `version`, which moves at most ~20 times a
 * second, so the page re-renders only as often as text and charts need.
 */
import type { Params } from '@/rl/agent';
import { ENV_PRESETS, getPreset } from '@/rl/envs';
import { GridEnv, type GridRewards, type Tile } from '@/rl/grid';
import { defaultParams, getAlgorithm, makeAgent, type AlgorithmInfo } from '@/rl/registry';
import { Trainer, type Rollout } from '@/rl/trainer';

export const CROWD = 100;
const WATCH_STEP_MS = 140;
const CROWD_STEP_MS = 90;
const NOTIFY_MS = 50;

/** Training speeds: what one notch of the speed slider means. */
export const SPEEDS = [
  { label: 'step by step', online: 3, planning: 1.5 }, // per second
  { label: 'slow', online: 12, planning: 4 },
  { label: 'normal', online: 60, planning: 12 },
  { label: 'fast', online: 1500, planning: 60 },
  { label: 'max', online: Infinity, planning: Infinity },
] as const;

export interface WorldConfig {
  layout: string[];
  rewards: GridRewards;
  slip: number;
  maxSteps: number;
}

export interface Pane {
  info: AlgorithmInfo;
  params: Params;
  env: GridEnv;
  trainer: Trainer;
  /** Greedy episodes being played back (one for "watch", a hundred for "crowd"). */
  playback: Rollout[] | null;
}

export type Playback = { kind: 'watch' | 'crowd'; start: number; stepMs: number } | null;

export interface Marker {
  /** Continuous (row, col): between two cells while moving. */
  row: number;
  col: number;
  /** Where this marker's episode ended, once it has. */
  fate: 'goal' | 'hole' | 'cliff' | 'timeout' | null;
}

export function worldFromPreset(id: string): WorldConfig {
  const p = getPreset(id) ?? ENV_PRESETS[0];
  const c = p.config;
  return {
    layout: [...c.layout],
    rewards: { step: 0, goal: 1, hole: 0, cliff: -100, ...c.rewards },
    slip: c.slip ?? 0,
    maxSteps: c.maxSteps ?? 200,
  };
}

export class LabEngine {
  world: WorldConfig;
  /** Preset the world came from, or 'custom' once edited. */
  worldId: string;
  panes: Pane[] = [];
  seed = 0;

  running = false;
  speed = 2;
  playback: Playback = null;
  /** Manual control: the visitor is the agent. */
  play: { env: GridEnv; state: number; ret: number; done: boolean; trail: number[] } | null = null;

  version = 0;
  private listeners = new Set<() => void>();
  private raf = 0;
  private lastFrame = 0;
  private carry = 0;
  private lastNotify = 0;

  constructor(worldId: string, algoIds: string[], seed = 0) {
    this.worldId = worldId;
    this.world = worldFromPreset(worldId);
    this.seed = seed;
    for (const id of algoIds) this.panes.push(this.makePane(id));
  }

  // ------------------------------------------------------------ subscriptions
  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };
  getVersion = () => this.version;

  /** Tell React something changed: now, or within NOTIFY_MS when it changes every frame. */
  notify(now = performance.now(), force = true) {
    if (!force && now - this.lastNotify < NOTIFY_MS) return;
    this.lastNotify = now;
    this.version++;
    for (const fn of this.listeners) fn();
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.listeners.clear();
  }

  // ------------------------------------------------------------ building
  private makeEnv(seed?: number): GridEnv {
    const { layout, rewards, slip, maxSteps } = this.world;
    return new GridEnv({ layout, rewards, slip, maxSteps, name: this.worldId }, seed);
  }

  private makePane(algoId: string, params?: Params): Pane {
    const info = getAlgorithm(algoId);
    if (!info) throw new Error(`Unknown algorithm ${algoId}`);
    const p = { ...defaultParams(info), ...params };
    const env = this.makeEnv(this.seed);
    const agent = makeAgent(algoId, env, p, this.seed);
    return { info, params: agent.params, env, trainer: new Trainer(env, agent, this.seed), playback: null };
  }

  /** Start every pane from scratch, keeping algorithms and parameters. */
  reset() {
    this.pause();
    this.playback = null;
    this.panes = this.panes.map((p) => this.makePane(p.info.id, p.params));
    this.notify();
  }

  setAlgorithm(index: number, algoId: string) {
    this.pause();
    this.playback = null;
    this.panes[index] = this.makePane(algoId);
    this.notify();
  }

  /** Change a hyperparameter. It takes effect on the next update, even mid-training. */
  setParam(index: number, key: string, value: number) {
    this.panes[index].params[key] = value;
    this.notify();
  }

  setComparing(on: boolean, rivalId = 'random') {
    this.pause();
    this.playback = null;
    if (on && this.panes.length === 1) this.panes.unshift(this.makePane(rivalId));
    if (!on && this.panes.length === 2) this.panes.shift();
    this.notify();
  }

  setWorld(worldId: string) {
    this.worldId = worldId;
    this.world = worldFromPreset(worldId);
    this.play = null;
    this.reset();
  }

  /** Edit the world (layout, rewards, slip, step limit). Agents restart: their old values meant another world. */
  editWorld(change: Partial<WorldConfig>) {
    this.world = { ...this.world, ...change };
    this.worldId = 'custom';
    this.play = null;
    this.reset();
  }

  paint(state: number, tile: Tile) {
    const cols = this.world.layout[0].length;
    const r = Math.floor(state / cols);
    const c = state % cols;
    const rows = this.world.layout.map((row) => row.split(''));
    if (rows[r][c] === tile) return;
    if (tile === 'S') {
      // One start: painting it somewhere moves it.
      for (const row of rows) for (let i = 0; i < row.length; i++) if (row[i] === 'S') row[i] = '.';
    } else if (rows[r][c] === 'S') {
      return; // the start can be moved, never erased
    }
    rows[r][c] = tile;
    this.editWorld({ layout: rows.map((row) => row.join('')) });
  }

  resize(rows: number, cols: number) {
    const old = this.world.layout;
    const layout: string[] = [];
    for (let r = 0; r < rows; r++) {
      let line = '';
      for (let c = 0; c < cols; c++) line += old[r]?.[c] ?? '.';
      layout.push(line);
    }
    if (!layout.join('').includes('S')) layout[0] = 'S' + layout[0].slice(1);
    if (!layout.join('').includes('G')) layout[rows - 1] = layout[rows - 1].slice(0, cols - 1) + 'G';
    this.editWorld({ layout });
  }

  // ------------------------------------------------------------ training
  get trained(): boolean {
    return this.panes.every((p) => p.trainer.count > 0);
  }

  get allDone(): boolean {
    return this.panes.every((p) => p.trainer.done);
  }

  start() {
    if (this.allDone) return;
    this.running = true;
    this.playback = null;
    this.play = null;
    this.wake();
    this.notify();
  }

  pause() {
    this.running = false;
    this.notify();
  }

  toggle() {
    if (this.running) this.pause();
    else this.start();
  }

  setSpeed(i: number) {
    this.speed = i;
    this.carry = 0;
    this.notify();
  }

  /** One step of every pane (one move, or one sweep), whatever the speed. */
  stepOnce() {
    this.pause();
    this.playback = null;
    for (const p of this.panes) p.trainer.step();
    this.notify();
  }

  /** Finish the episode in progress (or one planning step) on every pane. */
  episodeOnce() {
    this.pause();
    this.playback = null;
    for (const p of this.panes) p.trainer.runEpisodes(1);
    this.notify();
  }

  /** Train `n` more episodes at once. */
  trainEpisodes(n: number) {
    this.pause();
    this.playback = null;
    for (const p of this.panes) p.trainer.runEpisodes(n);
    this.notify();
  }

  private wake() {
    if (this.raf) return;
    this.lastFrame = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  private frame = (now: number) => {
    this.raf = 0;
    const dt = Math.min(now - this.lastFrame, 100);
    this.lastFrame = now;

    if (this.running) this.advance(dt);
    const animating = this.running || this.playbackActive(now);
    this.notify(now, false);
    if (animating) this.wake();
    else this.notify();
  };

  private advance(dt: number) {
    const planning = this.panes.some((p) => p.trainer.planning);
    const rate = planning ? SPEEDS[this.speed].planning : SPEEDS[this.speed].online;
    if (rate === Infinity) {
      // Max speed: share a fixed budget of the frame between the panes.
      const budget = 10 / this.panes.length;
      for (const p of this.panes) p.trainer.runFor(budget);
    } else {
      this.carry += (rate * dt) / 1000;
      const steps = Math.floor(this.carry);
      this.carry -= steps;
      for (let i = 0; i < steps; i++) for (const p of this.panes) p.trainer.step();
    }
    if (this.allDone) this.running = false;
  }

  /** Training slowly enough to follow the agent move by move. */
  get stepping(): boolean {
    return this.running && SPEEDS[this.speed].online <= 60;
  }

  // ------------------------------------------------------------ watch & crowd
  /** Why the agents cannot be watched yet, or null. */
  get notReady(): string | null {
    if (!this.trained) return 'Train the agent first.';
    return null;
  }

  watch() {
    this.release('watch', 1, WATCH_STEP_MS);
  }

  crowd() {
    this.release('crowd', CROWD, CROWD_STEP_MS);
  }

  private release(kind: 'watch' | 'crowd', n: number, stepMs: number) {
    if (this.notReady) return;
    this.pause();
    this.play = null;
    for (const p of this.panes) p.playback = Array.from({ length: n }, () => p.trainer.rollout(true));
    this.playback = { kind, start: performance.now(), stepMs };
    this.wake();
    this.notify();
  }

  stopPlayback() {
    this.playback = null;
    for (const p of this.panes) p.playback = null;
    this.notify();
  }

  /** The step of the playback on screen. */
  playbackStep(now = performance.now()): number {
    if (!this.playback) return 0;
    return (now - this.playback.start) / this.playback.stepMs;
  }

  private playbackActive(now: number): boolean {
    if (!this.playback) return false;
    const longest = Math.max(...this.panes.flatMap((p) => (p.playback ?? []).map((r) => r.states.length)));
    return this.playbackStep(now) < longest + 2;
  }

  /** How the crowd is doing at the step on screen. */
  score(index: number, now = performance.now()) {
    const pane = this.panes[index];
    const runs = pane.playback ?? [];
    const t = this.playbackStep(now);
    let goal = 0;
    let fell = 0;
    let out = 0;
    let total = 0;
    for (const r of runs) {
      const last = r.states.length - 1;
      if (t < last) continue;
      const fate = this.fate(pane.env, r);
      if (fate === 'goal') goal++;
      else if (fate === 'hole') fell++;
      else out++;
      total += r.ret;
    }
    const finished = goal + fell + out;
    return { goal, fell, out, finished, n: runs.length, meanReturn: finished === runs.length && runs.length ? total / runs.length : null };
  }

  private fate(env: GridEnv, r: Rollout): Marker['fate'] {
    if (!r.terminated) return 'timeout';
    return env.tile(r.states[r.states.length - 1]) === 'G' ? 'goal' : 'hole';
  }

  /** Every agent to draw in a pane right now, at continuous positions. */
  markers(index: number, now = performance.now()): Marker[] {
    const pane = this.panes[index];
    const env = pane.env;
    const at = (state: number, fate: Marker['fate'] = null): Marker => {
      const [row, col] = env.toCell(state);
      return { row, col, fate };
    };

    if (this.play && index === this.panes.length - 1) return [at(this.play.state)];

    if (this.playback && pane.playback) {
      const t = this.playbackStep(now);
      return pane.playback.map((r) => {
        const last = r.states.length - 1;
        if (t >= last) return at(r.states[last], this.fate(env, r));
        const i = Math.floor(t);
        const f = t - i;
        const [r0, c0] = env.toCell(r.states[i]);
        const [r1, c1] = env.toCell(r.states[i + 1]);
        // A jump of more than one cell is the cliff sending the agent home: no gliding.
        if (Math.abs(r1 - r0) + Math.abs(c1 - c0) > 1) return { row: f < 0.5 ? r0 : r1, col: f < 0.5 ? c0 : c1, fate: null };
        const e = f * f * (3 - 2 * f); // smoothstep: ease in and out of each move
        return { row: r0 + (r1 - r0) * e, col: c0 + (c1 - c0) * e, fate: null };
      });
    }

    const tr = pane.trainer;
    if (tr.planning) return [];
    if (this.stepping || (!this.running && tr.current.length > 1)) return [at(tr.state)];
    return [];
  }

  /** The path to draw behind the agent. */
  trail(index: number, now = performance.now()): number[] {
    const pane = this.panes[index];
    if (this.play && index === this.panes.length - 1) return this.play.trail;
    if (this.playback?.kind === 'watch' && pane.playback) {
      const t = Math.floor(this.playbackStep(now));
      return pane.playback[0].states.slice(0, t + 1);
    }
    if (this.playback) return [];
    const tr = pane.trainer;
    if (this.stepping || (!this.running && tr.current.length > 1)) return tr.current;
    return tr.lastEpisode;
  }

  // ------------------------------------------------------------ play yourself
  startPlay() {
    this.pause();
    this.stopPlayback();
    const env = this.makeEnv();
    const state = env.reset();
    this.play = { env, state, ret: 0, done: false, trail: [state] };
    this.notify();
  }

  playMove(action: number) {
    const p = this.play;
    if (!p || p.done) return;
    const res = p.env.step(action);
    p.state = res.state;
    p.ret += res.reward;
    p.trail = [...p.trail, res.state];
    p.done = res.terminated || res.truncated;
    this.notify();
  }

  stopPlay() {
    this.play = null;
    this.notify();
  }
}
