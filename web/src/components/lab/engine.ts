/**
 * The lab engine: everything that changes while an agent learns, outside React.
 *
 * It owns one or two panes (an agent each, on the same world), advances
 * training a little every animation frame, and plays back episodes for
 * "watch" and "crowd". The 2D and 3D views read it directly on every frame;
 * React components subscribe to `version`, which moves at most ~20 times a
 * second, so the page re-renders only as often as text and charts need.
 */
import type { NetworkInfo, Params } from '@/rl/agent';
import type { Features } from '@/rl/nn';
import { MCTS, type TreeNode } from '@/rl/algorithms/mcts';
import { ENV_PRESETS, getPreset } from '@/rl/envs';
import { ACTIONS, GridEnv, type GridConfig, type GridRewards, type Tile } from '@/rl/grid';
import { defaultParams, getAlgorithm, makeAgent, makeTeamAgent, type AlgorithmInfo } from '@/rl/registry';
import { TEAM_ACTIONS, TeamEnv, TeamTrainer, look } from '@/rl/team';
import { Trainer, type Rollout } from '@/rl/trainer';
import { paramsFor, type Shared } from './share';
import { Film, beliefsIn, still, type Frame } from './film';

export const CROWD = 100;
const WATCH_STEP_MS = 140;
const CROWD_STEP_MS = 90;
/** How long the marker takes to glide to the next cell when the visitor plays. */
const GLIDE_MS = 110;
/** How long the networks stay on each step when they go over the last episode. */
const THINK_MS = 420;
const NOTIFY_MS = 50;
/** How long the film of a whole training lasts when it is played back. */
const REPLAY_MS = 9000;
/** Training time allowed in one frame, whatever the speed: networks are slower than tables. */
const FRAME_MS = 10;
/** The same for "+100 episodes, fast": there the visitor is waiting for the result, not watching. */
const FAST_FRAME_MS = 30;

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
  /** What it turns into, and after how many steps of each agent (see GridConfig). */
  change?: GridConfig['change'];
}

export interface Pane {
  info: AlgorithmInfo;
  params: Params;
  /** The map (for a team, the map everybody moves on). */
  env: GridEnv;
  trainer: Trainer | TeamTrainer;
  /** Greedy episodes being played back (one for "watch", a hundred for "crowd"); a team has one entry per agent in each. */
  playback: Rollout[] | null;
  /** What it believed along the way. */
  film: Film;
}

export type Playback = { kind: 'watch' | 'crowd'; start: number; stepMs: number } | null;

/** Somebody walking the world outside training: the visitor, or the agent challenged. */
export interface Walker {
  env: GridEnv;
  state: number;
  ret: number;
  done: boolean;
  /** Really over (goal or hole), not cut by the step limit. */
  terminated: boolean;
  trail: number[];
}

/** The visitor plays, alone or against the agent. */
export interface Play extends Walker {
  /** The agent walks the same world with the same luck, one move for each of yours. */
  rival: Walker | null;
  /** When the last move was made: markers glide from the cell before. */
  movedAt: number;
  verdict: 'you' | 'agent' | 'draw' | null;
}

export interface Marker {
  /** Continuous (row, col): between two cells while moving. */
  row: number;
  col: number;
  /** Where this marker's episode ended, once it has. */
  fate: 'goal' | 'hole' | 'cliff' | 'timeout' | null;
  /** Which agent of the team it is; 0 when there is only one. */
  agent: number;
  /** The visitor, not an agent. */
  you?: boolean;
}

/** What an agent believes in every cell: what the tiles and the arrows show. */
export interface Beliefs {
  values(): Float64Array;
  policy(): Float64Array[];
  qValues(): Float64Array[] | null;
  /** How eligible each state is, for the agents that keep traces. */
  traces?(): Float64Array | null;
}

export function worldFromPreset(id: string): WorldConfig {
  const p = getPreset(id) ?? ENV_PRESETS[0];
  const c = p.config;
  return {
    layout: [...c.layout],
    rewards: { step: 0, goal: 1, hole: 0, cliff: -100, ...c.rewards },
    slip: c.slip ?? 0,
    maxSteps: c.maxSteps ?? 200,
    change: c.change,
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
  /** In a team, whose beliefs the tiles show. */
  eyes = 0;
  /** The frame of the main pane's film on screen; null for now, live. */
  rewind: number | null = null;
  private replayStart: number | null = null;
  /** Manual control: the visitor is the agent. */
  play: Play | null = null;
  /** Challenges won by the visitor, won by the agent, and drawn, on this world. */
  tally = { you: 0, agent: 0, draw: 0 };

  version = 0;
  private listeners = new Set<() => void>();
  private raf = 0;
  private lastFrame = 0;
  private carry = 0;
  private lastNotify = 0;
  /** Episodes each pane has to reach before training stops by itself ("+100 episodes"). */
  private target: number[] | null = null;
  /** Edit the world under the agents, instead of starting them again. */
  keepLearning = true;
  /** Several agents in the world instead of one: decided by the algorithms, which are all of the same kind. */
  readonly team: boolean;

  constructor(worldId: string, algoIds: string[], seed = 0) {
    this.team = algoIds.some((id) => getAlgorithm(id)?.kind === 'team');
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
    this.raf = 0; // React may mount the same engine again
    this.listeners.clear();
  }

  // ------------------------------------------------------------ building
  private makeEnv(seed?: number): GridEnv {
    return new GridEnv({ ...this.world, name: this.worldId }, seed);
  }

  private makePane(algoId: string, params?: Params): Pane {
    const info = getAlgorithm(algoId);
    if (!info) throw new Error(`Unknown algorithm ${algoId}`);
    const p = { ...defaultParams(info), ...params };
    if (this.team) {
      const { layout, rewards, maxSteps } = this.world;
      const teamEnv = new TeamEnv({ layout, rewards, maxSteps, name: this.worldId });
      const agent = makeTeamAgent(algoId, teamEnv, p, this.seed);
      return this.filmed({ info, params: agent.params, env: teamEnv.grid, trainer: new TeamTrainer(teamEnv, agent), playback: null, film: new Film() });
    }
    const env = this.makeEnv(this.seed);
    const agent = makeAgent(algoId, env, p, this.seed);
    return this.filmed({ info, params: agent.params, env, trainer: new Trainer(env, agent, this.seed), playback: null, film: new Film() });
  }

  /** Record what the agents of a pane believe, from before the first episode on. */
  private filmed(pane: Pane): Pane {
    const { trainer, film } = pane;
    const shoot = () => ({
      stills: Array.from({ length: trainer instanceof TeamTrainer ? trainer.env.nAgents : 1 }, (_, i) => still(this.beliefsNow(pane, i))),
      trails: trainer instanceof TeamTrainer ? trainer.lastEpisode : [trainer.lastEpisode],
      weights: trainer.agent.networks().map(({ net }) => Float32Array.from(net.theta)),
    });
    trainer.onEpisode = () => film.record(trainer.count, shoot);
    trainer.onEpisode();
    return pane;
  }

  /** Start every pane from scratch, keeping algorithms and parameters. */
  reset() {
    this.pause();
    this.live();
    this.play = null;
    this.panes = this.panes.map((p) => this.makePane(p.info.id, p.params));
    this.notify();
  }

  /** Another run of the same experiment: other luck, other initial weights. */
  setSeed(seed: number) {
    this.seed = seed;
    this.reset();
  }

  /** Set the lab up as a link says. `fixed` is the algorithm of the page, which a link cannot change. */
  apply(link: Shared, fixed?: string) {
    const belongs = (id: string | undefined) => (id && (getAlgorithm(id)?.kind === 'team') === this.team ? id : undefined);
    const main = fixed ?? belongs(link.algo) ?? this.panes[this.panes.length - 1].info.id;
    const versus = belongs(link.versus);
    const before = { world: this.world, worldId: this.worldId };
    if (link.world) [this.world, this.worldId] = [link.world, 'custom'];
    else if (link.worldId) [this.world, this.worldId] = [worldFromPreset(link.worldId), link.worldId];
    this.pause();
    this.live();
    this.play = null;
    this.eyes = 0;
    this.seed = link.seed;
    const build = () => {
      const pane = (id: string, params: Params) => this.makePane(id, paramsFor(getAlgorithm(id)!, params));
      this.panes = [...(versus ? [pane(versus, link.versusParams)] : []), pane(main, link.params)];
    };
    try {
      build();
    } catch {
      // A world these agents cannot live in, for example one goal for two: keep the one we had.
      Object.assign(this, before);
      build();
    }
    if (link.train) this.trainEpisodes(link.train);
    else this.notify();
  }

  setAlgorithm(index: number, algoId: string) {
    this.pause();
    this.live();
    this.panes[index] = this.makePane(algoId);
    this.notify();
  }

  /** Change a hyperparameter. It takes effect on the next update, even mid-training. */
  setParam(index: number, key: string, value: number) {
    this.panes[index].params[key] = value;
    this.notify();
  }

  setComparing(on: boolean) {
    const main = this.panes[this.panes.length - 1].info.id;
    const rivalId = !this.team ? 'random' : main === 'independent_learners' ? 'value_decomposition' : 'independent_learners';
    this.pause();
    this.live();
    if (on && this.panes.length === 1) this.panes.unshift(this.makePane(rivalId));
    if (!on && this.panes.length === 2) this.panes.shift();
    this.notify();
  }

  setWorld(worldId: string) {
    this.tally = { you: 0, agent: 0, draw: 0 };
    this.eyes = 0;
    this.worldId = worldId;
    this.world = worldFromPreset(worldId);
    this.play = null;
    this.reset();
  }

  /**
   * Edit the world (layout, rewards, slip, step limit). With `keepLearning` the
   * agents stay in it with everything they know, and have to notice by themselves;
   * otherwise, or when the world changes size, they start again.
   */
  editWorld(change: Partial<WorldConfig>) {
    const { layout } = this.world;
    const next = change.layout ?? layout;
    const sameSize = next.length === layout.length && next[0].length === layout[0].length;
    this.world = { ...this.world, ...change, change: undefined };
    this.worldId = 'custom';
    this.play = null;
    this.tally = { you: 0, agent: 0, draw: 0 };
    if (!this.keepLearning || !sameSize || change.maxSteps !== undefined || this.team) return this.reset();
    this.playback = null;
    this.rewind = this.replayStart = null;
    for (const { env, trainer } of this.panes) {
      env.become(this.world);
      trainer.converged = false; // a planner has something to compute again
    }
    this.notify();
  }

  setKeepLearning(on: boolean) {
    this.keepLearning = on;
    this.notify();
  }

  /** While editing, the values disappear if the agents are going to forget them anyway. */
  hidesValues(brush: Tile | null): boolean {
    return brush !== null && (this.team || !this.keepLearning);
  }

  /** The two maps of a world that changes: go to the other one now. */
  changeNow() {
    const { change, layout } = this.world;
    if (!change) return;
    for (const { env } of this.panes) env.become({ layout: this.changed ? layout : change.layout });
    this.notify();
  }

  /** Whether the agents are already in the second map of a world that changes. */
  get changed(): boolean {
    const { change } = this.world;
    const { layout } = this.panes[this.panes.length - 1].env;
    return !!change && change.layout.every((row, r) => row === layout[r]);
  }

  paint(state: number, tile: Tile) {
    const now = this.panes[this.panes.length - 1].env.layout;
    const cols = now[0].length;
    const r = Math.floor(state / cols);
    const c = state % cols;
    const rows = now.map((row) => row.split(''));
    if (rows[r][c] === tile) return;
    // A team needs every start and its home: only floor and walls can change.
    if (this.team && !('.#'.includes(rows[r][c]) && '.#'.includes(tile))) return;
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
    this.target = null;
    this.running = true;
    this.live();
    this.play = null;
    this.wake();
    this.notify();
  }

  pause() {
    this.running = false;
    this.target = null;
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
    this.live();
    for (const p of this.panes) p.trainer.step();
    this.notify();
  }

  /** Finish the episode in progress (or one planning step) on every pane. */
  episodeOnce() {
    this.pause();
    this.live();
    for (const p of this.panes) p.trainer.runEpisodes(1);
    this.notify();
  }

  /** Train `n` more episodes as fast as possible, a little every frame so the page stays alive. */
  trainEpisodes(n: number) {
    const target = this.panes.map((p) => p.trainer.count + n);
    this.start();
    this.target = target;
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
    if (this.replayStart !== null) this.advanceReplay(now);
    const playing = this.advancePlay(now);
    const animating = this.running || playing || this.replayStart !== null || this.playbackActive(now);
    this.notify(now, false);
    if (animating) this.wake();
    else this.notify();
  };

  private advance(dt: number) {
    const { target } = this;
    const planning = this.panes.some((p) => p.trainer.planning);
    const rate = target ? Infinity : planning ? SPEEDS[this.speed].planning : SPEEDS[this.speed].online;
    if (rate === Infinity) {
      // Max speed: share a fixed budget of the frame between the panes.
      const budget = target ? FAST_FRAME_MS : FRAME_MS;
      const missing = this.panes.map((p, i) => (target ? Math.max(0, target[i] - p.trainer.count) : Infinity));
      const busy = missing.filter((m) => m > 0).length;
      this.panes.forEach((p, i) => missing[i] > 0 && p.trainer.runFor(budget / busy, missing[i]));
      if (target && this.panes.every((p, i) => p.trainer.count >= target[i] || p.trainer.done)) this.pause();
    } else {
      const end = performance.now() + FRAME_MS;
      this.carry += (rate * dt) / 1000;
      const steps = Math.floor(this.carry);
      this.carry -= steps;
      // When the steps do not fit in the frame, the rest is dropped: slower than asked, but the page never freezes.
      for (let i = 0; i < steps && performance.now() < end; i++) for (const p of this.panes) p.trainer.step();
    }
    if (this.allDone) this.running = false;
  }

  /** Training slowly enough to follow the agent move by move. */
  get stepping(): boolean {
    return this.running && !this.target && SPEEDS[this.speed].online <= 60;
  }

  // ------------------------------------------------------------ the time machine
  /** Frames recorded so far, for the main agent. */
  get frames(): readonly Frame[] {
    return this.panes[this.panes.length - 1].film.frames;
  }

  /** Back to the present, with nothing playing. */
  private live() {
    this.playback = null;
    this.rewind = this.replayStart = null;
  }

  /** Show the agents as they were at a frame of the film; null to come back. */
  rewindTo(frame: number | null) {
    this.pause();
    this.live();
    this.play = null;
    this.rewind = frame === null || frame >= this.frames.length - 1 ? null : Math.max(0, frame);
    this.notify();
  }

  get replaying(): boolean {
    return this.replayStart !== null;
  }

  /** Play the film of the training from where it is (or from the start). */
  replay() {
    const from = this.rewind ?? 0;
    this.rewindTo(from);
    this.replayStart = performance.now() - (REPLAY_MS * from) / Math.max(1, this.frames.length - 1);
    this.wake();
    this.notify();
  }

  private advanceReplay(now: number) {
    const last = this.frames.length - 1;
    const at = Math.floor(((now - this.replayStart!) / REPLAY_MS) * last);
    if (at >= last) this.live();
    else this.rewind = at;
  }

  /** The frame a pane shows while rewound: two agents are compared at the same episode. */
  past(index: number): Frame | null {
    return this.rewind === null ? null : this.panes[index].film.at(this.frames[this.rewind].count);
  }

  /** Episodes behind what is on screen. */
  countShown(index: number): number {
    return this.past(index)?.count ?? this.panes[index].trainer.count;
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
    this.live();
    this.play = null;
    for (const p of this.panes) p.playback = Array.from({ length: n }, () => p.trainer.rollout(true)).flat();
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

  /** Agents in the world: more than one for a team. */
  get nAgents(): number {
    const tr = this.panes[0].trainer;
    return tr instanceof TeamTrainer ? tr.env.nAgents : 1;
  }

  /** How the crowd is doing at the step on screen. A team makes it only if everybody gets home. */
  score(index: number, now = performance.now()) {
    const pane = this.panes[index];
    const runs = pane.playback ?? [];
    const t = this.playbackStep(now);
    const size = this.nAgents;
    let goal = 0;
    let fell = 0;
    let out = 0;
    let total = 0;
    for (let i = 0; i < runs.length; i += size) {
      const group = runs.slice(i, i + size);
      if (t < group[0].states.length - 1) continue;
      const fates = group.map((r) => this.fate(pane.env, r));
      if (fates.every((f) => f === 'goal')) goal++;
      else if (fates.includes('hole')) fell++;
      else out++;
      total += group[0].ret;
    }
    const finished = goal + fell + out;
    const n = runs.length / size;
    return { goal, fell, out, finished, n, meanReturn: finished === n && n ? total / n : null };
  }

  private fate(env: GridEnv, r: Rollout): Marker['fate'] {
    if (!r.terminated) return 'timeout';
    return env.tile(r.states[r.states.length - 1]) === 'G' ? 'goal' : 'hole';
  }

  /** Where everybody is now, if they are worth drawing: not when training is too fast to follow. */
  private cellsNow(tr: Trainer | TeamTrainer): number[] {
    const visible = this.stepping || !this.running;
    if (tr instanceof TeamTrainer) return visible ? tr.env.cells : [];
    return !tr.planning && (this.stepping || (visible && tr.current.length > 1)) ? [tr.state] : [];
  }

  /** Every agent to draw in a pane right now, at continuous positions. */
  markers(index: number, now = performance.now()): Marker[] {
    const pane = this.panes[index];
    const env = pane.env;
    const size = this.nAgents;
    const at = (state: number, agent = 0, fate: Marker['fate'] = null): Marker => {
      const [row, col] = env.toCell(state);
      return { row, col, fate, agent };
    };

    if (this.rewind !== null) return [];
    if (this.play && index === this.panes.length - 1) {
      const f = Math.min(1, (now - this.play.movedAt) / GLIDE_MS);
      const walker = (w: Walker, you: boolean): Marker => {
        const fate = w.done && f >= 1 ? this.fate(env, { states: w.trail, ret: w.ret, terminated: w.terminated }) : null;
        const [r1, c1] = env.toCell(w.state);
        const [r0, c0] = env.toCell(w.trail[w.trail.length - 2] ?? w.state);
        const e = Math.abs(r1 - r0) + Math.abs(c1 - c0) > 1 || (w.done && !this.play!.done) ? 1 : f * (2 - f);
        return { row: r0 + (r1 - r0) * e, col: c0 + (c1 - c0) * e, fate, agent: 0, you };
      };
      const you = walker(this.play, true);
      return this.play.rival ? [walker(this.play.rival, false), you] : [you];
    }

    if (this.playback && pane.playback) {
      const t = this.playbackStep(now);
      return pane.playback.map((r, k) => {
        const agent = k % size;
        const last = r.states.length - 1;
        const i = Math.min(last, Math.floor(t));
        // In a team some get home before the others: they are done even if the episode is not.
        if (i === last || (r.terminated && r.states[i] === r.states[last])) return at(r.states[i], agent, this.fate(env, r));
        const f = t - i;
        const [r0, c0] = env.toCell(r.states[i]);
        const [r1, c1] = env.toCell(r.states[i + 1]);
        // A jump of more than one cell is the cliff sending the agent home: no gliding.
        if (Math.abs(r1 - r0) + Math.abs(c1 - c0) > 1) return { row: f < 0.5 ? r0 : r1, col: f < 0.5 ? c0 : c1, fate: null, agent };
        const e = f * f * (3 - 2 * f); // smoothstep: ease in and out of each move
        return { row: r0 + (r1 - r0) * e, col: c0 + (c1 - c0) * e, fate: null, agent };
      });
    }
    return this.cellsNow(pane.trainer).map((s, i) => at(s, i));
  }

  /** The paths to draw behind the agents, one each. */
  trails(index: number, now = performance.now()): number[][] {
    const pane = this.panes[index];
    const past = this.past(index);
    if (past) return past.trails;
    if (this.play && index === this.panes.length - 1) return this.play.rival ? [this.play.trail, this.play.rival.trail] : [this.play.trail];
    if (this.playback?.kind === 'watch' && pane.playback) {
      const t = Math.floor(this.playbackStep(now));
      return pane.playback.map((r) => r.states.slice(0, t + 1));
    }
    if (this.playback) return [];
    const tr = pane.trainer;
    if (tr instanceof TeamTrainer) {
      const inProgress = this.stepping || (!this.running && (tr.current[0]?.length ?? 0) > 1);
      return inProgress ? tr.current : tr.lastEpisode;
    }
    if (this.stepping || (!this.running && tr.current.length > 1)) return [tr.current];
    return [tr.lastEpisode];
  }

  // ------------------------------------------------------------ what they believe
  setEyes(agent: number) {
    this.eyes = agent;
    this.notify();
  }

  /**
   * What to paint on the tiles. With one agent, its own values and policy. In a
   * team an agent's value depends on where the others are, so this answers: what
   * would agent `eyes` believe in each cell, with the others where they are now?
   */
  beliefs(index: number, now = performance.now()): Beliefs {
    const pane = this.panes[index];
    const past = this.past(index);
    if (past) return beliefsIn(past.stills[this.eyes]);
    const tr = pane.trainer;
    if (!(tr instanceof TeamTrainer)) return tr.agent;
    let cells = this.cellsNow(tr);
    if (this.playback?.kind === 'watch' && pane.playback) {
      const t = Math.max(0, Math.floor(this.playbackStep(now)));
      cells = pane.playback.map((r) => r.states[Math.min(t, r.states.length - 1)]);
    }
    return this.beliefsNow(pane, this.eyes, cells);
  }

  /** What agent `i` of a pane believes in every cell, with its team mates in `cells` (at the start if unknown). */
  private beliefsNow({ trainer }: Pane, i: number, cells: readonly number[] = []): Beliefs {
    if (!(trainer instanceof TeamTrainer)) return trainer.agent;
    const { agent, env } = trainer;
    if (!cells.length) cells = env.starts;
    const views = Array.from({ length: env.grid.nStates }, (_, s) =>
      look(
        env,
        cells.map((c, j) => (j === i ? s : c)),
      ),
    );
    return {
      values: () => Float64Array.from(views, (v) => agent.valueOf(i, v.obs[i], v.state)),
      policy: () => views.map((v) => agent.policyOf(i, v.obs[i])),
      qValues: () => {
        const rows = views.map((v) => agent.qOf(i, v.obs[i]));
        return rows.every((q) => q !== null) ? rows : null;
      },
    };
  }

  // ------------------------------------------------------------ inside the networks
  networks(index: number): NetworkInfo[] {
    return this.panes[index].trainer.agent.networks();
  }

  /** The weights of a network as they are on screen: now, or in the frame the time machine is on. */
  weights(index: number, network: number): ArrayLike<number> {
    return this.past(index)?.weights[network] ?? this.networks(index)[network].net.theta;
  }

  /**
   * The cells the networks are looking at: where the agents are while you can
   * follow them, otherwise a slow walk along the last episode.
   */
  attention(index: number, now = performance.now()): number[] {
    const { env, trainer } = this.panes[index];
    if (this.rewind === null && (this.stepping || this.playback?.kind === 'watch' || this.play)) {
      const seen = this.markers(index, now).filter((m) => !m.you);
      if (seen.length) return seen.map((m) => env.toState(Math.round(m.row), Math.round(m.col)));
    }
    const walk = this.past(index)?.trails ?? (trainer instanceof TeamTrainer ? trainer.lastEpisode : [trainer.lastEpisode]);
    const steps = Math.max(0, ...walk.map((path) => path.length));
    if (!steps) return trainer instanceof TeamTrainer ? trainer.env.starts : [env.starts[0]];
    // The last state is over: nobody chooses anything there.
    const at = Math.floor(now / THINK_MS) % Math.max(1, steps - 1);
    return walk.map((path) => path[Math.min(at, path.length - 1)]);
  }

  /** What a network is given when the agents are in `cells`. */
  inputOf(index: number, { of }: NetworkInfo, cells: readonly number[]): Features {
    const { trainer } = this.panes[index];
    if (!(trainer instanceof TeamTrainer)) return trainer.agent.perceive(cells[0]);
    const view = look(trainer.env, cells);
    return of === 'state' ? view.state : view.obs[of ?? 0];
  }

  /** Whether the main agent keeps eligibility traces: then there is one more layer to look at. */
  get hasTraces(): boolean {
    const { agent } = this.panes[this.panes.length - 1].trainer;
    return 'traces' in agent && agent.traces() !== null;
  }

  /** The tree the agent is thinking with, for the methods that search. */
  tree(index: number): TreeNode | null {
    if (this.rewind !== null || this.play || this.playback?.kind === 'crowd') return null;
    const { agent } = this.panes[index].trainer;
    return agent instanceof MCTS ? agent.thought : null;
  }

  /** Names of the actions, in the order of a row of Q. */
  get actions(): readonly string[] {
    return this.team ? TEAM_ACTIONS : ACTIONS;
  }

  // ------------------------------------------------------------ play yourself
  /** `versus`: against the agent, which plays its greedy policy. */
  startPlay(versus = false) {
    this.pause();
    this.stopPlayback();
    this.live();
    // The same seed for both: on slippery ice the k-th move slips the same way for you and for the agent.
    const luck = Math.floor(Math.random() * 2 ** 31);
    const walker = (): Walker => {
      const env = this.makeEnv(luck);
      const state = env.reset();
      return { env, state, ret: 0, done: false, terminated: false, trail: [state] };
    };
    this.play = { ...walker(), rival: versus ? walker() : null, movedAt: -Infinity, verdict: null };
    this.notify();
  }

  private walk(w: Walker, action: number) {
    const res = w.env.step(action);
    w.state = res.state;
    w.ret += res.reward;
    w.trail = [...w.trail, res.state];
    w.terminated = res.terminated;
    w.done = res.terminated || res.truncated;
  }

  /** One move of the visitor; the agent answers at the same time. */
  playMove(action: number) {
    const p = this.play;
    if (!p || p.done) return;
    this.walk(p, action);
    this.rivalMoves(p);
    p.movedAt = performance.now();
    this.judge(p);
    this.wake();
    this.notify();
  }

  private rivalMoves({ rival }: Play) {
    const { trainer } = this.panes[this.panes.length - 1];
    if (rival && !rival.done && trainer instanceof Trainer) this.walk(rival, trainer.agent.act(rival.state, true));
  }

  private judge(p: Play) {
    if (!p.rival || !p.done || !p.rival.done || p.verdict) return;
    const gap = p.ret - p.rival.ret;
    p.verdict = Math.abs(gap) < 1e-9 ? 'draw' : gap > 0 ? 'you' : 'agent';
    this.tally[p.verdict]++;
  }

  /** Between moves: glide, and once the visitor is done let the agent finish. True while something moves. */
  private advancePlay(now: number): boolean {
    const p = this.play;
    if (!p) return false;
    if (p.done && p.rival && !p.rival.done && now - p.movedAt >= WATCH_STEP_MS) {
      this.rivalMoves(p);
      p.movedAt = now;
      this.judge(p);
    }
    return now - p.movedAt < GLIDE_MS || (p.done && !!p.rival && !p.rival.done);
  }

  /** During a challenge the page must not show what the agent knows: it would give the answer away. */
  get secret(): boolean {
    return !!this.play?.rival && !this.play.verdict;
  }

  stopPlay() {
    this.play = null;
    this.notify();
  }
}
