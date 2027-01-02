/**
 * The engine of the grid lab: everything that changes while agents learn on a
 * board, outside React. Training and the time machine are in player.ts; here are
 * the world and its editing, the episodes played back for "watch" and "crowd",
 * the visitor's own game, and what the views need to paint.
 */
import { PlanningAgent, type NetworkInfo, type Params, type Update } from '@/rl/agent';
import type { Input } from '@/rl/nn';
import type { TreeNode } from '@/rl/algorithms/mcts';
import { ENV_PRESETS, getPreset } from '@/rl/envs';
import { ACTIONS, GridEnv, type GridConfig, type GridRewards, type Tile } from '@/rl/grid';
import { makeTeamEnv, roleOf } from '@/rl/chase';
import { defaultParams, fitsChase, getAlgorithm, makeAgent, makeTeamAgent, type AlgorithmInfo } from '@/rl/registry';
import { TEAM_ACTIONS, TeamTrainer, look } from '@/rl/team';
import { Trainer, type Rollout } from '@/rl/trainer';
import { paramsFor, type Shared } from './share';
import type { Insight, Memories, WorldMap } from './insight';
import { Player, type Mission } from './player';
import { Film, beliefsIn, still, type Frame } from './film';

export const CROWD = 100;
const WATCH_STEP_MS = 140;
const CROWD_STEP_MS = 90;
/** How long the marker takes to glide to the next cell when the visitor plays. */
const GLIDE_MS = 110;
/** How long the networks stay on each step when they go over the last episode. */
const THINK_MS = 420;
export interface WorldConfig {
  layout: string[];
  rewards: GridRewards;
  slip: number;
  maxSteps: number;
  /** What it turns into, and after how many steps of each agent (see GridConfig). */
  change?: GridConfig['change'];
  /** Hunters and a prey. */
  chase?: boolean;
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
  film: Film<Frame>;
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
    chase: c.chase,
  };
}

export class LabEngine extends Player<Pane> implements Insight {
  world: WorldConfig;
  /** Preset the world came from, or 'custom' once edited. */
  worldId: string;
  playback: Playback = null;
  /** A cell to point out on the board: the one a term of the formula speaks of. */
  spot: number | null = null;
  /** In a team, whose beliefs the tiles show. */
  eyes = 0;
  /** Manual control: the visitor is the agent. */
  play: Play | null = null;
  /** Challenges won by the visitor, won by the agent, and drawn, on this world. */
  tally = { you: 0, agent: 0, draw: 0 };

  /** Edit the world under the agents, instead of starting them again. */
  keepLearning = true;
  /** Several agents in the world instead of one: decided by the algorithms, which are all of the same kind. */
  readonly team: boolean;

  constructor(worldId: string, algoIds: string[], seed = 0, mission: Mission | null = null) {
    super();
    this.mission = mission;
    this.team = algoIds.some((id) => getAlgorithm(id)?.kind === 'team');
    this.worldId = worldId;
    this.world = worldFromPreset(worldId);
    this.seed = seed;
    for (const id of algoIds) this.panes.push(this.makePane(id));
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
      const { layout, rewards, maxSteps, chase } = this.world;
      if (!fitsChase(info, chase)) throw new Error(`${info.name} cannot live in this world.`);
      const teamEnv = makeTeamEnv({ layout, rewards, maxSteps, chase, name: this.worldId }, this.seed);
      const agent = makeTeamAgent(algoId, teamEnv, p, this.seed);
      return this.challenge(this.filmed({ info, params: agent.params, env: teamEnv.grid, trainer: new TeamTrainer(teamEnv, agent), playback: null, film: new Film() }));
    }
    const env = this.makeEnv(this.seed);
    const agent = makeAgent(algoId, env, p, this.seed);
    return this.challenge(this.filmed({ info, params: agent.params, env, trainer: new Trainer(env, agent, this.seed), playback: null, film: new Film() }));
  }

  get crowdLabel(): string {
    return this.chase ? 'Play 100 chases' : this.team ? 'Send 100 teams' : 'Send 100 agents';
  }

  get canPlay(): boolean {
    return !this.team;
  }

  protected again(pane: Pane): Pane {
    return this.makePane(pane.info.id, pane.params);
  }

  protected live() {
    super.live();
    this.spot = null;
    this.playback = null;
    this.play = null;
  }

  protected show(now: number): boolean {
    const playing = this.advancePlay(now);
    return playing || this.playbackActive(now);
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

  /** Set the lab up as a link says. `fixed` is the algorithm of the page, which a link cannot change. */
  apply(link: Shared, fixed?: string) {
    const belongs = (id: string | undefined) => {
      const kind = id && getAlgorithm(id)?.kind;
      return kind && (kind === 'team') === this.team && (kind === 'team' || kind === 'online' || kind === 'planning') ? id : undefined;
    };
    const main = fixed ?? belongs(link.algo) ?? this.panes[this.panes.length - 1].info.id;
    const before = { world: this.world, worldId: this.worldId };
    if (link.world) [this.world, this.worldId] = [link.world, 'custom'];
    else if (link.worldId) [this.world, this.worldId] = [worldFromPreset(link.worldId), link.worldId];
    this.moveIfUnfit(main);
    const versus = this.team && !fitsChase(getAlgorithm(link.versus ?? ''), this.chase) ? undefined : belongs(link.versus);
    this.pause();
    this.live();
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
    if (this.moveIfUnfit(algoId)) {
      // In the new world the other agent has to start again too, if it can live there.
      this.panes = this.panes.map((p, i) => this.makePane(i === index ? algoId : fitsChase(p.info, this.chase) ? p.info.id : 'independent_learners'));
    } else this.panes[index] = this.makePane(algoId);
    this.notify();
  }

  /** Hunters and prey, instead of one agent or a team. */
  get chase(): boolean {
    return !!this.world.chase;
  }

  /** Go to the world of an algorithm that cannot live in this one. True if it had to. */
  private moveIfUnfit(algoId: string): boolean {
    const info = getAlgorithm(algoId);
    if (!this.team || !info || fitsChase(info, this.chase)) return false;
    this.worldId = info.defaultEnv;
    this.world = worldFromPreset(info.defaultEnv);
    this.eyes = 0;
    return true;
  }

  setComparing(on: boolean) {
    const main = this.panes[this.panes.length - 1].info.id;
    const rivalId = !this.team ? 'random' : main !== 'independent_learners' ? 'independent_learners' : this.chase ? 'self_play' : 'value_decomposition';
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
    this.live();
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

  // ------------------------------------------------------------ watch & crowd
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
      const fates = group.map((r, k) => this.fate(pane.env, r, k));
      if (this.chase ? fates[0] === 'goal' : fates.every((f) => f === 'goal')) goal++;
      else if (this.chase) out++;
      else if (fates.includes('hole')) fell++;
      else out++;
      total += group[0].ret;
    }
    const finished = goal + fell + out;
    const n = runs.length / size;
    return { goal, fell, out, finished, n, meanReturn: finished === n && n ? total / n : null };
  }

  private fate(env: GridEnv, r: Rollout, agent = 0): Marker['fate'] {
    if (this.chase) {
      const prey = agent === this.nAgents - 1;
      return r.terminated ? (prey ? 'hole' : 'goal') : prey ? 'goal' : 'timeout';
    }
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
        if (i === last || (!this.chase && r.terminated && r.states[i] === r.states[last])) return at(r.states[i], agent, this.fate(env, r, agent));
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

  // ------------------------------------------------------------ one step at a time
  protected follow(closely: boolean): void {
    for (const { trainer } of this.panes) if (trainer instanceof Trainer) trainer.agent.explain = closely;
  }

  /** The numbers of the last update of a pane, while the steps can be followed. */
  update(index: number): Update | null {
    const { trainer } = this.panes[index];
    return trainer instanceof Trainer && this.rewind === null ? trainer.agent.lastUpdate : null;
  }

  /** The planner of a pane, which updates every state at once. */
  planner(index: number): PlanningAgent | null {
    const { trainer } = this.panes[index];
    return trainer instanceof Trainer && trainer.agent instanceof PlanningAgent ? trainer.agent : null;
  }

  point(state: number | null) {
    if (state === this.spot) return;
    this.spot = state;
    this.notify();
  }

  /** What an agent of the team is called. */
  role(agent: number): string {
    const { trainer } = this.panes[this.panes.length - 1];
    return trainer instanceof TeamTrainer ? roleOf(trainer.env, agent) : 'agent';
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
  private attention(index: number, now = performance.now()): number[] {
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
  private inputOf(index: number, { of, see }: NetworkInfo, cells: readonly number[]): Input {
    const { trainer } = this.panes[index];
    if (!(trainer instanceof TeamTrainer)) return see ? see(cells[0]) : trainer.agent.perceive(cells[0]);
    const view = look(trainer.env, cells);
    return of === 'state' ? view.state : view.obs[of ?? 0];
  }

  thought(index: number, info: NetworkInfo): Input {
    return this.inputOf(index, info, this.attention(index));
  }

  /** For a team: this agent in each cell, the others where they are. */
  map(index: number, info: NetworkInfo): WorldMap {
    const { env } = this.panes[index];
    const cells = this.attention(index);
    const me = typeof info.of === 'number' ? info.of : this.team ? this.eyes : 0;
    const input = (s: number) =>
      env.tile(s) === '#'
        ? null
        : this.inputOf(
            index,
            info,
            cells.map((c, j) => (j === me ? s : c)),
          );
    return { rows: env.rows, cols: env.cols, input, here: cells[me] ?? null };
  }

  memories(index: number): Memories | null {
    const { env, trainer } = this.panes[index];
    if (trainer instanceof TeamTrainer || !trainer.agent.memory) return null;
    const { all, drawn, size, capacity } = trainer.agent.memory;
    const counts = new Array<number>(env.nStates).fill(0);
    for (const t of all) counts[t.state as number]++;
    return { size, capacity, counts, drawn: drawn.map((t) => t.state as number) };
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
    return 'thought' in agent ? agent.thought : null;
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
