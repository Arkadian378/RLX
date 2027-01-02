/**
 * Several agents in one grid world: the environment, the agent interface and
 * the training loop of the multi-agent methods.
 *
 * Every agent has a start and a home of its own: the first S of the layout
 * belongs with the first G, the second S with the second G, and so on. Two
 * agents can never share a cell or swap places: if they try, both stay where
 * they are. So in a corridor one cell wide, someone has to wait. This is the
 * idea of the Switch task (Sunehag et al. 2018).
 *
 *     reward of agent i   `step` per move until it is home, plus `goal` when it gets there
 *     reward of the team  the sum over the agents
 *
 * The episode ends when everybody is home. An agent that is home is out of the
 * way: it stops acting and does not block the others.
 *
 * Who sees what is the heart of the matter:
 *
 *     observation o_i   its own cell, and the others only within SIGHT cells
 *     state s           the cell of every agent (used while training, never to act)
 */
import { GridEnv, MOVES, type GridConfig } from './grid';
import type { Features } from './nn';
import type { NetworkInfo, Params } from './agent';
import { Rng } from './random';
import { TrainLoop, type Rollout } from './trainer';

export const TEAM_ACTIONS = ['up', 'right', 'down', 'left', 'stay'] as const;
const STAY = 4;

/** How far an agent sees the others, in rows and columns. */
export const SIGHT = 2;
const VIEW = 2 * SIGHT + 1;

export interface TeamStep {
  rewards: number[];
  /** Everybody is home. */
  terminated: boolean;
  truncated: boolean;
}

export class TeamEnv {
  /** The map the team moves on. */
  readonly grid: GridEnv;
  readonly nAgents: number;
  readonly nActions = TEAM_ACTIONS.length;
  readonly starts: number[];
  /** homes[i] is where agent i has to go. */
  readonly homes: number[];
  readonly maxSteps: number;
  readonly obsSize: number;
  readonly stateSize: number;

  /** The cell of every agent. */
  cells: number[] = [];
  t = 0;

  constructor(readonly config: GridConfig) {
    const grid = new GridEnv(config);
    this.grid = grid;
    this.starts = grid.starts;
    this.homes = this.findHomes();
    this.nAgents = this.starts.length;
    this.check();
    this.maxSteps = grid.maxSteps ?? 100;
    this.stateSize = this.nAgents * (grid.rows + grid.cols + 1);
    this.obsSize = grid.rows + grid.cols + (this.nAgents - 1) * VIEW * VIEW;
    this.reset();
  }

  protected findHomes(): number[] {
    return [...Array(this.grid.nStates).keys()].filter((s) => this.grid.tile(s) === 'G');
  }
  protected check(): void {
    if (this.nAgents < 2 || this.homes.length !== this.nAgents) throw new Error('A team needs at least two starts, and one goal for each.');
  }

  clone(): TeamEnv {
    return new TeamEnv(this.config);
  }

  reset(): void {
    this.cells = [...this.starts];
    this.t = 0;
  }

  isHome(i: number, cells: readonly number[] = this.cells): boolean {
    return cells[i] === this.homes[i];
  }

  /** Whether agent i got what it wanted from the episode. */
  arrived(i: number): boolean {
    return this.isHome(i);
  }

  /** The reward of the team. */
  teamReward(rewards: readonly number[]): number {
    return sum(rewards);
  }

  /** Everybody moves at the same time. */
  step(actions: readonly number[]): TeamStep {
    const { step, goal } = this.grid.rewards;
    const wasHome = this.cells.map((_, i) => this.isHome(i));
    const next = this.move(actions);
    this.cells = next;
    this.t++;
    const rewards = next.map((_, i) => (wasHome[i] ? 0 : this.isHome(i) ? goal : step));
    const terminated = next.every((_, i) => this.isHome(i));
    return { rewards, terminated, truncated: !terminated && this.t >= this.maxSteps };
  }

  /** Whether agent j is in the way of the others when it goes to `to`. */
  protected blocks(j: number, to: number): boolean {
    return !this.isHome(j) && to !== this.homes[j];
  }
  protected canBeBlocked(_i: number): boolean {
    return true;
  }

  /** Where everybody ends up, if they all move now. */
  protected move(actions: readonly number[]): number[] {
    const { cells } = this;
    const next = cells.map((s, i) => (this.isHome(i) ? s : this.ahead(s, actions[i])));

    // Undo every move that ends in a taken cell or swaps two agents, until nothing is left to undo:
    // sending one agent back can block the one behind it.
    for (let again = true; again; ) {
      again = false;
      const back = cells.map(
        (s, i) => next[i] !== s && this.canBeBlocked(i) && cells.some((sj, j) => j !== i && this.blocks(j, next[j]) && (next[j] === next[i] || (next[j] === s && sj === next[i]))),
      );
      back.forEach((b, i) => {
        if (b) {
          next[i] = cells[i];
          again = true;
        }
      });
    }

    return next;
  }

  /** The cell an agent would reach if it were alone. */
  private ahead(state: number, action: number): number {
    if (action === STAY) return state;
    const { grid } = this;
    const [r, c] = grid.toCell(state);
    const [nr, nc] = [r + MOVES[action][0], c + MOVES[action][1]];
    if (nr < 0 || nr >= grid.rows || nc < 0 || nc >= grid.cols || grid.layout[nr][nc] === '#') return state;
    return grid.toState(nr, nc);
  }

  /** What agent i knows: its row and column, and the place of every other agent it can see, relative to itself. */
  observation(i: number, cells: readonly number[] = this.cells): Features {
    const { rows, cols } = this.grid;
    const [r, c] = this.grid.toCell(cells[i]);
    const on = [r, rows + c];
    let offset = rows + cols;
    for (let j = 0; j < this.nAgents; j++) {
      if (j === i) continue;
      const [rj, cj] = this.grid.toCell(cells[j]);
      const [dr, dc] = [rj - r + SIGHT, cj - c + SIGHT];
      const inSight = dr >= 0 && dr < VIEW && dc >= 0 && dc < VIEW;
      if (inSight && !this.isHome(j, cells)) on.push(offset + dr * VIEW + dc);
      offset += VIEW * VIEW;
    }
    return on;
  }

  /** The names of the inputs of `observation` and of `state`, in order. */
  inputNames(): { obs: string[]; state: string[] } {
    const { rows, cols } = this.grid;
    const cell = [...Array.from({ length: rows }, (_, r) => `row ${r}`), ...Array.from({ length: cols }, (_, c) => `column ${c}`)];
    const near = Array.from({ length: VIEW * VIEW }, (_, k) => {
      const [dr, dc] = [Math.floor(k / VIEW) - SIGHT, (k % VIEW) - SIGHT];
      const where = [dr && `${Math.abs(dr)} ${dr < 0 ? 'up' : 'down'}`, dc && `${Math.abs(dc)} ${dc < 0 ? 'left' : 'right'}`].filter(Boolean);
      return where.join(', ') || 'here';
    });
    return {
      obs: [...cell, ...Array.from({ length: this.nAgents - 1 }, (_, j) => near.map((n) => `mate${this.nAgents > 2 ? ` ${j + 1}` : ''} ${n}`)).flat()],
      state: Array.from({ length: this.nAgents }, (_, i) => [...cell, 'home'].map((n) => `agent ${i + 1} ${n}`)).flat(),
    };
  }

  /** The whole truth: the row and column of every agent, and who is home. */
  state(cells: readonly number[] = this.cells): Features {
    const { rows, cols } = this.grid;
    const size = rows + cols + 1;
    return cells.flatMap((s, i) => {
      const [r, c] = this.grid.toCell(s);
      const on = [i * size + r, i * size + rows + c];
      return this.isHome(i, cells) ? [...on, i * size + rows + cols] : on;
    });
  }
}

/** What the team sees at one moment. */
export interface TeamView {
  /** One observation per agent. */
  obs: Features[];
  state: Features;
  /** Who is already home: those do not act any more. */
  home: boolean[];
}

export interface TeamTransition {
  now: TeamView;
  actions: number[];
  /** One reward per agent; the team's reward is their sum. */
  rewards: number[];
  next: TeamView;
  terminated: boolean;
  truncated: boolean;
}

export const sum = (xs: ArrayLike<number>) => Array.from(xs).reduce((a, b) => a + b, 0);

/** All that the agents need to know of their world: a grid (TeamEnv), or a table of payoffs (matrix.ts). */
export interface TeamWorld {
  readonly nAgents: number;
  readonly nActions: number;
  readonly obsSize: number;
  readonly stateSize: number;
  inputNames(): { obs: string[]; state: string[] };
}

/** Like Agent, for a whole team. Each agent acts on its own observation only. */
export abstract class TeamAgent {
  readonly nAgents: number;
  readonly nActions: number;
  readonly rng: Rng;
  /** What the inputs of its networks are called. */
  protected readonly inputs: { obs: string[]; state: string[] };

  constructor(
    env: TeamWorld,
    readonly params: Params,
    seed?: number,
  ) {
    this.nAgents = env.nAgents;
    this.nActions = env.nActions;
    this.rng = new Rng(seed);
    this.inputs = env.inputNames();
  }

  /** The action of agent i, from what agent i sees. */
  abstract actOne(i: number, obs: Features, greedy: boolean): number;
  observe(_t: TeamTransition): void {}

  act(view: TeamView, greedy = false): number[] {
    return view.obs.map((obs, i) => (view.home[i] ? STAY : this.actOne(i, obs, greedy)));
  }

  // For the pictures: what agent i believes when it sees `obs`.
  abstract policyOf(i: number, obs: Features): Float64Array;
  /** `state` is there for the methods whose value belongs to the team (a centralised critic). */
  abstract valueOf(i: number, obs: Features, state: Features): number;
  qOf(_i: number, _obs: Features): Float64Array | null {
    return null;
  }
  /** The networks it learns with, if any. */
  networks(): NetworkInfo[] {
    return [];
  }
}

/** The team's version of Trainer: one step moves everybody. */
export class TeamTrainer extends TrainLoop {
  readonly evalEnv: TeamEnv;
  /** The episode in progress and the last finished one: the path of every agent. */
  current: number[][] = [];
  lastEpisode: number[][] = [];
  private episodeReturn = 0;
  private view: TeamView;
  private inEpisode = false;

  constructor(
    readonly env: TeamEnv,
    readonly agent: TeamAgent,
  ) {
    super();
    this.evalEnv = env.clone();
    this.view = look(env);
  }

  step(): boolean {
    const { env, agent } = this;
    if (!this.inEpisode) {
      env.reset();
      this.view = look(env);
      this.current = env.cells.map((s) => [s]);
      this.episodeReturn = 0;
      this.inEpisode = true;
    }
    const now = this.view;
    const actions = agent.act(now);
    const { rewards, terminated, truncated } = env.step(actions);
    this.view = look(env);
    agent.observe({ now, actions, rewards, next: this.view, terminated, truncated });
    env.cells.forEach((s, i) => this.current[i].push(s));
    this.episodeReturn += env.teamReward(rewards);
    this.totalSteps++;
    if (!terminated && !truncated) return false;

    this.returns.push(this.episodeReturn);
    this.lengths.push(env.t);
    this.lastEpisode = this.current;
    this.inEpisode = false;
    this.onEpisode?.();
    return true;
  }

  /** One episode without learning: one path per agent, all with the team's return. */
  rollout(greedy = true): Rollout[] {
    const env = this.evalEnv;
    env.reset();
    const paths = env.cells.map((s) => [s]);
    let ret = 0;
    for (;;) {
      const { rewards, terminated, truncated } = env.step(this.agent.act(look(env), greedy));
      ret += env.teamReward(rewards);
      env.cells.forEach((s, i) => paths[i].push(s));
      if (terminated || truncated) return paths.map((states, i) => ({ states, ret, terminated: env.arrived(i) }));
    }
  }
}

export function look(env: TeamEnv, cells: readonly number[] = env.cells): TeamView {
  return {
    obs: cells.map((_, i) => env.observation(i, cells)),
    state: env.state(cells),
    home: cells.map((_, i) => env.isHome(i, cells)),
  };
}
