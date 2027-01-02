/**
 * A grid-world MDP built from a text layout: the same model as the Python
 * `rlx.envs.grid.GridEnv`, outcome for outcome (a test checks it).
 *
 *     S  start            G  goal (terminal, reward `goal`)
 *     .  free cell        H  hole (terminal, reward `hole`)
 *     #  wall (blocked)   C  cliff (reward `cliff`, back to S, not terminal)
 *
 * States are cells numbered row by row: s = row * cols + col. Walls are still
 * states (unreachable ones), so every state maps to a cell.
 *
 * The full model P[s][a] = [(probability, next state, reward, done)] is built
 * once. Planning algorithms read it; learning algorithms only call `step`,
 * which samples from the same P, so the two can never disagree.
 */
import { Rng } from './random';

export type Tile = 'S' | '.' | '#' | 'G' | 'H' | 'C';
export const TILES: readonly Tile[] = ['S', '.', '#', 'G', 'H', 'C'];
const TERMINAL: ReadonlySet<string> = new Set(['G', 'H']);

export const ACTIONS = ['up', 'right', 'down', 'left'] as const;
/** (row, col) change of each action, indexed like ACTIONS. */
export const MOVES: readonly (readonly [number, number])[] = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
];

/** Reward received when *entering* a cell of each kind. */
export interface GridRewards {
  step: number;
  goal: number;
  hole: number;
  cliff: number;
}

export interface Outcome {
  p: number;
  next: number;
  reward: number;
  done: boolean;
}

export interface StepResult {
  state: number;
  reward: number;
  /** The episode really ended (goal or hole): nothing to bootstrap from. */
  terminated: boolean;
  /** Stopped by the step limit only: the state is not special. */
  truncated: boolean;
}

export interface GridConfig {
  layout: readonly string[];
  rewards?: Partial<GridRewards>;
  /** Probability of slipping sideways instead of moving as intended. */
  slip?: number;
  /** Step limit per episode (truncation); null for none. */
  maxSteps?: number | null;
  name?: string;
  /** A world that does not stay the same: after this many steps the map becomes another (same size). */
  change?: { after: number; layout: readonly string[] };
  /** For several agents: hunters and a prey, instead of a team (see chase.ts). */
  chase?: boolean;
}

export class GridEnv {
  layout: readonly string[];
  readonly rows: number;
  readonly cols: number;
  rewards: GridRewards;
  slip: number;
  readonly maxSteps: number | null;
  readonly name: string;
  readonly nStates: number;
  readonly nActions = 4;
  starts: number[] = [];
  P: Outcome[][][] = [];
  private readonly change: GridConfig['change'];
  /** Steps taken since it was made, over all the episodes. */
  private age = 0;
  /** How many times it has changed. */
  version = 0;

  state = 0;
  t = 0;
  rng: Rng;

  constructor(config: GridConfig, seed?: number) {
    this.layout = parseLayout(config.layout);
    this.rows = this.layout.length;
    this.cols = this.layout[0].length;
    this.rewards = { step: 0, goal: 1, hole: 0, cliff: -100, ...config.rewards };
    this.slip = config.slip ?? 0;
    this.maxSteps = config.maxSteps === undefined ? 200 : config.maxSteps;
    this.name = config.name ?? 'Custom grid';
    this.nStates = this.rows * this.cols;
    this.change = config.change;
    this.build();
    this.rng = new Rng(seed);
  }

  private build(): void {
    this.starts = [];
    for (let s = 0; s < this.nStates; s++) if (this.tile(s) === 'S') this.starts.push(s);
    if (this.starts.length === 0) throw new Error("The layout needs a start cell 'S'.");
    this.P = [];
    for (let s = 0; s < this.nStates; s++) {
      this.P.push(ACTIONS.map((_, a) => this.outcomes(s, a)));
    }
  }

  /**
   * Change the rules under the agent's feet: another map of the same size, other
   * rewards, another slip. Whoever learned the old world has to notice by itself.
   */
  become({ layout, rewards, slip }: Pick<GridConfig, 'rewards' | 'slip'> & { layout: readonly string[] }): void {
    const next = parseLayout(layout);
    if (next.length !== this.rows || next[0].length !== this.cols) throw new Error('A world can change, but not its size.');
    this.layout = next;
    this.rewards = { ...this.rewards, ...rewards };
    this.slip = slip ?? this.slip;
    this.version++;
    this.build();
    // Somebody standing where a wall has just come up starts again.
    if (this.tile(this.state) === '#') this.state = this.starts[0];
  }

  /** The same world with its own random stream. */
  clone(seed?: number): GridEnv {
    const { layout, rewards, slip, maxSteps, name } = this;
    return new GridEnv({ layout, rewards, slip, maxSteps, name }, seed);
  }

  // ------------------------------------------------------------ coordinates
  toState(row: number, col: number): number {
    return row * this.cols + col;
  }

  toCell(state: number): [number, number] {
    return [Math.floor(state / this.cols), state % this.cols];
  }

  tile(state: number): Tile {
    const [r, c] = this.toCell(state);
    return this.layout[r][c] as Tile;
  }

  isTerminal(state: number): boolean {
    return TERMINAL.has(this.tile(state));
  }

  // ------------------------------------------------------------ interaction
  reset(seed?: number): number {
    if (seed !== undefined) this.rng = new Rng(seed);
    this.state = this.starts.length === 1 ? this.starts[0] : this.rng.pick(this.starts);
    this.t = 0;
    return this.state;
  }

  step(action: number): StepResult {
    if (this.change && this.age++ === this.change.after) this.become(this.change);
    const outcomes = this.P[this.state][action];
    const o = outcomes.length === 1 ? outcomes[0] : outcomes[this.rng.categorical(outcomes.map((x) => x.p))];
    this.state = o.next;
    this.t += 1;
    const truncated = !o.done && this.maxSteps !== null && this.t >= this.maxSteps;
    return { state: o.next, reward: o.reward, terminated: o.done, truncated };
  }

  // ------------------------------------------------------------ the model
  private outcomes(state: number, action: number): Outcome[] {
    // Terminal and wall cells are absorbing with zero reward: this is what
    // makes "V(terminal) = 0" fall out of the Bellman equation.
    const t = this.tile(state);
    if (TERMINAL.has(t) || t === '#') return [{ p: 1, next: state, reward: 0, done: true }];

    // Intended move with probability 1 - slip, each sideways move slip / 2.
    const moves: [number, number][] = [[action, 1 - this.slip]];
    if (this.slip > 0) moves.push([(action + 1) % 4, this.slip / 2], [(action + 3) % 4, this.slip / 2]);

    // Merge moves that land in the same place (e.g. two bumps into a wall).
    const merged = new Map<string, Outcome>();
    for (const [a, p] of moves) {
      const { next, reward, done } = this.move(state, a);
      const key = `${next}|${reward}|${done}`;
      const prev = merged.get(key);
      if (prev) prev.p += p;
      else merged.set(key, { p, next, reward, done });
    }
    return [...merged.values()].filter((o) => o.p > 0);
  }

  /** The deterministic effect of a move. */
  private move(state: number, action: number): { next: number; reward: number; done: boolean } {
    const [r, c] = this.toCell(state);
    let nr = r + MOVES[action][0];
    let nc = c + MOVES[action][1];
    // Bumping into the border or a wall leaves the agent where it is.
    if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols || this.layout[nr][nc] === '#') {
      nr = r;
      nc = c;
    }
    const next = this.toState(nr, nc);
    switch (this.layout[nr][nc]) {
      case 'G':
        return { next, reward: this.rewards.goal, done: true };
      case 'H':
        return { next, reward: this.rewards.hole, done: true };
      case 'C':
        // Cliff: a big penalty and back to the (first) start; the episode goes on.
        return { next: this.starts[0], reward: this.rewards.cliff, done: false };
      default:
        return { next, reward: this.rewards.step, done: false };
    }
  }
}

export function parseLayout(layout: readonly string[]): string[] {
  const rows = layout.map((r) => r.trim()).filter((r) => r.length > 0);
  if (rows.length === 0) throw new Error('Empty layout.');
  if (new Set(rows.map((r) => r.length)).size !== 1) throw new Error('All rows must have the same length.');
  const bad = [...new Set(rows.join(''))].filter((ch) => !TILES.includes(ch as Tile));
  if (bad.length) throw new Error(`Unknown tiles ${bad.join(', ')}; allowed: ${TILES.join(' ')}.`);
  return rows;
}
