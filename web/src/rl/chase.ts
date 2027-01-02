/**
 * Hunters and a prey on a grid: agents that want opposite things.
 *
 * The same board and the same training loop as a team (team.ts), with other rules.
 * Every S is where somebody starts: the last one, reading row by row, is the prey, the
 * others are hunters. They all move at the same time, and the prey is caught when a
 * hunter reaches its cell, or they run into each other.
 *
 *     hunters   `step` per move, plus `goal` when the prey is caught, by any of them
 *     prey      exactly the opposite
 *
 * So whatever one side gains the other loses. Everybody sees everybody. The prey
 * starts every episode in another place, never next to a hunter.
 */
import type { GridConfig } from './grid';
import type { Features } from './nn';
import { Rng } from './random';
import { TeamEnv, type TeamStep } from './team';

/** The closest the prey can start, in moves as the crow flies. */
const HEAD_START = 3;

export class ChaseEnv extends TeamEnv {
  readonly chase = true;
  caught = false;
  private declare rng: Rng;

  constructor(
    config: GridConfig,
    private readonly seed = 0,
  ) {
    super(config);
    this.rng = new Rng(seed);
    this.reset();
  }

  protected findHomes(): number[] {
    return [];
  }
  protected check(): void {
    if (this.nAgents < 2) throw new Error('A chase needs at least a hunter and a prey.');
  }

  clone(): ChaseEnv {
    return new ChaseEnv(this.config, this.seed + 7919);
  }

  get prey(): number {
    return this.nAgents - 1;
  }

  reset(): void {
    super.reset();
    this.caught = false;
    if (!this.rng) return; // called by the constructor of TeamEnv, before the luck is there
    const hunters = this.starts.slice(0, -1);
    const far = [...Array(this.grid.nStates).keys()].filter((s) => this.grid.tile(s) !== '#' && hunters.every((h) => this.distance(h, s) >= HEAD_START));
    if (far.length) this.cells[this.prey] = this.rng.pick(far);
  }

  private distance(a: number, b: number): number {
    const [[r, c], [r2, c2]] = [this.grid.toCell(a), this.grid.toCell(b)];
    return Math.abs(r - r2) + Math.abs(c - c2);
  }

  isHome(): boolean {
    return false;
  }

  /** For whom the episode ended with something decided: everybody, if the prey was caught. */
  arrived(): boolean {
    return this.caught;
  }

  /** What one episode is worth, for the curves: the hunters' side. */
  teamReward(rewards: readonly number[]): number {
    return rewards[0];
  }

  step(actions: readonly number[]): TeamStep {
    const { cells, grid, prey } = this;
    const next = this.move(actions);
    const catcher = next.findIndex((s, i) => i !== prey && (s === next[prey] || (s === cells[prey] && next[prey] === cells[i])));
    this.caught = catcher >= 0;
    if (this.caught) next[prey] = next[catcher];
    this.cells = next;
    this.t++;
    const hunters = this.caught ? grid.rewards.goal : grid.rewards.step;
    return { rewards: next.map((_, i) => (i === prey ? -hunters : hunters)), terminated: this.caught, truncated: !this.caught && this.t >= this.maxSteps };
  }

  /** Hunters cannot share a cell or swap places; the prey is in nobody's way. */
  protected blocks(j: number): boolean {
    return j !== this.prey;
  }
  protected canBeBlocked(i: number): boolean {
    return i !== this.prey;
  }

  /** Its own row and column, then those of the others: for a hunter its mates and the prey, for the prey the hunters. */
  observation(i: number, cells: readonly number[] = this.cells): Features {
    const size = this.grid.rows + this.grid.cols;
    const mates = cells.filter((_, j) => j !== i && j !== this.prey).sort((a, b) => a - b); // who is who does not matter
    const others = i === this.prey ? mates : [...mates, cells[this.prey]];
    return [cells[i], ...others].flatMap((s, k) => {
      const [r, c] = this.grid.toCell(s);
      return [k * size + r, k * size + this.grid.rows + c];
    });
  }
}

/** A team, or a chase: the config says which. */
export const makeTeamEnv = (config: GridConfig, seed?: number): TeamEnv => (config.chase ? new ChaseEnv(config, seed) : new TeamEnv(config));
export const isChase = (env: TeamEnv): env is ChaseEnv => env instanceof ChaseEnv;
/** Kept here so that whoever draws the board does not need to know the rules. */
export const roleOf = (env: TeamEnv, i: number): string => (!isChase(env) ? `agent ${i + 1}` : i === env.prey ? 'prey' : env.nAgents > 2 ? `hunter ${i + 1}` : 'hunter');
