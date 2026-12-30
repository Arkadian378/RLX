/**
 * Cooperative games small enough to see everything a team can believe.
 *
 * Two agents choose at the same time, and both get the number in the table. In
 * the two-step game (Rashid et al. 2018, section 6.1) agent 1 first picks which
 * table they will play. Both see which table it is; what matters here is not who
 * sees what, but which tables Q_tot is able to draw:
 *
 *     VDN     Q_tot = Q_1 + Q_2           only tables that are a sum of rows and columns
 *     QMIX    Q_tot rises with every Q_i   also tables where one agent's choice changes the
 *                                         size, not the order, of what the other prefers
 */
import type { Params } from './agent';
import { Curve } from './curve';
import type { VDN } from './algorithms/vdn';
import type { TeamView, TeamWorld } from './team';

/** payoff[a1][a2] */
export type Payoff = number[][];

export interface MatrixPreset {
  id: string;
  label: string;
  description: string;
  tables: Payoff[];
  /** Agent 1 picks the table first. */
  choose: boolean;
}

export const MATRIX_PRESETS: MatrixPreset[] = [
  {
    id: 'two_step',
    label: 'Two steps',
    description: 'Agent 1 picks the table, then both play it. Table A always pays 7. Table B pays 8, but only if they agree on it.',
    tables: [[[7, 7], [7, 7]], [[0, 1], [1, 8]]],
    choose: true,
  },
  {
    id: 'additive',
    label: 'A plain sum',
    description: 'Every choice is worth the same whatever the other does. A sum is all it takes.',
    tables: [[[1, 3, 4], [3, 5, 6], [5, 7, 8]]],
    choose: false,
  },
  {
    id: 'climb',
    label: 'Not monotonic',
    description: 'What is best for one depends on the other: 8 together, -12 for whoever goes there alone. No monotonic mix can draw this table: change the seed, and QMIX ends up on the 8 or on the 0.',
    tables: [[[8, -12, -12], [-12, 0, 0], [-12, 0, 0]]],
    choose: false,
  },
];

/** The world of the two agents: at most three states, the choice and the two tables. */
export class MatrixGame implements TeamWorld {
  readonly nAgents = 2;
  readonly nActions: number;
  readonly obsSize: number;
  readonly stateSize: number;

  constructor(
    readonly tables: Payoff[],
    readonly choose: boolean,
  ) {
    this.nActions = tables[0].length;
    this.obsSize = this.stateSize = this.names.length;
  }

  /** What the states are called: the choice first, if there is one. */
  get names(): string[] {
    const tables = this.tables.map((_, k) => (this.tables.length > 1 ? `table ${'AB'[k]}` : 'the game'));
    return this.choose ? ['the choice', ...tables] : tables;
  }

  inputNames() {
    return { obs: this.names, state: this.names };
  }

  view(state: number): TeamView {
    return { obs: [[state], [state]], state: [state], home: [false, false] };
  }

  /** What the best team would believe: the payoffs, and for the choice the best that each table can give. */
  truth(gamma: number): Payoff[] {
    if (!this.choose) return this.tables;
    const best = this.tables.map((t) => gamma * Math.max(...t.flat()));
    return [this.tables[0].map((row, a) => row.map(() => best[a])), ...this.tables];
  }
}

const largestAt = (xs: ArrayLike<number>) => Array.from(xs).reduce((best, x, i, all) => (x > all[best] ? i : best), 0);

/** A team learning one of these games. */
export class MatrixTeam {
  /** What the team would get without exploring, after every game. */
  readonly greedy = new Curve();

  constructor(
    readonly game: MatrixGame,
    readonly agent: VDN,
  ) {}

  /** One game from the first state to the payoff. */
  play(): void {
    const { game, agent } = this;
    let state = 0;
    if (game.choose) {
      const now = game.view(0);
      const actions = agent.act(now);
      state = 1 + actions[0];
      agent.observe({ now, actions, rewards: [0, 0], next: game.view(state), terminated: false, truncated: false });
    }
    const now = game.view(state);
    const actions = agent.act(now);
    const payoff = game.tables[game.choose ? state - 1 : 0][actions[0]][actions[1]];
    agent.observe({ now, actions, rewards: [payoff / 2, payoff / 2], next: now, terminated: true, truncated: false });
    this.greedy.push(this.outcome());
  }

  /** The joint action each agent's own values lead to. */
  chosen(state: number): [number, number] {
    const { obs } = this.game.view(state);
    return [largestAt(this.agent.qOf(0, obs[0])), largestAt(this.agent.qOf(1, obs[1]))];
  }

  outcome(): number {
    const { game } = this;
    const state = game.choose ? 1 + this.chosen(0)[0] : 0;
    const [a, b] = this.chosen(state);
    return game.tables[game.choose ? state - 1 : 0][a][b];
  }

  /** Q_tot of every joint action in a state. */
  table(state: number): Payoff {
    const { obs, state: s } = this.game.view(state);
    const n = [...Array(this.game.nActions).keys()];
    return n.map((a) => n.map((b) => this.agent.qTot(obs, s, [a, b])));
  }
}

/**
 * The parameters both teams share. Errors are not clipped here: a clipped error
 * looks for the median, and the paper's tables are the ones of least squares.
 * `shift: 0` lets the mixer of QMIX bend from the start; on the grids it stays straight for longer.
 */
export const matrixParams = (p: Params): Params => ({ batch: 32, targetEvery: 100, clip: Infinity, shift: 0, ...p });
