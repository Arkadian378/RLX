/**
 * What a deep agent perceives, on a grid or in a continuous world: it only needs
 * to turn a state into the input of a network, and to know how many actions there
 * are. So the same DQN learns both.
 */
import type { Obs } from './agent';
import { ControlEnv } from './control';
import { ACTIONS, type GridEnv } from './grid';
import type { Features, Input } from './nn';

/** What a network sees of a cell: its row and its column. Cells of the same row share weights, so learning spreads. */
export const cellFeatures = (env: GridEnv, state: number): Features => {
  const [row, col] = env.toCell(state);
  return [row, env.rows + col];
};

export class Senses {
  /** Cells of the grid; 0 in a continuous world. */
  readonly nStates: number;
  readonly nActions: number;
  /** The names of the inputs and of the actions, for the pictures. */
  readonly inputs: readonly string[];
  readonly actions: readonly string[];
  readonly of: (state: Obs) => Input;

  constructor(env: GridEnv | ControlEnv) {
    if (env instanceof ControlEnv) {
      this.nStates = 0;
      this.inputs = env.inputs;
      this.actions = env.actions;
      this.of = (state) => env.encode(state as Float64Array);
    } else {
      const cells = Array.from({ length: env.nStates }, (_, s) => cellFeatures(env, s));
      this.nStates = env.nStates;
      this.inputs = [...Array.from({ length: env.rows }, (_, r) => `row ${r}`), ...Array.from({ length: env.cols }, (_, c) => `column ${c}`)];
      this.actions = ACTIONS;
      this.of = (state) => cells[state as number];
    }
    this.nActions = this.actions.length;
  }
}
