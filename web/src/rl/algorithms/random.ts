/** The uniform random agent: the baseline every learning curve should beat. */
import { Agent } from '../agent';

export class RandomAgent extends Agent {
  act(): number {
    return this.rng.int(this.nActions);
  }

  values(): Float64Array {
    return new Float64Array(this.nStates);
  }

  policy(): Float64Array[] {
    return Array.from({ length: this.nStates }, () => new Float64Array(this.nActions).fill(1 / this.nActions));
  }
}
