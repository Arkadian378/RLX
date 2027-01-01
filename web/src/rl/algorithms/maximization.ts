/**
 * Maximization bias (S&B Example 6.7): a world made to fool Q-learning.
 *
 *     end  <--0--  B  <--0--  A (start)  --0-->  end
 *
 * From A, right ends the episode at once: reward 0. Left goes to B, from where
 * many actions end it, each paying a random reward with mean -0.1. So left is
 * always a mistake, worth -0.1. But among many noisy estimates some are positive,
 * their max looks like a good deal, and Q-learning keeps going left.
 */
import { Rng, argmaxRandom } from '../random';

export const MEAN = -0.1;
export const [LEFT, RIGHT] = [0, 1];

export interface BiasParams {
  alpha: number;
  epsilon: number;
  /** Actions available in B. */
  arms: number;
}

/** One learner in that world: one table, or two that check each other. */
export class BiasedLearner {
  /** Per table: the values of left and right in A, and of every action in B. */
  readonly A: Float64Array[];
  readonly B: Float64Array[];

  constructor(
    readonly double: boolean,
    readonly params: BiasParams,
    readonly rng: Rng,
  ) {
    const tables = double ? 2 : 1;
    this.A = Array.from({ length: tables }, () => new Float64Array(2));
    this.B = Array.from({ length: tables }, () => new Float64Array(params.arms));
  }

  private choose(tables: Float64Array[]): number {
    const n = tables[0].length;
    if (this.rng.random() < this.params.epsilon) return this.rng.int(n);
    return argmaxRandom(tables.length === 1 ? tables[0] : tables[0].map((q, a) => q + tables[1][a]), this.rng);
  }

  /** Play one episode; true when it went left. gamma = 1. */
  episode(): boolean {
    const { alpha } = this.params;
    const first = this.choose(this.A);
    const coin = () => (this.double ? this.rng.int(2) : 0);
    if (first === RIGHT) {
      const q = this.A[coin()];
      q[RIGHT] += alpha * (0 - q[RIGHT]);
      return false;
    }
    const k = coin();
    const judge = this.double ? 1 - k : k; // who says what the best action of B is worth
    const q = this.A[k];
    q[LEFT] += alpha * (this.B[judge][argmaxRandom(this.B[k], this.rng)] - q[LEFT]);
    const a = this.choose(this.B);
    const b = this.B[coin()];
    b[a] += alpha * (this.rng.normal(MEAN, 1) - b[a]);
    return true;
  }

  /** What it believes going left is worth. The truth is -0.1. */
  get left(): number {
    return this.A.reduce((sum, q) => sum + q[LEFT], 0) / this.A.length;
  }
}

/** Over many runs: how often each episode goes left (in %), and what left is believed to be worth. */
export function runBias(double: boolean, params: BiasParams, episodes: number, runs: number, seed = 0) {
  const wentLeft = new Array<number>(episodes).fill(0);
  const belief = new Array<number>(episodes).fill(0);
  for (let run = 0; run < runs; run++) {
    const learner = new BiasedLearner(double, params, new Rng(seed * 100_003 + run));
    for (let e = 0; e < episodes; e++) {
      if (learner.episode()) wentLeft[e] += 100 / runs;
      belief[e] += learner.left / runs;
    }
  }
  return { wentLeft, belief };
}
