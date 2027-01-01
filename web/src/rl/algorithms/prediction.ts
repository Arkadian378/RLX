/**
 * Prediction: how good is every state, for a policy that never changes?
 *
 * The random walk of S&B Example 6.2. Start in the middle, step left or right with
 * the same probability, +1 for leaving on the right, 0 on the left. The true value
 * of a state is the probability of leaving on the right.
 *
 *     TD(0)         V(S_t) <- V(S_t) + alpha * (R + gamma * V(S_{t+1}) - V(S_t))    at every step
 *     Monte Carlo   V(S_t) <- V(S_t) + alpha * (G_t - V(S_t))                       when the episode ends
 *
 * With gamma = 1 and a reward only at the end, G_t is simply that reward.
 */
import { Rng } from '../random';

export type Method = 'td' | 'mc';

/** One step of the walk. `next` is null when it has left. */
export interface WalkStep {
  state: number;
  reward: number;
  next: number | null;
}

export class RandomWalk {
  state: number;
  private readonly rng: Rng;

  constructor(
    readonly n = 5,
    seed?: number,
  ) {
    this.rng = new Rng(seed);
    this.state = this.start;
  }

  get start(): number {
    return (this.n - 1) / 2;
  }

  /** The probability of leaving on the right, from each state. */
  get truth(): number[] {
    return Array.from({ length: this.n }, (_, s) => (s + 1) / (this.n + 1));
  }

  /** One move; after the last one of an episode, back to the middle. */
  step(): WalkStep {
    const { state } = this;
    const to = state + (this.rng.random() < 0.5 ? -1 : 1);
    const out = to < 0 || to >= this.n;
    this.state = out ? this.start : to;
    return { state, reward: to >= this.n ? 1 : 0, next: out ? null : to };
  }
}

export class Predictor {
  /** Every state starts at 0.5, as in the book. */
  V: number[];
  episodes = 0;
  /** What changed last: a state, what it was pulled toward, and its value before and after. */
  lastUpdates: { state: number; target: number; from: number; to: number }[] = [];
  /** The steps of this episode: Monte Carlo has to keep them, TD forgets them. */
  private path: number[] = [];

  constructor(
    readonly method: Method,
    n: number,
    public alpha: number,
  ) {
    this.V = new Array(n).fill(0.5);
  }

  observe({ state, reward, next }: WalkStep): void {
    this.lastUpdates = [];
    if (this.method === 'td') this.update(state, reward + (next === null ? 0 : this.V[next]));
    else this.path.push(state);
    if (next !== null) return;
    for (const s of this.path) this.update(s, reward); // the return that followed every step
    this.path = [];
    this.episodes++;
  }

  private update(state: number, target: number): void {
    const from = this.V[state];
    this.V[state] += this.alpha * (target - from);
    this.lastUpdates.push({ state, target, from, to: this.V[state] });
  }
}

/** Root mean square error over the states. */
export function rmsError(V: readonly number[], truth: readonly number[]): number {
  return Math.sqrt(V.reduce((sum, v, s) => sum + (v - truth[s]) ** 2, 0) / V.length);
}

/** The error after each episode, averaged over many walks: the right side of the figure in Example 6.2. */
export function averageError(method: Method, alpha: number, n: number, episodes: number, runs: number): number[] {
  const error = new Array<number>(episodes + 1).fill(0);
  for (let run = 0; run < runs; run++) {
    const walk = new RandomWalk(n, 1000 + run);
    const { truth } = walk;
    const p = new Predictor(method, n, alpha);
    error[0] += rmsError(p.V, truth) / runs;
    while (p.episodes < episodes) {
      const step = walk.step();
      p.observe(step);
      if (step.next === null) error[p.episodes] += rmsError(p.V, truth) / runs;
    }
  }
  return error;
}
