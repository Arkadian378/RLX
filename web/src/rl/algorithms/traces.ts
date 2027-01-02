/**
 * Eligibility traces: SARSA(lambda) and Watkins's Q(lambda) (S&B ch. 12).
 *
 * One-step methods correct only the last action. A trace remembers, for every
 * pair (s, a), how recently it was taken, and the TD error of each step
 * corrects all of them at once, in proportion:
 *
 *     delta   = r + gamma * Q(s', a') - Q(s, a)
 *     E(s, a) = 1                               just taken  (E + 1 if accumulating)
 *     Q       <- Q + alpha * delta * E          every pair with a trace
 *     E       <- gamma * lambda * E             and all of them fade
 *
 * lambda = 0 is one-step SARSA; lambda = 1 is close to Monte Carlo, but learns
 * during the episode instead of waiting for its end.
 */
import type { Params, Transition } from '../agent';
import { Sarsa } from './td';

/** Below this a trace is forgotten: it would change nothing you could see. */
const FADED = 1e-4;

export class SarsaLambda extends Sarsa {
  E: Float64Array[];
  /** The pairs whose trace is not zero, as s * nActions + a. */
  protected active: number[] = [];

  constructor(nStates: number, nActions: number, params: Params, seed?: number) {
    super(nStates, nActions, params, seed);
    this.E = Array.from({ length: nStates }, () => new Float64Array(nActions));
  }

  beginEpisode(state: number): void {
    super.beginEpisode(state);
    this.clear();
  }

  observe(t: Transition): void {
    const { state: s, action: a, reward: r, next: s2 } = t;
    const a2 = t.terminated ? null : this.choose(s2);
    const future = a2 === null ? 0 : this.future(s2, a2);
    const delta = r + this.gamma * future - this.Q[s][a];
    if (this.explain) this.note(s, a, t.terminated ? null : s2, this.numbers(s, a, r, future, delta));
    this.learn(s, a, delta);
    if (a2 !== null && this.cuts(s2, a2)) this.clear();
  }

  /** What the target puts after the reward: the action really taken next. */
  protected future(s2: number, a2: number): number {
    return this.Q[s2][a2];
  }

  /** Whether the trace has to stop here. */
  protected cuts(_s2: number, _a2: number): boolean {
    return false;
  }

  /** Give the error of this step to every pair that led here. */
  private learn(s: number, a: number, delta: number): void {
    const { Q, E, nActions } = this;
    if (E[s][a] === 0) this.active.push(s * nActions + a);
    E[s][a] = this.params.replacing >= 0.5 ? 1 : E[s][a] + 1;
    const fade = this.gamma * this.params.lambda;
    this.active = this.active.filter((key) => {
      const [si, ai] = [Math.floor(key / nActions), key % nActions];
      Q[si][ai] += this.alpha * delta * E[si][ai];
      E[si][ai] *= fade;
      if (E[si][ai] > FADED) return true;
      E[si][ai] = 0;
      return false;
    });
  }

  /** What `learn` is about to do to the pair just taken. Its own trace may be above 1, when they add up. */
  private numbers(s: number, a: number, reward: number, future: number, delta: number): Record<string, number> {
    const trace = this.params.replacing >= 0.5 ? 1 : this.E[s][a] + 1;
    const from = this.Q[s][a];
    return { reward, future, delta, trace, target: from + delta, to: from + this.alpha * delta * trace, pairs: this.active.length + (this.E[s][a] === 0 ? 1 : 0) };
  }

  private clear(): void {
    for (const key of this.active) this.E[Math.floor(key / this.nActions)][key % this.nActions] = 0;
    this.active = [];
  }

  traces(): Float64Array {
    return Float64Array.from(this.E, (e) => Math.max(...e));
  }
}

/**
 * Off-policy, like Q-learning: the target uses the best action. What follows an
 * exploratory action says nothing about the greedy policy, so there the trace is cut.
 */
export class WatkinsQ extends SarsaLambda {
  protected future(s2: number): number {
    return Math.max(...this.Q[s2]);
  }

  protected cuts(s2: number, a2: number): boolean {
    return this.Q[s2][a2] < Math.max(...this.Q[s2]);
  }
}
