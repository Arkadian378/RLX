/**
 * The deadly triad (S&B 11.2-11.3), in Baird's counterexample.
 *
 * Seven states, and every reward is 0: the value of everything is 0. The dashed action
 * goes to one of the six upper states, the solid one to the seventh. The target policy
 * always takes solid. Three ingredients, each harmless without the others:
 *
 *     function approximation   eight weights shared by seven states:
 *                              v(s) = 2 w_s + w_8 above, v(7) = w_7 + 2 w_8
 *     bootstrapping            the target of an update is gamma * v(s'), a guess
 *     off-policy training      the behaviour takes dashed 6 times in 7
 *
 * With all three, semi-gradient TD(0) sends the weights to infinity:
 *
 *     w <- w + alpha * rho * delta * x(s)          delta = gamma * v(s') - v(s)
 *
 * TDC (S&B 11.7) keeps the three of them and is stable: it corrects the step with a
 * second set of weights, u, which learns to predict delta.
 *
 *     w <- w + alpha * rho * (delta * x(s) - gamma * x(s') * (u . x(s)))
 *     u <- u + beta  * rho * (delta - u . x(s)) * x(s)
 */
import { Rng } from '../random';

export const STATES = 7;
/** The state the solid action leads to. */
export const LAST = STATES - 1;

export interface Legs {
  approximation: boolean;
  bootstrapping: boolean;
  offPolicy: boolean;
}
export const ALL_LEGS: Legs = { approximation: true, bootstrapping: true, offPolicy: true };

export interface TriadParams {
  alpha: number;
  beta: number;
  gamma: number;
}

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0);

/** x(s): with approximation the features of the book, without it one weight for each state. */
function features(s: number, approximation: boolean): number[] {
  if (!approximation) return Array.from({ length: STATES }, (_, i) => (i === s ? 1 : 0));
  const x = new Array<number>(STATES + 1).fill(0);
  x[s] = s === LAST ? 1 : 2;
  x[STATES] = s === LAST ? 2 : 1;
  return x;
}

export interface TriadStep {
  state: number;
  next: number;
  solid: boolean;
  rho: number;
  delta: number;
}

export class Triad {
  readonly x: number[][];
  w: number[];
  /** The second weights, for the correction only. */
  u: number[];
  state: number;
  steps = 0;
  last: TriadStep | null = null;
  private readonly rng: Rng;

  constructor(
    readonly legs: Legs,
    readonly params: TriadParams,
    readonly corrected = false,
    seed?: number,
  ) {
    this.rng = new Rng(seed);
    this.x = Array.from({ length: STATES }, (_, s) => features(s, legs.approximation));
    // The weights the book starts from, and the same values when every state has its own.
    const book = [1, 1, 1, 1, 1, 1, 10, 1];
    this.w = legs.approximation ? book : Array.from({ length: STATES }, (_, s) => dot(features(s, true), book));
    this.u = this.w.map(() => 0);
    this.state = this.rng.int(STATES);
  }

  value(s: number): number {
    return dot(this.w, this.x[s]);
  }

  get values(): number[] {
    return this.x.map((_, s) => this.value(s));
  }

  /** The weight that is farthest from 0. */
  get size(): number {
    return Math.max(...this.w.map(Math.abs));
  }

  step(): TriadStep {
    const { alpha, beta, gamma } = this.params;
    const { bootstrapping, offPolicy } = this.legs;
    const s = this.state;
    // On-policy the behaviour is the target: always solid. Off-policy, 1 time in 7.
    const solid = !offPolicy || this.rng.int(STATES) === 0;
    const rho = !offPolicy ? 1 : solid ? STATES : 0;
    const next = solid ? LAST : this.rng.int(LAST);
    // Without bootstrapping the target is the return that really follows: with no rewards, 0.
    const target = bootstrapping ? gamma * this.value(next) : 0;
    const delta = target - this.value(s);
    const [x, x2] = [this.x[s], this.x[next]];
    const expected = this.corrected && bootstrapping ? dot(this.u, x) : 0;
    this.w = this.w.map((w, i) => w + alpha * rho * (delta * x[i] - gamma * x2[i] * expected));
    if (this.corrected) this.u = this.u.map((u, i) => u + beta * rho * (delta - expected) * x[i]);
    this.state = next;
    this.steps++;
    return (this.last = { state: s, next, solid, rho, delta });
  }
}
