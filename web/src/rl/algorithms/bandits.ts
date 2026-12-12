/**
 * k-armed bandits (S&B chapter 2): one state, k arms, the whole problem is exploration.
 *
 *  - epsilon-greedy explores blindly: a random arm with probability epsilon;
 *  - UCB explores where it is least sure: a bonus for rarely pulled arms;
 *  - the gradient bandit learns preferences and samples from their softmax.
 */
import { Rng, argmaxRandom } from '../random';

/** The 10-armed testbed of S&B 2.3: q*(a) ~ N(0, 1), each pull pays N(q*(a), 1). */
export class BanditTestbed {
  readonly k: number;
  readonly qStar: Float64Array;
  private rng: Rng;

  constructor(k = 10, seed?: number, meanShift = 0) {
    this.k = k;
    this.rng = new Rng(seed);
    this.qStar = Float64Array.from({ length: k }, () => this.rng.normal() + meanShift);
  }

  get optimalArm(): number {
    let best = 0;
    for (let a = 1; a < this.k; a++) if (this.qStar[a] > this.qStar[best]) best = a;
    return best;
  }

  pull(arm: number): number {
    return this.rng.normal(this.qStar[arm], 1);
  }
}

export abstract class BanditAgent {
  readonly k: number;
  rng: Rng;
  params: Record<string, number>;
  /** Estimated value of each arm (sample average). */
  Q: Float64Array;
  /** Pulls of each arm. */
  N: Float64Array;

  constructor(k: number, params: Record<string, number>, seed?: number) {
    this.k = k;
    this.params = params;
    this.rng = new Rng(seed);
    this.Q = new Float64Array(k).fill(params.initial ?? 0);
    this.N = new Float64Array(k);
  }

  abstract act(): number;

  update(arm: number, reward: number): void {
    this.record(arm, reward);
  }

  /** Incremental sample average, S&B eq. 2.3: Q <- Q + (R - Q) / N. */
  protected record(arm: number, reward: number): void {
    this.N[arm] += 1;
    this.Q[arm] += (reward - this.Q[arm]) / this.N[arm];
  }

  /** Probability of pulling each arm next, for the bars. */
  abstract probs(): Float64Array;
}

export class EpsilonGreedy extends BanditAgent {
  act(): number {
    if (this.rng.random() < this.params.epsilon) return this.rng.int(this.k);
    return argmaxRandom(this.Q, this.rng);
  }

  probs(): Float64Array {
    const eps = this.params.epsilon;
    const best = Math.max(...this.Q);
    const ties = this.Q.filter((q) => q === best).length;
    return this.Q.map((q) => eps / this.k + (q === best ? (1 - eps) / ties : 0));
  }
}

/** S&B 2.7: pull argmax_a Q(a) + c sqrt(ln t / N(a)); arms never pulled come first. */
export class UCB extends BanditAgent {
  t = 0;

  scores(): Float64Array {
    const t = this.t + 1;
    return this.Q.map((q, a) => (this.N[a] === 0 ? Infinity : q + this.params.c * Math.sqrt(Math.log(t) / this.N[a])));
  }

  act(): number {
    return argmaxRandom(this.scores(), this.rng);
  }

  update(arm: number, reward: number): void {
    this.t += 1;
    this.record(arm, reward);
  }

  probs(): Float64Array {
    const s = this.scores();
    const best = Math.max(...s);
    const ties = s.filter((v) => v === best).length;
    return s.map((v) => (v === best ? 1 / ties : 0));
  }
}

/**
 * S&B 2.8: preferences H(a), pi = softmax(H). After each reward R, with the
 * average reward so far as a baseline:
 *
 *     H(a) += alpha (R - baseline) (1{a = A} - pi(a))
 */
export class GradientBandit extends BanditAgent {
  H: Float64Array;
  baseline = 0;

  constructor(k: number, params: Record<string, number>, seed?: number) {
    super(k, params, seed);
    this.H = new Float64Array(k);
  }

  probs(): Float64Array {
    const max = Math.max(...this.H);
    const e = this.H.map((h) => Math.exp(h - max)); // shift by max: no overflow
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / sum);
  }

  act(): number {
    return this.rng.categorical(this.probs());
  }

  update(arm: number, reward: number): void {
    this.record(arm, reward);
    const t = this.N.reduce((a, b) => a + b, 0);
    // The book's baseline is the mean of the rewards *before* this one, R_1 for the first.
    if (t === 1) this.baseline = reward;
    const pi = this.probs();
    const step = this.params.alpha * (reward - this.baseline);
    for (let a = 0; a < this.k; a++) this.H[a] += step * ((a === arm ? 1 : 0) - pi[a]);
    this.baseline += (reward - this.baseline) / t;
  }
}

/** Play `steps` pulls; the rewards and whether each pull was the best arm. */
export function runTestbed(agent: BanditAgent, bandit: BanditTestbed, steps: number) {
  const rewards = new Float64Array(steps);
  const optimal = new Uint8Array(steps);
  const best = bandit.optimalArm;
  for (let t = 0; t < steps; t++) {
    const a = agent.act();
    const r = bandit.pull(a);
    agent.update(a, r);
    rewards[t] = r;
    optimal[t] = a === best ? 1 : 0;
  }
  return { rewards, optimal };
}
