/**
 * PPO where an action is a number, not a choice: how hard to push.
 *
 * The policy is a bell curve. The network gives its centre and its width,
 *
 *     a ~ N( mu(s), sigma(s)^2 )
 *
 * and everything else is PPO, line by line: the same ratio, the same clip. Only
 * the probability of an action and its gradient change (see ppo.ts):
 *
 *     ln pi(a|s)           = -(a - mu)^2 / (2 sigma^2) - ln sigma + constant
 *     d ln pi / d mu       = (a - mu) / sigma^2
 *     d ln pi / d ln sigma = (a - mu)^2 / sigma^2 - 1
 */
import type { Obs, Params } from '../agent';
import type { ControlEnv } from '../control';
import { PPO } from './ppo';

/** ln sigma when the network says 0, and its limits: never a spike, never a flat line. */
const START = -0.5;
const [NARROW, WIDE] = [-3, 0.5];

export class GaussianPPO extends PPO {
  constructor(env: ControlEnv, params: Params, seed?: number) {
    super(env, params, seed, ['centre', 'width']);
  }

  /** The bell curve of a state. */
  bell(state: Obs): { mu: number; sigma: number; free: boolean } {
    const [mu, width] = this.actor.forward(this.senses.of(state));
    const ln = Math.max(NARROW, Math.min(WIDE, START + width));
    return { mu, sigma: Math.exp(ln), free: ln === START + width };
  }

  act(state: Obs, greedy = false): number {
    const { mu, sigma } = this.bell(state);
    return greedy ? mu : this.rng.normal(mu, sigma);
  }

  protected chance(state: Obs, action: number): number {
    const { mu, sigma } = this.bell(state);
    return Math.exp(-((action - mu) ** 2) / (2 * sigma ** 2)) / (sigma * Math.sqrt(2 * Math.PI));
  }

  protected push(state: Obs, action: number, weight: number, beta: number): void {
    const { mu, sigma, free } = this.bell(state);
    const z = (action - mu) / sigma;
    // The entropy of a bell curve is ln sigma plus a constant. At its limits the width stays where it is.
    this.actor.backward([(-weight * z) / sigma, free ? -weight * (z * z - 1) - beta : 0]);
  }
}
