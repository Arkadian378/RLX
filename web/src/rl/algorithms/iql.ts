/**
 * Independent Q-learning (Tan 1993).
 *
 * The simplest way to have many learners: give each one its own Q-learning,
 * its own reward, and let it treat the others as part of the world.
 *
 *     Q_i(o_i, a_i) <- Q_i(o_i, a_i) + alpha * [ r_i + gamma * max_a' Q_i(o_i', a') - Q_i(o_i, a_i) ]
 *
 * The catch: the others are learning too, so the world each agent sees keeps
 * changing under its feet, and nothing guarantees that this converges.
 *
 * Q_i is a table with one row per observation, created when first seen.
 */
import { epsilonGreedy } from '../agent';
import type { Features } from '../nn';
import { argmaxRandom } from '../random';
import { TeamAgent, type TeamTransition } from '../team';

export class IndependentQLearning extends TeamAgent {
  /** One table per agent, from observation to the values of the actions. */
  readonly tables = Array.from({ length: this.nAgents }, () => new Map<string, Float64Array>());

  Q(i: number, obs: Features): Float64Array {
    const key = obs.join();
    let row = this.tables[i].get(key);
    if (!row) this.tables[i].set(key, (row = new Float64Array(this.nActions)));
    return row;
  }

  actOne(i: number, obs: Features, greedy: boolean): number {
    if (!greedy && this.rng.random() < this.params.epsilon) return this.rng.int(this.nActions);
    return argmaxRandom(this.Q(i, obs), this.rng);
  }

  observe({ now, actions, rewards, next, terminated }: TeamTransition): void {
    const { alpha, gamma } = this.params;
    for (let i = 0; i < this.nAgents; i++) {
      if (now.home[i] || !this.learns(i)) continue; // its own episode is already over
      const future = next.home[i] || terminated ? 0 : Math.max(...this.Q(i, next.obs[i]));
      const q = this.Q(i, now.obs[i]);
      q[actions[i]] += alpha * (rewards[i] + gamma * future - q[actions[i]]);
    }
  }

  /** Everybody does, here. */
  protected learns(_i: number): boolean {
    return true;
  }

  qOf(i: number, obs: Features): Float64Array {
    return this.tables[i].get(obs.join()) ?? new Float64Array(this.nActions);
  }

  policyOf(i: number, obs: Features): Float64Array {
    return epsilonGreedy(this.qOf(i, obs), this.params.epsilon);
  }

  valueOf(i: number, obs: Features): number {
    return Math.max(...this.qOf(i, obs));
  }
}
