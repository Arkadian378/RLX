/**
 * Tabular Dyna-Q (S&B 8.2): Q-learning that remembers what the world did and replays it.
 *
 *     (d) direct RL       Q-learning update on the real step;
 *     (e) model learning  model(s, a) = (r, s', terminated);
 *     (f) planning        `planningSteps` times: a remembered pair, its remembered
 *                         outcome, one more Q-learning update.
 *
 * The model is learned from experience: Dyna-Q never reads env.P.
 */
import type { Transition } from '../agent';
import { QLearning } from './td';

export class DynaQ extends QLearning {
  model = new Map<number, { s: number; a: number; r: number; s2: number; done: boolean }>();
  private seen: number[] = [];

  get planningSteps() {
    return Math.max(0, Math.round(this.params.planningSteps));
  }

  observe(t: Transition): void {
    const { state: s, action: a, reward: r, next: s2 } = t;
    this.update(s, a, r, s2, t.terminated); // (d)

    const key = s * this.nActions + a; // (e)
    if (!this.model.has(key)) this.seen.push(key);
    this.model.set(key, { s, a, r, s2, done: t.terminated });

    for (let i = 0; i < this.planningSteps; i++) {
      // (f)
      const m = this.model.get(this.seen[this.rng.int(this.seen.length)])!;
      this.update(m.s, m.a, m.r, m.s2, m.done);
    }
  }
}
