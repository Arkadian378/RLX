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
  protected seen: number[] = [];

  get planningSteps() {
    return Math.max(0, Math.round(this.params.planningSteps));
  }

  observe(t: Transition): void {
    this.update(t.state, t.action, t.reward, t.next, t.terminated); // (d)
    this.remember(t); // (e)
    for (let i = 0; i < this.planningSteps; i++) {
      // (f)
      const key = this.seen[this.rng.int(this.seen.length)];
      const m = this.model.get(key)!;
      this.update(m.s, m.a, m.r + this.bonus(key), m.s2, m.done);
    }
  }

  /** Write a real step in the model. Returns its key. */
  protected remember({ state: s, action: a, reward: r, next: s2, terminated }: Transition): number {
    const key = s * this.nActions + a;
    if (!this.model.has(key)) this.seen.push(key);
    this.model.set(key, { s, a, r, s2, done: terminated });
    return key;
  }

  /** Extra reward of a replayed pair: none here, curiosity in Dyna-Q+. */
  protected bonus(_key: number): number {
    return 0;
  }
}

/**
 * Dyna-Q+ (S&B 8.3): for worlds that change.
 *
 * A model can be out of date, and an agent that trusts it never finds out. So
 * a replayed pair earns a little more the longer it has not been tried for real:
 *
 *     r + kappa * sqrt(tau)        tau = real steps since (s, a) was last taken
 *
 * Actions never tried in a known state can be replayed too: the model starts by
 * imagining that they lead back to the same state, with reward 0.
 */
export class DynaQPlus extends DynaQ {
  private now = 0;
  private lastTried = new Map<number, number>();

  protected remember(t: Transition): number {
    this.now++;
    for (let a = 0; a < this.nActions; a++) {
      const key = t.state * this.nActions + a;
      if (this.model.has(key)) continue;
      this.seen.push(key);
      this.model.set(key, { s: t.state, a, r: 0, s2: t.state, done: false });
      this.lastTried.set(key, this.now);
    }
    const key = super.remember(t);
    this.lastTried.set(key, this.now);
    return key;
  }

  protected bonus(key: number): number {
    return this.params.kappa * Math.sqrt(this.now - this.lastTried.get(key)!);
  }
}
