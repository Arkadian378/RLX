/**
 * Prioritized sweeping (S&B 8.4).
 *
 * Dyna-Q replays pairs at random, and most of those updates change nothing.
 * Prioritized sweeping keeps a queue of the pairs whose value is most wrong:
 *
 *     P = | r + gamma * max_a Q(s', a) - Q(s, a) |        queue (s, a) if P > theta
 *
 * and `planningSteps` times takes the first, updates it, and looks at the pairs
 * that lead to its state: their value may be wrong now too. So good news runs
 * backwards from where it happened, instead of being found by chance.
 */
import type { Transition } from '../agent';
import { DynaQ } from './dyna';

export class PrioritizedSweeping extends DynaQ {
  /** How wrong each queued pair is. */
  private queue = new Map<number, number>();
  /** The pairs seen to lead to each state. */
  private into = new Map<number, Set<number>>();

  observe(t: Transition): void {
    const { state: s, action: a, next: s2 } = t;
    const key = this.remember(t);
    if (!this.into.has(s2)) this.into.set(s2, new Set());
    this.into.get(s2)!.add(key);
    this.consider(s * this.nActions + a);

    for (let i = 0; i < this.planningSteps && this.queue.size; i++) {
      const first = this.pop();
      const m = this.model.get(first)!;
      this.update(m.s, m.a, m.r, m.s2, m.done);
      for (const before of this.into.get(m.s) ?? []) if (this.model.get(before)!.s2 === m.s) this.consider(before);
    }
  }

  /** Queue a pair if its value is wrong enough. */
  private consider(key: number): void {
    const { s, a, r, s2, done } = this.model.get(key)!;
    const P = Math.abs(r + (done ? 0 : this.gamma * Math.max(...this.Q[s2])) - this.Q[s][a]);
    if (P > this.params.theta) this.queue.set(key, Math.max(P, this.queue.get(key) ?? 0));
  }

  /** The most urgent pair. */
  private pop(): number {
    let best = -1;
    let most = -Infinity;
    for (const [key, P] of this.queue) if (P > most) [best, most] = [key, P];
    this.queue.delete(best);
    return best;
  }
}
