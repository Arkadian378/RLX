/**
 * n-step SARSA (S&B 7.2).
 *
 * The target for the pair visited n steps ago is
 *
 *     G = R_1 + gamma R_2 + ... + gamma^(n-1) R_n + gamma^n Q(S_n, A_n)
 *
 * so a reward travels back n states in one update. n = 1 is SARSA; n longer
 * than the episode is Monte Carlo.
 */
import { TabularAgent, type Transition } from '../agent';

export class NStepSarsa extends TabularAgent {
  /** Transitions not yet used for an update, oldest first (at most n). */
  buffer: Transition[] = [];
  private nextAction: number | null = null;
  private nextState: number | null = null;

  get n() {
    return Math.max(1, Math.round(this.params.n));
  }

  beginEpisode(_state: number): void {
    this.buffer = [];
    this.nextAction = this.nextState = null;
  }

  act(state: number, greedy = false): number {
    if (!greedy && this.nextAction !== null && state === this.nextState) {
      const a = this.nextAction;
      this.nextAction = this.nextState = null;
      return a;
    }
    return super.act(state, greedy);
  }

  observe(t: Transition): void {
    this.buffer.push(t);
    if (!t.terminated) {
      this.nextState = t.next;
      this.nextAction = super.act(t.next); // A_{t+1}
    }
    // `>=` rather than `===`: n may have been lowered with a slider mid-episode.
    while (this.buffer.length >= this.n) this.updateOldest();
  }

  /** The pairs left when the episode ends see fewer than n rewards. */
  endEpisode(): void {
    while (this.buffer.length) this.updateOldest();
  }

  private updateOldest(): void {
    let G = 0;
    let discount = 1;
    for (const t of this.buffer) {
      G += discount * t.reward;
      discount *= this.gamma;
    }
    const last = this.buffer[this.buffer.length - 1];
    const future = last.terminated || this.nextAction === null ? 0 : this.Q[last.next][this.nextAction];
    G += discount * future; // bootstrap from (S_n, A_n)
    const { state: s, action: a } = this.buffer[0];
    this.note(s, a, last.terminated ? null : last.next, { future, target: G }, this.buffer.map((t) => t.reward));
    this.buffer.shift();
    this.Q[s][a] += this.alpha * (G - this.Q[s][a]);
  }
}
