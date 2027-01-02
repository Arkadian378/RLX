/**
 * On-policy first-visit Monte Carlo control (S&B 5.4).
 *
 * No bootstrapping: wait for the episode to end, compute the return that
 * really followed each pair, and move Q(s, a) toward it. The episode is walked
 * backwards so the return builds up one step at a time: G <- gamma * G + R.
 *
 * The book averages all returns (step 1/N); here the step is a constant alpha,
 * because the policy keeps improving and old returns describe a worse policy.
 */
import { TabularAgent, type Transition } from '../agent';

export class MonteCarloControl extends TabularAgent {
  episode: { state: number; action: number; reward: number }[] = [];

  beginEpisode(_state: number): void {
    this.episode = [];
  }

  observe(t: Transition): void {
    this.episode.push({ state: t.state, action: t.action, reward: t.reward });
  }

  endEpisode(): void {
    // Where each pair is visited first: only that visit counts.
    const first = new Map<number, number>();
    this.episode.forEach(({ state, action }, i) => {
      const key = state * this.nActions + action;
      if (!first.has(key)) first.set(key, i);
    });

    let G = 0;
    for (let i = this.episode.length - 1; i >= 0; i--) {
      const { state: s, action: a, reward: r } = this.episode[i];
      G = this.gamma * G + r;
      if (first.get(s * this.nActions + a) !== i) continue;
      this.note(s, a, null, { target: G }, this.episode.slice(i).map((t) => t.reward));
      this.Q[s][a] += this.alpha * (G - this.Q[s][a]);
    }
    this.episode = [];
  }
}
