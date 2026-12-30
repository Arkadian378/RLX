/**
 * A2C, advantage actor-critic: the synchronous form of A3C (Mnih et al. 2016).
 *
 * REINFORCE waits for the end of the episode; A2C plays n steps and lets the
 * critic guess the rest:
 *
 *     G_t = r_t + gamma r_{t+1} + ... + gamma^k V(s_{t+k})     the n-step return
 *     A_t = G_t - V(s_t)                                       better or worse than expected?
 *
 *     actor    up   A_t * ln pi(a_t|s_t) + beta * H(pi(.|s_t))
 *     critic   down (G_t - V(s_t))^2
 *
 * The entropy bonus H keeps the policy from settling before it has explored.
 * The paper runs many copies of the world in parallel; here there is one, the
 * one you are watching.
 */
import type { Obs, Transition } from '../agent';
import { policyGradient } from '../nn';
import { ActorCritic } from './actor_critic';

export class A2C extends ActorCritic {
  private steps: Transition<Obs>[] = [];

  observe(t: Transition<Obs>): void {
    this.steps.push(t);
    if (t.terminated || t.truncated || this.steps.length >= Math.round(this.params.n)) this.update();
  }

  private update(): void {
    const { gamma, lr, entropy } = this.params;
    const n = this.steps.length;
    const last = this.steps[n - 1];
    let G = last.terminated ? 0 : this.V(last.next); // the critic's guess of everything after
    for (let t = n - 1; t >= 0; t--) {
      const { state, action, reward } = this.steps[t];
      G = reward + gamma * G;
      const v = this.V(state);
      const advantage = G - v;
      this.actor.backward(policyGradient(this.probs(state), action, advantage / n, entropy / n));
      this.critic.backward([-advantage / n]);
    }
    this.actor.step(lr);
    this.critic.step(lr);
    this.steps = [];
  }
}
