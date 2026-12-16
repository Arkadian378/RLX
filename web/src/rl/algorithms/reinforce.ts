/**
 * REINFORCE, with or without a baseline (S&B 13.3 and 13.4).
 *
 * No Q and no epsilon: the network gives the probability of each action, and
 * the agent samples from it. When the episode is over, every action taken is
 * made more likely, in proportion to the return that followed it:
 *
 *     theta <- theta + alpha * gamma^t * (G_t - b(S_t)) * grad ln pi(A_t | S_t, theta)
 *
 * The baseline b is a second network that learns V(s). It does not change the
 * direction of the update on average, but it makes it much less noisy: what
 * counts is whether the return was better than usual. With the slider on 0,
 * b = 0 and this is plain REINFORCE (V is still learned, only to be shown).
 *
 * The step is taken by Adam, on the sum over the episode.
 */
import type { Transition } from '../agent';
import { policyGradient } from '../nn';
import { ActorCritic } from './actor_critic';

export class Reinforce extends ActorCritic {
  private episode: Transition[] = [];

  beginEpisode(_state: number): void {
    this.episode = [];
  }

  observe(t: Transition): void {
    this.episode.push(t);
  }

  endEpisode(): void {
    const { gamma, lr, baseline } = this.params;
    let G = 0;
    for (let t = this.episode.length - 1; t >= 0; t--) {
      const { state, action, reward } = this.episode[t];
      G = reward + gamma * G;
      const v = this.critic.forward(this.x[state])[0];
      const b = baseline >= 0.5 ? v : 0;
      this.actor.backward(policyGradient(this.probs(state), action, gamma ** t * (G - b)));
      this.critic.backward([(v - G) / this.episode.length]); // down the gradient of (V - G)^2 / 2
    }
    this.actor.step(lr);
    this.critic.step(lr);
    this.episode = [];
  }
}
