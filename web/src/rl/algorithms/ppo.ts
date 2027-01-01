/**
 * PPO with the clipped objective (Schulman et al. 2017).
 *
 * A2C uses a batch once and throws it away. PPO goes over it several times,
 * and stops the policy from moving too far from the one that collected it:
 *
 *     rho_t = pi(a_t|s_t; theta) / pi_old(a_t|s_t)
 *     L     = mean of min( rho_t * A_t,  clip(rho_t, 1 - eps, 1 + eps) * A_t )
 *
 * When rho has already left [1 - eps, 1 + eps] in the direction A_t asks for,
 * the min picks the clipped term, which is constant: no gradient, no push.
 * A_t is the generalised advantage estimate (see `gae`), normalised.
 */
import type { Obs, Transition } from '../agent';
import { gae, normalised, policyGradient, shuffled } from '../nn';
import { ActorCritic } from './actor_critic';

const MINIBATCH = 32;

/**
 * dL/d(ln pi) for one step: rho * A where the min is the unclipped term, 0 where
 * it is the clipped one (because grad rho = rho * grad ln pi).
 */
export function clippedWeight(rho: number, A: number, eps: number): number {
  const clipped = Math.max(1 - eps, Math.min(1 + eps, rho));
  return rho * A <= clipped * A ? rho * A : 0;
}

export class PPO extends ActorCritic {
  private steps: (Transition<Obs> & { pOld: number })[] = [];

  /** pi(a|s). */
  protected chance(state: Obs, action: number): number {
    return this.probs(state)[action];
  }

  /** Go up weight * ln pi(a|s) + beta * H(pi). */
  protected push(state: Obs, action: number, weight: number, beta: number): void {
    this.actor.backward(policyGradient(this.probs(state), action, weight, beta));
  }

  observe(t: Transition<Obs>): void {
    this.steps.push({ ...t, pOld: this.chance(t.state, t.action) });
    if (this.steps.length >= Math.round(this.params.horizon)) this.update();
  }

  private update(): void {
    const { gamma, lambda, lr, clip, entropy } = this.params;
    const { steps } = this;
    const v = steps.map((t) => this.V(t.state));
    const advantages = gae(
      steps.map((t, i) => ({ ...t, v: v[i], vNext: this.V(t.next), end: t.terminated || t.truncated })),
      gamma,
      lambda,
    );
    const returns = advantages.map((A, i) => A + v[i]); // what the critic learns
    const A = normalised(advantages);

    for (let epoch = 0; epoch < Math.round(this.params.epochs); epoch++) {
      const order = shuffled(steps.length, this.rng);
      for (let from = 0; from < order.length; from += MINIBATCH) {
        const batch = order.slice(from, from + MINIBATCH);
        for (const i of batch) {
          const { state, action, pOld } = steps[i];
          const weight = clippedWeight(this.chance(state, action) / pOld, A[i], clip);
          this.push(state, action, weight / batch.length, entropy / batch.length);
          this.critic.backward([(this.V(state) - returns[i]) / batch.length]);
        }
        this.actor.step(lr);
        this.critic.step(lr);
      }
    }
    this.steps = [];
  }
}
