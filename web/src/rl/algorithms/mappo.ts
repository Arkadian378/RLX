/**
 * MAPPO, multi-agent PPO (Yu et al. 2022): centralised critic, decentralised actors.
 *
 * While training nothing forbids looking at everything, so the critic V(s) sees
 * the full state and learns the value of the whole team. The policies only see
 * their own observation, because that is all they will have when they act:
 *
 *     A_t   from V(s) and the team's reward, with GAE: the same for every agent
 *     rho_t = pi_i(a_i|o_i; theta_i) / pi_i,old(a_i|o_i)
 *     L_i   = mean of min( rho_t * A_t,  clip(rho_t, 1 - eps, 1 + eps) * A_t )
 *
 * Seen by this critic the others are not noise any more: it knows where they are.
 */
import type { NetworkInfo, Params } from '../agent';
import { HIDDEN, MLP, gae, normalised, policyGradient, shuffled, softmax, type Features } from '../nn';
import { argmaxRandom } from '../random';
import { TEAM_ACTIONS, TeamAgent, sum, type TeamEnv, type TeamTransition } from '../team';
import { clippedWeight } from './ppo';

const MINIBATCH = 32;

export class MAPPO extends TeamAgent {
  /** One policy per agent, on its own observation. */
  readonly actors: MLP[];
  /** One critic for the team, on the full state. */
  readonly critic: MLP;
  private steps: (TeamTransition & { pOld: number[] })[] = [];

  constructor(env: TeamEnv, params: Params, seed?: number) {
    super(env, params, seed);
    this.actors = env.homes.map(() => new MLP([env.obsSize, ...HIDDEN, env.nActions], this.rng));
    this.critic = new MLP([env.stateSize, ...HIDDEN, 1], this.rng);
  }

  networks(): NetworkInfo[] {
    return [
      ...this.actors.map((net, i): NetworkInfo => ({ name: `policy ${i + 1}`, net, inputs: this.inputs.obs, outputs: [...TEAM_ACTIONS], of: i })),
      { name: 'critic', net: this.critic, inputs: this.inputs.state, outputs: ['V'], of: 'state' },
    ];
  }

  policyOf(i: number, obs: Features): Float64Array {
    return softmax(this.actors[i].forward(obs));
  }

  valueOf(_i: number, _obs: Features, state: Features): number {
    return this.critic.forward(state)[0];
  }

  actOne(i: number, obs: Features, greedy: boolean): number {
    const pi = this.policyOf(i, obs);
    return greedy ? argmaxRandom(pi, this.rng) : this.rng.categorical(pi);
  }

  observe(t: TeamTransition): void {
    this.steps.push({ ...t, pOld: t.actions.map((a, i) => this.policyOf(i, t.now.obs[i])[a]) });
    if (this.steps.length >= Math.round(this.params.horizon)) this.update();
  }

  private update(): void {
    const { gamma, lambda, lr, clip, entropy } = this.params;
    const { steps, critic } = this;
    const v = steps.map((t) => critic.forward(t.now.state)[0]);
    const advantages = gae(
      steps.map((t, k) => ({
        reward: sum(t.rewards),
        v: v[k],
        vNext: critic.forward(t.next.state)[0],
        terminated: t.terminated,
        end: t.terminated || t.truncated,
      })),
      gamma,
      lambda,
    );
    const returns = advantages.map((A, k) => A + v[k]);
    const A = normalised(advantages);

    for (let epoch = 0; epoch < Math.round(this.params.epochs); epoch++) {
      const order = shuffled(steps.length, this.rng);
      for (let from = 0; from < order.length; from += MINIBATCH) {
        const batch = order.slice(from, from + MINIBATCH);
        for (const k of batch) {
          const { now, actions, pOld } = steps[k];
          for (let i = 0; i < this.nAgents; i++) {
            if (now.home[i]) continue; // it did not choose anything
            const pi = this.policyOf(i, now.obs[i]);
            const weight = clippedWeight(pi[actions[i]] / pOld[i], A[k], clip);
            this.actors[i].backward(policyGradient(pi, actions[i], weight / batch.length, entropy / batch.length));
          }
          critic.backward([(critic.forward(now.state)[0] - returns[k]) / batch.length]);
        }
        for (const actor of this.actors) actor.step(lr);
        critic.step(lr);
      }
    }
    this.steps = [];
  }
}
