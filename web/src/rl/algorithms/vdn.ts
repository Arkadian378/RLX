/**
 * VDN, value-decomposition networks (Sunehag et al. 2018).
 *
 * The team gets one reward, so it learns one value, Q_tot. But Q_tot is built
 * from one network per agent, so that each can act alone:
 *
 *     Q_tot(o, a) = sum over i of Q_i(o_i, a_i)
 *
 * Since it is a sum, the best joint action is each agent's own best action.
 * Learning is DQN on Q_tot, with a replay buffer and a target network:
 *
 *     ( r + gamma * max_a' Q_tot(o', a'; theta^-) - Q_tot(o, a; theta) )^2
 *
 * and the gradient tells every Q_i its share. The paper uses recurrent networks
 * on the history tau_i; here each agent works from what it sees now.
 *
 * QMIX only changes how the Q_i are put together: it overrides `mix`,
 * `mixBackward`, `sync` and `stepMixer`.
 */
import { epsilonGreedy, type NetworkInfo, type Params } from '../agent';
import { HIDDEN, MLP, ReplayBuffer, largest, type Features } from '../nn';
import { argmaxRandom } from '../random';
import { TEAM_ACTIONS, TeamAgent, sum, type TeamTransition, type TeamWorld } from '../team';
import { clip } from './dqn';

const CAPACITY = 10_000;

export class VDN extends TeamAgent {
  /** One network per agent, from its observation to the values of its actions. */
  readonly nets: MLP[];
  readonly targets: MLP[];
  readonly memory = new ReplayBuffer<TeamTransition>(CAPACITY);
  private updates = 0;

  constructor(env: TeamWorld, params: Params, seed?: number) {
    super(env, params, seed);
    const sizes = [env.obsSize, ...HIDDEN, env.nActions];
    this.nets = Array.from({ length: env.nAgents }, () => new MLP(sizes, this.rng));
    this.targets = Array.from({ length: env.nAgents }, () => new MLP(sizes, this.rng));
    this.sync();
  }

  /** Q_tot from the value each agent gives to its own action. `old` uses the target weights. */
  protected mix(qs: number[], _state: Features, _old: boolean): number {
    return sum(qs);
  }

  /** dQ_tot/dQ_i for the last `mix` (and, in QMIX, the gradient of the mixer), times `d`. */
  protected mixBackward(d: number): number[] {
    return this.nets.map(() => d);
  }

  protected sync(): void {
    this.targets.forEach((t, i) => t.copyFrom(this.nets[i]));
  }

  protected stepMixer(): void {}

  actOne(i: number, obs: Features, greedy: boolean): number {
    if (!greedy && this.rng.random() < this.params.epsilon) return this.rng.int(this.nActions);
    return argmaxRandom(this.nets[i].forward(obs), this.rng);
  }

  observe(t: TeamTransition): void {
    this.memory.push(t);
    const batch = Math.round(this.params.batch);
    if (this.memory.size < batch) return;

    for (const { now, actions, rewards, next, terminated } of this.memory.sample(batch, this.rng)) {
      let y = sum(rewards);
      if (!terminated) {
        // An agent that is home has nothing left to earn: its value is 0.
        const best = this.targets.map((net, i) => (next.home[i] ? 0 : largest(net.forward(next.obs[i]))));
        y += this.params.gamma * this.mix(best, next.state, true);
      }
      const qs = this.nets.map((net, i) => (now.home[i] ? 0 : net.forward(now.obs[i])[actions[i]]));
      const error = this.mix(qs, now.state, false) - y;

      this.mixBackward(clip(error, this.params.clip ?? 1) / batch).forEach((d, i) => {
        if (now.home[i]) return;
        const dQ = new Float64Array(this.nActions);
        dQ[actions[i]] = d;
        this.nets[i].backward(dQ);
      });
    }
    for (const net of this.nets) net.step(this.params.lr);
    this.stepMixer();

    if (++this.updates % Math.round(this.params.targetEvery) === 0) this.sync();
  }

  /** Q_tot of a joint action. */
  qTot(obs: Features[], state: Features, actions: readonly number[]): number {
    return this.mix(
      obs.map((o, i) => this.qOf(i, o)[actions[i]]),
      state,
      false,
    );
  }

  qOf(i: number, obs: Features): Float64Array {
    return this.nets[i].forward(obs);
  }

  networks(): NetworkInfo[] {
    return this.nets.map((net, i) => ({ name: `Q ${i + 1}`, net, inputs: this.inputs.obs, outputs: [...TEAM_ACTIONS], of: i }));
  }

  policyOf(i: number, obs: Features): Float64Array {
    return epsilonGreedy(this.qOf(i, obs), this.params.epsilon);
  }

  valueOf(i: number, obs: Features): number {
    return Math.max(...this.qOf(i, obs));
  }
}
